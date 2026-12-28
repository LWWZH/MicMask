package com.taocrypt.micmask

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import micmask.core.FlowRunner
import micmask.core.OnnxDequant
import java.io.File
import java.nio.FloatBuffer

/**
 * Ming 的 flow_head 上骁龙 NPU（QNN HTP，fp16）。实验，TTS 页 Ming 卡片里开关，默认关。
 *
 * flow_head 形状全固定（noise/latent_history [1,1,64]、cond [1,1,896]、cfg_scale 标量），10 步 Euler + CFG 展开在图里，
 * 沙箱 CPU 每帧约 75–87 ms，是 Ming 每帧耗时的大头。原图是 4 位 MatMulNBits（HTP 不支持），首次在手机上用 [OnnxDequant]
 * 改写成 MatMul + fp16 权重（约 195 MB，沙箱 1.1 s），再由 QNN EP 生成上下文缓存；之后直接从缓存加载。
 * 首次用固定种子的 3 组输入与 CPU 4 位图比 SNR（沙箱 fp32 还原图对 4 位图约 18.6–27 dB，4 位图本身按 int8 激活算），
 * 低于 [MIN_SNR_DB] 判不可用并记结论；结论与缓存在 <ming 目录>/npu/。
 * 用的 QNN 库是 AI 变声页下载的 NPU 组件。天玑走 [MingMtkNpu]（LiteRT 手写 tflite）；两条路径都包成
 * [FlowRunner]（[Opened.runner] / MingMtkNpu.Opened），由 MingBackend 按芯片分发、统一注入 MingEngine。
 */
object MingNpu {
    const val MIN_SNR_DB = 12.0
    private const val RULE = 1

    class Opened(val session: OrtSession, val desc: String, val runner: FlowRunner)

    fun supported(): Boolean = QnnPack.deviceArch() != null

    /** 组件是否就绪；不就绪返回原因 */
    fun unavailable(ctx: Context): String? = when {
        !supported() -> tr("本机不是支持的骁龙芯片")
        SvcNpu.qnnDir(ctx) == null -> tr("还没有下载 NPU 组件（在 AI 变声页「高级」里下载）")
        else -> null
    }

    /** 任一芯片的 Ming NPU 是否可用（骁龙 QNN 或天玑 LiteRT），给 TTS 页开关与自测用 */
    fun supportedAny(): Boolean = supported() || MingMtkNpu.supported()

    /** 任一芯片路径的不就绪原因（按本机芯片优先） */
    fun unavailableAny(ctx: Context): String? = when {
        supported() -> unavailable(ctx)
        MingMtkNpu.supported() -> MingMtkNpu.unavailable(ctx)
        CpuPin.mediaTek -> MingMtkNpu.unavailable(ctx)
        else -> unavailable(ctx)
    }

    /** 把 ORT 会话包成 FlowRunner（与 CPU 图同输入输出） */
    class OrtRunner(private val env: OrtEnvironment, private val session: OrtSession) : FlowRunner {
        override fun run(noise: FloatArray, cond: FloatArray, hist: FloatArray, cfg: Float): FloatArray =
            run(env, session, Triple(noise, cond, hist), cfg)
    }

    private fun opts(dir: File, gen: File?): OrtSession.SessionOptions = OrtSession.SessionOptions().apply {
        setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        setIntraOpNumThreads(2); setInterOpNumThreads(1)
        addQnn(mapOf(
            "backend_path" to File(dir, "libQnnHtp.so").absolutePath,
            "htp_performance_mode" to "burst",
            "enable_htp_fp16_precision" to "1",
            "htp_graph_finalization_optimization_mode" to "3",
        ))
        addConfigEntry("session.disable_cpu_ep_fallback", "1")
        if (gen != null) {
            addConfigEntry("ep.context_enable", "1")
            addConfigEntry("ep.context_file_path", gen.absolutePath)
            addConfigEntry("ep.context_embed_mode", "1")
        }
    }

    private fun run(env: OrtEnvironment, s: OrtSession, x: Triple<FloatArray, FloatArray, FloatArray>, cfg: Float = 2f): FloatArray {
        val ins = mapOf(
            "noise" to OnnxTensor.createTensor(env, FloatBuffer.wrap(x.first), longArrayOf(1, 1, 64)),
            "cond" to OnnxTensor.createTensor(env, FloatBuffer.wrap(x.second), longArrayOf(1, 1, 896)),
            "latent_history" to OnnxTensor.createTensor(env, FloatBuffer.wrap(x.third), longArrayOf(1, 1, 64)),
            "cfg_scale" to OnnxTensor.createTensor(env, FloatBuffer.wrap(floatArrayOf(cfg)), longArrayOf()),
        )
        try { s.run(ins).use { r -> val b = (r.get(0) as OnnxTensor).floatBuffer; return FloatArray(b.remaining()).also { b.get(it) } } }
        finally { ins.values.forEach { it.close() } }
    }

    private fun snr(a: FloatArray, b: FloatArray): Double {
        var s = 0.0; var e = 0.0
        for (i in a.indices) { s += a[i].toDouble() * a[i]; val d = a[i] - b[i]; e += d.toDouble() * d }
        return 10 * kotlin.math.log10(s / (e + 1e-30))
    }

    /** 打开 NPU flow_head；不可用时返回 null 并写日志（[onStage] 给界面显示首次准备）。[cpu] 是已加载的 CPU flow_head。 */
    fun open(ctx: Context, cpu: OrtSession, onStage: (String) -> Unit = {}): Opened? {
        unavailable(ctx)?.let { L.w("Ming NPU：$it"); return null }
        val arch = QnnPack.deviceArch()!!
        val qdir = runCatching { SvcNpu.loadDir(ctx, SvcNpu.qnnDir(ctx)!!, arch).also { require(QnnVocoder.init(it)) { "QNN 库加载失败" } } }
            .getOrElse { L.w("Ming NPU：${it.message}"); return null }
        val env = OrtEnvironment.getEnvironment()
        val md = MingAssetStore.dir(ctx); val nd = File(md, "npu").apply { mkdirs() }
        val soc = QnnPack.deviceSoc() ?: "?"
        val base = File(nd, "flow_head.qnn${QnnPack.VERSION}.$arch")
        val ctxF = File(base.path + ".ctx.onnx"); val meta = File(base.path + ".json"); val f16 = File(nd, "flow_head_f16.onnx")
        val mj = if (meta.isFile) runCatching { org.json.JSONObject(meta.readText()) }.getOrNull() else null
        if (mj != null && mj.optInt("rule") == RULE && !mj.optBoolean("ok", true)) { L.w("Ming NPU：之前判定不可用（${mj.optString("why")}）；删除 ${meta.name} 可重试"); return null }
        fun bad(why: String, e: Throwable? = null): Opened? {
            if (e != null) L.e("Ming NPU：$why", e) else L.w("Ming NPU：$why")
            runCatching { meta.writeText(org.json.JSONObject().put("ok", false).put("rule", RULE).put("why", why + (e?.message?.take(160)?.let { "：$it" } ?: "")).put("soc", soc).toString()) }
            return null
        }
        var genMs = 0L
        if (!ctxF.isFile || ctxF.length() == 0L) {
            onStage(tr("首次为 NPU 准备 Ming 模型（只需一次）…"))
            val t0 = System.currentTimeMillis()
            if (!f16.isFile) runCatching { OnnxDequant.convert(File(md, "flow_head.onnx"), f16, fp16 = true) }
                .onSuccess { L.i("Ming NPU：改写 flow_head → ${f16.name}（${it.replaced} 节点、${it.uniqueWeights} 份权重、${it.bytesOut shr 20} MB）") }
                .onFailure { f16.delete(); return bad("改写模型失败", it) }
            val tmp = File(ctxF.path + ".tmp"); tmp.delete()
            try { env.createSession(f16.absolutePath, opts(qdir, tmp)).close() } catch (e: Throwable) { tmp.delete(); return bad("生成 QNN 上下文失败（$soc）", e) }
            if (!tmp.isFile || tmp.length() == 0L || !tmp.renameTo(ctxF)) { tmp.delete(); return bad("没生成 QNN 上下文文件") }
            genMs = System.currentTimeMillis() - t0
            L.i("Ming NPU：已生成上下文 ${ctxF.name}（${ctxF.length() shr 20} MB，${genMs} ms）")
            f16.delete()   // 上下文里已嵌入权重
        }
        val t1 = System.currentTimeMillis()
        val s = try { env.createSession(ctxF.absolutePath, opts(qdir, null)) } catch (e: Throwable) {
            L.e("Ming NPU：从缓存加载失败，删缓存下次重建", e); ctxF.delete(); return null
        }
        val loadMs = System.currentTimeMillis() - t1
        val rng = java.util.Random(1895)
        val samples = List(3) { Triple(FloatArray(64) { rng.nextGaussian().toFloat() }, FloatArray(896) { rng.nextGaussian().toFloat() * 0.5f }, FloatArray(64) { rng.nextGaussian().toFloat() }) }
        val runMs = try { run(env, s, samples[0]); List(3) { val a = System.nanoTime(); run(env, s, samples[0]); (System.nanoTime() - a) / 1e6 }.sorted()[1] }
            catch (e: Throwable) { runCatching { s.close() }; return bad("试跑失败（$soc）", e) }
        val cpuMs = runCatching { run(env, cpu, samples[0]); List(3) { val a = System.nanoTime(); run(env, cpu, samples[0]); (System.nanoTime() - a) / 1e6 }.sorted()[1] }.getOrDefault(-1.0)
        val desc = "Ming flow_head 骁龙 NPU（QNN ${QnnPack.VERSION} HTP fp16）· $soc · " + (if (genMs > 0) "首次生成 ${genMs}ms" else "从缓存加载 ${loadMs}ms") +
            " · 单次 %.1fms（CPU %.1fms）".format(runMs, cpuMs)
        L.i(desc)
        if (mj == null || mj.optInt("rule") != RULE) {
            val each = try { samples.map { snr(run(env, cpu, it), run(env, s, it)) } } catch (e: Throwable) { runCatching { s.close() }; return bad("校验出错", e) }
            val worst = each.min(); val ok = worst >= MIN_SNR_DB
            val why = "与 CPU 4 位图 SNR ${each.joinToString("/") { "%.1f".format(it) }} dB（阈值 $MIN_SNR_DB）"
            L.i("Ming NPU 校验：$why → ${if (ok) "通过" else "不通过"}")
            runCatching { meta.writeText(org.json.JSONObject().put("ok", ok).put("rule", RULE).put("why", why).put("snr", worst).put("soc", soc)
                .put("runMs", runMs).put("cpuMs", cpuMs).toString()) }
            if (!ok) { runCatching { s.close() }; ctxF.delete(); return null }
        }
        return Opened(s, desc, OrtRunner(env, s))
    }
}
