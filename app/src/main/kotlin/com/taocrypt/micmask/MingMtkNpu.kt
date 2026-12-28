package com.taocrypt.micmask

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.Environment
import com.google.flatbuffers.FlatBufferBuilder
import micmask.core.FlowRunner
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel

/**
 * Ming 的 flow_head 上天玑 NPU（MediaTek NeuroPilot，经 LiteRT CompiledModel + litert-npu-runtime-mediatek，fp16）。
 * 与骁龙路径 [MingNpu] 同口径：只搬 flow_head（每帧约 75–87 ms 的大头），llm_decode / aggregator / vocoder 留 CPU；
 * 首次用固定种子的 3 组输入与 CPU 4 位图比 SNR，低于 [MIN_SNR_DB] 判不可用并记结论。
 *
 * 建图（设备端手写 .tflite，不随包分发模型）：从已下载的 flow_head.onnx 按结构重写——
 *  - 输入三路先拼 batch=2：cond 与全零、latent_history 与自己、每步当前 latent 与自己；
 *    cond_token / hist_token 只算一次，时间步张量（onnx::Add_*，10 份 [2,1,1024]）逐步加到 cond_token；
 *  - DiT 8 块 × Euler 10 步：RMSNorm（Pow/Mean/Add/Sqrt/Div 展开）→ 注意力（q/k/v 线性、RoPE 按偶/奇切片拼回、
 *    四维注意力的批维压成三维 BATCH_MATMUL、softmax）→ 残差 → RMSNorm → MLP（线性 + GELU + 线性）→ 残差；
 *  - 线性层全走 FULLY_CONNECTED（输入压成二维 [batch*seq, K]，权重 [N, K]）；
 *    MatMulNBits 的 51 份共享 4 位权重按 (q − zp)·scale 只还原一次并缓存复用（fp32 约 390 MB，写图时流式从 mmap 读，不进 Java 堆）；
 *  - 每步末：取序列最后一维 token、按 batch 切 cond/uncond 两行，guided = cond + cfg·(cond − uncond)，
 *    latent += dt·guided（dt 为 onnx::Mul_* 的 10 个标量）。cfg_scale 保持标量输入。
 * 结构与常量按钉死的模型版本（[MingAssetStore.REVISION]，flow_head 7979 节点）写；模型改版或写图逻辑变了
 * 要同步改这里并升 [FLOW_VERSION]——产物按 FLOW_VERSION 分子目录（.tflite / 编译缓存 / 校验结论 / 崩溃记录都随目录走），
 * [RULE] 只管校验结论的口径，不决定要不要重写图。产物在 <ming 目录>/npu/mtkflow-<FLOW_VERSION>/。
 * 推理时单帧失败（LiteRT 调用异常 / 输出非有限值）由 MingBackend 包一层：该帧改用 CPU 同图算并计数（stageMs 里 npu_fallback_frames）。
 * 崩溃保护与推理闸同 [MtkVocoder]（crashEnter / cacheGuard / infer），与实时变声的天玑 NPU 推理互不相撞。
 */
object MingMtkNpu {
    const val LITERT_VERSION = "2.4.2"
    const val MIN_SNR_DB = 12.0
    /** 写图版本：图写法或钉死的模型版本变了就升（产物按这个分子目录，旧目录不复用） */
    const val FLOW_VERSION = "g1"
    private const val RULE = 1
    // 结论文件的 kind：snr = 校验数值不过（不自动重试）；其余是瞬态失败，App 版本变了允许再试一次（见 openBody）
    private const val KIND_SNR = "snr"
    private const val KIND_BUILD = "build"
    private const val KIND_WRITE = "write"
    private const val KIND_BUFFER = "buffer"
    private const val KIND_CHECK = "check"
    private val RETRY_KINDS = setOf(NpuTrialVerdict.KIND_TRIAL, KIND_BUILD, KIND_WRITE, KIND_BUFFER, KIND_CHECK)

    fun supported(): Boolean = MtkVocoder.supported

    /** 组件是否就绪；不就绪返回原因 */
    fun unavailable(ctx: Context): String? = when {
        !CpuPin.mediaTek -> tr("本机不是支持的天玑芯片")
        android.os.Build.VERSION.SDK_INT < 31 -> tr("需要 Android 12 及以上")
        !supported() -> tr("天玑 NPU 不可用")
        else -> null
    }

    class Opened internal constructor(
        private val env: Environment, private val m: CompiledModel, var desc: String,
    ) : FlowRunner, java.io.Closeable {
        // 输入顺序与写图时 g.input 插入顺序一致：noise / cond / latent_history / cfg_scale
        private val ins = m.createInputBuffers()
        private val outs = m.createOutputBuffers()

        init { require(ins.size == 4 && outs.size == 1) { "LiteRT 输入输出个数 ${ins.size}/${outs.size} 不对" } }

        @Synchronized override fun run(noise: FloatArray, cond: FloatArray, hist: FloatArray, cfg: Float): FloatArray {
            require(noise.size == 64 && cond.size == 896 && hist.size == 64) {
                "Ming 天玑 NPU 输入形状 ${noise.size}/${cond.size}/${hist.size}"
            }
            ins[0].writeFloat(noise); ins[1].writeFloat(cond); ins[2].writeFloat(hist); ins[3].writeFloat(floatArrayOf(cfg))
            MtkVocoder.infer { m.run(ins, outs) }
            val out = outs[0].readFloat()
            require(out.size == 64 && out.all { it.isFinite() }) { "Ming 天玑 NPU 输出异常（${out.size} 个值）" }
            return out
        }

        override fun close() {
            ins.forEach { runCatching { it.close() } }; outs.forEach { runCatching { it.close() } }
            runCatching { m.close() }; runCatching { env.close() }
        }
    }

    private fun runCpu(env: OrtEnvironment, s: OrtSession, x: Triple<FloatArray, FloatArray, FloatArray>): FloatArray {
        fun t(a: FloatArray, vararg shape: Long) = OnnxTensor.createTensor(env, FloatBuffer.wrap(a), shape)
        val ins = mapOf(
            "noise" to t(x.first, 1, 1, 64),
            "cond" to t(x.second, 1, 1, 896),
            "latent_history" to t(x.third, 1, 1, 64),
            "cfg_scale" to t(floatArrayOf(2f)),
        )
        try { s.run(ins).use { r -> val b = (r.get(0) as OnnxTensor).floatBuffer; return FloatArray(b.remaining()).also { b.get(it) } } }
        finally { ins.values.forEach { it.close() } }
    }

    private fun snr(a: FloatArray, b: FloatArray): Double {
        var s = 0.0; var e = 0.0
        for (i in a.indices) { s += a[i].toDouble() * a[i]; val d = a[i] - b[i]; e += d.toDouble() * d }
        return 10 * kotlin.math.log10(s / (e + 1e-30))
    }

    /** 打开天玑 NPU flow_head；不可用时返回 null 并写日志（[onStage] 给界面显示首次准备）。[cpu] 是已加载的 CPU flow_head。 */
    fun open(ctx: Context, cpu: OrtSession, onStage: (String) -> Unit = {}): Opened? {
        unavailable(ctx)?.let { L.w("Ming 天玑 NPU：$it"); return null }
        val md = MingAssetStore.dir(ctx)
        // 按 FLOW_VERSION 分子目录：升版本后 .tflite / 编译缓存 / 结论 / 崩溃记录全部换目录重新走，不会复用旧图
        val nd = File(File(md, "npu"), "mtkflow-$FLOW_VERSION").apply { mkdirs() }
        val base = File(nd, "flow_head.${MtkVocoder.VERSION}")
        val meta = File(base.path + ".json")
        if (!MtkVocoder.crashEnter(base, meta, "Ming 天玑 NPU")) return null
        try { return openBody(ctx, cpu, md, nd, base, meta, onStage) } finally { MtkVocoder.crashExit(base) }
    }

    private fun openBody(ctx: Context, cpu: OrtSession, md: File, nd: File, base: File, meta: File, onStage: (String) -> Unit): Opened? {
        val lib = MtkVocoder.libDir() ?: run { L.w("Ming 天玑 NPU：找不到 LiteRT 联发科库（libLiteRtDispatch_MediaTek.so）"); return null }
        val appVer = BuildConfig.VERSION_CODE.toLong()
        var mj = if (meta.isFile) runCatching { org.json.JSONObject(meta.readText()) }.getOrNull() else null
        // 结论带 kind + App versionCode（[NpuTrialVerdict] 同法）：试跑/建模/写图/校验出错这类瞬态失败，
        // 升级 App 后允许再试一次（再失败记下新版本，同一版本内不再重试）；SNR 数值不过和崩溃结论不自动重试。
        fun retryable(m: org.json.JSONObject): Boolean {
            val kind = m.optString("kind"); val why = m.optString("why")
            return !m.optBoolean("crash", false) &&
                (kind in RETRY_KINDS || NpuTrialVerdict.isTrialFail(why, kind) ||
                    why.startsWith("建模型失败") || why.startsWith("写图失败") || why.startsWith("校验出错"))
        }
        if (mj != null && mj.optInt("rule", -1) == RULE && !mj.optBoolean("ok", true)) {
            val m = mj
            if (retryable(m) && m.optLong("appVer", -1L) != appVer) {
                L.i("Ming 天玑 NPU：之前判定不可用（${m.optString("why")}，App 版本 ${m.optLong("appVer", -1L).takeIf { it >= 0 } ?: "未记录"}），" +
                    "现在是 $appVer，删掉结论再试一次（再失败就记下本版本，不再重试）")
                meta.delete(); mj = null
            } else {
                val hint = if (retryable(m)) "，升级 App 后会自动再试一次；删除 ${meta.name} 可立即重试"
                    else "；删除 ${meta.name} 可重试"
                L.w("Ming 天玑 NPU：之前判定不可用（${m.optString("why")}）$hint")
                return null
            }
        }
        val soc = MtkVocoder.soc()
        fun bad(why: String, kind: String, e: Throwable? = null): Opened? {
            if (e != null) L.e("Ming 天玑 NPU：$why", e) else L.w("Ming 天玑 NPU：$why")
            runCatching { meta.writeText(org.json.JSONObject().put("ok", false).put("rule", RULE).put("kind", kind)
                .put("why", why + (e?.message?.take(160)?.let { "：$it" } ?: "")).put("soc", soc)
                .put("ver", FLOW_VERSION).put("appVer", appVer).put("appName", BuildConfig.VERSION_NAME).toString()) }
            return null
        }
        val tfl = File(base.path + ".tflite"); val cache = File(base.path + ".cache")
        var writeMs = 0L
        if (!tfl.isFile || tfl.length() == 0L) {
            onStage(tr("首次为 NPU 准备 Ming 模型（只需一次）…"))
            val t0 = System.nanoTime()
            try {
                val nOps = writeTflite(File(md, "flow_head.onnx"), tfl)
                writeMs = (System.nanoTime() - t0) / 1_000_000
                L.i("Ming 天玑 NPU：已写出 ${tfl.name}（${tfl.length() shr 20} MB，$nOps 个算子，${writeMs}ms）")
            } catch (e: Throwable) { tfl.delete(); return bad("写图失败", KIND_WRITE, e) }
            cache.deleteRecursively()
        }
        MtkVocoder.cacheGuard(cache, "Ming 天玑 NPU")
        cache.mkdirs()
        val fresh = cache.listFiles().isNullOrEmpty()
        runCatching { android.system.Os.setenv("TMPDIR", File(cache.parentFile, ".npu_tmp").apply { mkdirs() }.absolutePath, true) }
        val env = OrtEnvironment.getEnvironment()
        val t1 = System.nanoTime()
        val held = MtkVocoder.loadGate(fresh, "Ming 天玑 NPU")
        val opts = mapOf(Environment.Option.DispatchLibraryDir to lib, Environment.Option.CompilerPluginLibraryDir to lib)
        val lenv = try { Environment.create(MtkVocoder.CacheCtx(cache), opts, true) } catch (e: Throwable) {
            MtkVocoder.unloadGate(held); L.e("Ming 天玑 NPU：LiteRT 环境创建失败（libDir=$lib）", e); return null
        }
        val m = try { CompiledModel.create(tfl.path, CompiledModel.Options(Accelerator.NPU), lenv) } catch (e: Throwable) {
            MtkVocoder.unloadGate(held); runCatching { lenv.close() }; cache.deleteRecursively()
            return bad("建模型失败（$soc）", KIND_BUILD, e)
        }
        MtkVocoder.unloadGate(held)
        val loadMs = (System.nanoTime() - t1) / 1_000_000
        val cacheMb = cache.walkTopDown().filter { it.isFile }.sumOf { it.length() } shr 20
        val opened = try { Opened(lenv, m, "") } catch (e: Throwable) {
            runCatching { m.close() }; runCatching { lenv.close() }; return bad("建输入输出缓冲失败", KIND_BUFFER, e)
        }
        val rng = java.util.Random(1895)
        val samples = List(3) { Triple(FloatArray(64) { rng.nextGaussian().toFloat() }, FloatArray(896) { rng.nextGaussian().toFloat() * 0.5f }, FloatArray(64) { rng.nextGaussian().toFloat() }) }
        fun runSample(o: Opened, x: Triple<FloatArray, FloatArray, FloatArray>) = o.run(x.first, x.second, x.third, 2f)
        val runMs = try {
            runSample(opened, samples[0])
            List(3) { val a = System.nanoTime(); runSample(opened, samples[0]); (System.nanoTime() - a) / 1e6 }.sorted()[1]
        } catch (e: Throwable) { opened.close(); cache.deleteRecursively(); return bad("试跑失败（$soc）", NpuTrialVerdict.KIND_TRIAL, e) }
        val cpuMs = runCatching { runCpu(env, cpu, samples[0]); List(3) { val a = System.nanoTime(); runCpu(env, cpu, samples[0]); (System.nanoTime() - a) / 1e6 }.sorted()[1] }.getOrDefault(-1.0)
        opened.desc = "Ming flow_head 天玑 NPU（LiteRT $LITERT_VERSION fp16）· $soc · " +
            (if (fresh) "首次编译 ${loadMs}ms" else "从缓存加载 ${loadMs}ms") + " · 缓存 $cacheMb MB" +
            " · 单次 %.1fms（CPU %.1fms）".format(runMs, cpuMs) + (if (writeMs > 0) " · 写图 ${writeMs}ms" else "")
        L.i("Ming 天玑 NPU：${opened.desc}")
        if (mj == null || mj.optInt("rule", -1) != RULE) {
            val each = try { samples.map { snr(runCpu(env, cpu, it), runSample(opened, it)) } } catch (e: Throwable) { opened.close(); return bad("校验出错", KIND_CHECK, e) }
            val worst = each.min(); val ok = worst >= MIN_SNR_DB
            val why = "与 CPU 4 位图 SNR ${each.joinToString("/") { "%.1f".format(it) }} dB（阈值 $MIN_SNR_DB）"
            L.i("Ming 天玑 NPU 校验：$why → ${if (ok) "通过" else "不通过"}")
            runCatching { meta.writeText(org.json.JSONObject().put("ok", ok).put("rule", RULE).put("kind", KIND_SNR).put("why", why).put("snr", worst).put("soc", soc)
                .put("ver", FLOW_VERSION).put("appVer", appVer).put("runMs", runMs).put("cpuMs", cpuMs).toString()) }
            if (!ok) { opened.close(); cache.deleteRecursively(); tfl.delete(); return null }
        }
        MtkVocoder.cacheOk(cache)
        return opened
    }

    // ------------------------------------------------------------ 读 ONNX（只读用到的字段；文件内存映射，不进 Java 堆）

    internal class Init(val dims: IntArray, val type: Int, val off: Int, val len: Int, val raw: Boolean, val ints: IntArray? = null)
    internal class Node(val op: String, val inputs: List<String>, val outputs: List<String> = emptyList(), val name: String = "", val attrs: Map<String, Long> = emptyMap())

    internal class Onnx(f: File) {
        val b: MappedByteBuffer = java.io.RandomAccessFile(f, "r").use { it.channel.map(FileChannel.MapMode.READ_ONLY, 0, it.length()) }
            .also { it.order(ByteOrder.LITTLE_ENDIAN) }
        val inits = HashMap<String, Init>()
        val nodes = HashMap<String, Node>()
        /** 图里节点的原始顺序（时间步张量按首次出现顺序取） */
        val order = ArrayList<Node>()
        private var p = 0

        private fun varint(): Long {
            var r = 0L; var sh = 0
            while (true) { val x = b.get(p++).toInt() and 0xff; r = r or ((x and 0x7f).toLong() shl sh); if (x < 0x80) return r; sh += 7 }
        }
        /** 遍历 [from,to) 的字段：f(num, wire, 值起点, 值终点, varint 值) */
        private inline fun each(from: Int, to: Int, f: (Int, Int, Int, Int, Long) -> Unit) {
            p = from
            while (p < to) {
                val tag = varint(); val num = (tag ushr 3).toInt(); val w = (tag and 7).toInt()
                when (w) {
                    0 -> { val s = p; val v = varint(); val e = p; f(num, w, s, e, v); p = e }
                    1 -> { val s = p; p += 8; f(num, w, s, s + 8, 0); p = s + 8 }
                    5 -> { val s = p; p += 4; f(num, w, s, s + 4, 0); p = s + 4 }
                    2 -> { val len = varint().toInt(); val s = p; f(num, w, s, s + len, 0); p = s + len }
                    else -> error("不支持的 protobuf wire type $w")
                }
            }
        }
        private fun str(s: Int, e: Int): String { val a = ByteArray(e - s); for (i in a.indices) a[i] = b.get(s + i); return String(a, Charsets.UTF_8) }

        init {
            var gs = -1; var ge = -1
            each(0, b.capacity()) { num, w, s, e, _ -> if (num == 7 && w == 2) { gs = s; ge = e } }
            require(gs >= 0) { "ONNX 里没有 graph" }
            val nodeR = ArrayList<IntArray>(); val initR = ArrayList<IntArray>()
            each(gs, ge) { num, w, s, e, _ -> if (w == 2) when (num) { 1 -> nodeR += intArrayOf(s, e); 5 -> initR += intArrayOf(s, e) } }
            for ((s0, e0) in nodeR.map { it[0] to it[1] }) {
                val ins = ArrayList<String>(); val outs = ArrayList<String>(); var name = ""; var op = ""
                val attrs = HashMap<String, Long>(); val sub = ArrayList<IntArray>()
                each(s0, e0) { num, w, s, e, _ -> if (w == 2 && num in 1..5) sub += intArrayOf(num, s, e) }
                for (x in sub) when (x[0]) {
                    1 -> ins += str(x[1], x[2]); 2 -> outs += str(x[1], x[2]); 3 -> name = str(x[1], x[2]); 4 -> op = str(x[1], x[2])
                    5 -> {   // AttributeProto：1=name，3=i（int64 值）；其余字段（floats/ints 重复字段等）这里用不到
                        var an = ""; var iv: Long? = null
                        each(x[1], x[2]) { num, _, s, e, v -> when (num) { 1 -> an = str(s, e); 3 -> iv = v } }
                        val ivv = iv; if (an.isNotEmpty() && ivv != null) attrs[an] = ivv
                    }
                }
                val nd = Node(op, ins, outs, name, attrs); order += nd
                if (name.isNotEmpty()) nodes[name] = nd
            }
            for ((s0, e0) in initR.map { it[0] to it[1] }) {
                val dims = ArrayList<Int>(); var type = 0; var name = ""; var off = -1; var len = 0; var raw = false
                val strs = ArrayList<IntArray>(); val packed = ArrayList<IntArray>()
                val i32p = ArrayList<IntArray>(); val i32v = ArrayList<Int>()
                each(s0, e0) { num, w, s, e, v ->
                    when {
                        num == 1 && w == 0 -> dims += v.toInt()
                        num == 1 && w == 2 -> packed += intArrayOf(s, e)
                        num == 2 && w == 0 -> type = v.toInt()
                        num == 8 && w == 2 -> strs += intArrayOf(s, e)
                        num == 9 && w == 2 -> { off = s; len = e - s; raw = true }
                        num == 4 && w == 2 && off < 0 -> { off = s; len = e - s }
                        num == 5 && w == 2 -> i32p += intArrayOf(s, e)
                        num == 5 && w == 0 -> i32v += v.toInt()
                    }
                }
                for (x in packed) { val save = p; p = x[0]; while (p < x[1]) dims += varint().toInt(); p = save }
                for (x in strs) name = str(x[0], x[1])
                for (x in i32p) { val save = p; p = x[0]; while (p < x[1]) i32v += varint().toInt(); p = save }
                if (name.isNotEmpty() && off >= 0) inits[name] = Init(dims.toIntArray(), type, off, len, raw)
                else if (name.isNotEmpty() && i32v.isNotEmpty()) inits[name] = Init(dims.toIntArray(), type, -1, 0, false, i32v.toIntArray())
            }
        }

        fun init(n: String): Init = inits[n] ?: error("ONNX 缺初始值 $n")
        fun node(n: String): Node = nodes[n] ?: error("ONNX 缺节点 $n")
        fun has(n: String) = n in inits
        fun f32(n: String): FloatArray {
            val t = init(n); require(t.type == 1) { "$n 不是 float（${t.type}）" }
            return FloatArray(t.len / 4) { b.getFloat(t.off + it * 4) }
        }
    }

    // ------------------------------------------------------------ 建图（在 MtkVocoder.G 上写 flow_head）

    private const val ADD = 0; private const val CONCAT = 2; private const val FC = 9; private const val MUL = 18
    private const val RESHAPE = 22; private const val SOFTMAX = 25; private const val TRANSPOSE = 39
    private const val MEAN = 40; private const val SUB = 41; private const val DIV = 42; private const val SLICE = 65
    private const val SQRT = 75; private const val TANH = 28; private const val BMM = 126; private const val GELU = 150

    private class B(val o: Onnx) {
        val g = MtkVocoder.G()
        private val tensors = HashMap<String, Int>()

        private fun op(code: Int, ins: IntArray, shape: IntArray, optType: Int = 0, opt: ((FlatBufferBuilder) -> Int)? = null): Int {
            val y = g.act("t", shape); g.ops += MtkVocoder.Op(code, ins, intArrayOf(y), optType, opt); return y
        }
        private val empty1: (FlatBufferBuilder) -> Int = { fb -> fb.startTable(1); fb.endTable() }
        private val empty2: (FlatBufferBuilder) -> Int = { fb -> fb.startTable(2); fb.endTable() }

        // ---------- 常量（同一份只写一次，反复用同一个张量） ----------

        private fun intTensor(values: IntArray): Int {
            val key = "i:" + values.joinToString(",")
            return tensors.getOrPut(key) {
                val vs = values.copyOf()
                g.add(MtkVocoder.Tn("i_${g.n++}", intArrayOf(vs.size), 2, vs.size * 4) { bb -> vs.forEach { bb.putInt(it) } })
            }
        }
        private fun floatConst(key: String, shape: IntArray, vals: FloatArray): Int =
            tensors.getOrPut(key) { g.floats(key, shape, vals.size) { bb -> vals.forEach { bb.putFloat(it) } } }
        private fun scalar(v: Float): Int = floatConst("s:$v", IntArray(0), floatArrayOf(v))
        private fun floatInit(name: String): Int = tensors.getOrPut("init:$name") {
            val t = o.init(name); val a = o.f32(name)
            require(a.size == t.dims.fold(1) { acc, d -> acc * d }) { "$name 元素数 ${a.size} 与形状 ${t.dims.toList()} 不符" }
            g.floats("init", t.dims.copyOf(), a.size) { bb -> a.forEach { bb.putFloat(it) } }
        }

        /** MatMulNBits 的 4/8 位权重还原成 FULLY_CONNECTED 的 [N, K]，流式写（与 OnnxDequant 同算法） */
        private fun fillDequant(bb: ByteBuffer, node: Node) {
            val k = node.attrs["K"]?.toInt() ?: error("${node.name} 缺 K")
            val n = node.attrs["N"]?.toInt() ?: error("${node.name} 缺 N")
            val bits = node.attrs["bits"]?.toInt() ?: 4
            val bs = node.attrs["block_size"]?.toInt() ?: error("${node.name} 缺 block_size")
            require(bits == 4 || bits == 8) { "${node.name}：bits=$bits 不支持" }
            require(node.inputs.getOrNull(4).isNullOrEmpty()) { "${node.name}：g_idx 不支持" }
            val qInit = o.init(node.inputs[1]); require(qInit.raw) { "${node.inputs[1]} 没有 raw_data" }
            val scales = o.f32(node.inputs[2])
            val nb = k / bs; require(scales.size == n * nb) { "${node.name}：scales ${scales.size} ≠ $n×$nb" }
            val zpName = node.inputs.getOrNull(3)?.takeIf { it.isNotEmpty() }
            val zpInit = zpName?.let { o.init(it) }
            val zpFloats = if (zpInit != null && zpInit.type == 1) o.f32(zpName ?: "") else null
            fun zp(nn: Int, blk: Int): Float {
                val z = zpInit ?: return (1 shl (bits - 1)).toFloat()
                return when {
                    zpFloats != null -> zpFloats[nn * nb + blk]
                    z.type == 2 && bits == 4 -> {
                        val perRow = (nb + 1) / 2; val byte = o.b.get(z.off + nn * perRow + blk / 2).toInt() and 0xFF
                        (if (blk % 2 == 0) byte and 0x0F else byte ushr 4).toFloat()
                    }
                    else -> (o.b.get(z.off + nn * nb + blk).toInt() and 0xFF).toFloat()
                }
            }
            val blob = bs * bits / 8
            for (nn in 0 until n) for (blk in 0 until nb) {
                val scale = scales[nn * nb + blk]; val zv = zp(nn, blk)
                val base = qInit.off + (nn * nb + blk) * blob
                for (j in 0 until bs) {
                    val v = if (bits == 4) { val by = o.b.get(base + j / 2).toInt() and 0xFF; if (j % 2 == 0) by and 0x0F else by ushr 4 }
                            else o.b.get(base + j).toInt() and 0xFF
                    bb.putFloat((v - zv) * scale)
                }
            }
        }

        private fun weight(node: Node): Int {
            val key = "wq:" + node.inputs[1]
            return tensors.getOrPut(key) {
                val n = node.attrs["N"]?.toInt() ?: error("${node.name} 缺 N")
                val k = node.attrs["K"]?.toInt() ?: error("${node.name} 缺 K")
                g.floats("w", intArrayOf(n, k), n * k) { bb -> fillDequant(bb, node) }
            }
        }

        // ---------- 算子 ----------

        private fun bshape(a: IntArray, b: IntArray): IntArray {
            val n = maxOf(a.size, b.size)
            return IntArray(n) { i -> val x = a.getOrElse(i - (n - a.size)) { 1 }; val y = b.getOrElse(i - (n - b.size)) { 1 }; maxOf(x, y) }
        }
        fun add(a: Int, b: Int) = op(ADD, intArrayOf(a, b), bshape(g.ts[a].shape, g.ts[b].shape), 11, empty2)
        fun mul(a: Int, b: Int) = op(MUL, intArrayOf(a, b), bshape(g.ts[a].shape, g.ts[b].shape), 21, empty1)
        fun sub(a: Int, b: Int) = op(SUB, intArrayOf(a, b), bshape(g.ts[a].shape, g.ts[b].shape), 28, empty2)
        fun div(a: Int, b: Int) = op(DIV, intArrayOf(a, b), bshape(g.ts[a].shape, g.ts[b].shape), 29, empty1)
        fun sqrt(x: Int) = op(SQRT, intArrayOf(x), g.ts[x].shape.copyOf())
        fun gelu(x: Int) = op(GELU, intArrayOf(x), g.ts[x].shape.copyOf(), 116, empty1)
        fun softmax(x: Int) = op(SOFTMAX, intArrayOf(x), g.ts[x].shape.copyOf(), 9) { fb -> fb.startTable(1); fb.addFloat(0, 1f, 0.0); fb.endTable() }
        fun neg(x: Int) = mul(x, scalar(-1f))
        fun meanLast(x: Int): Int {
            val s = g.ts[x].shape; val ax = s.size - 1; val out = s.copyOf(); out[ax] = 1
            return op(MEAN, intArrayOf(x, intTensor(intArrayOf(ax))), out, 27) { fb -> fb.startTable(1); fb.addBoolean(0, true, false); fb.endTable() }
        }
        fun reshape(x: Int, shape: IntArray): Int {
            if (g.ts[x].shape.contentEquals(shape)) return x
            return op(RESHAPE, intArrayOf(x, intTensor(shape)), shape.copyOf())
        }
        fun transpose(x: Int, perm: IntArray): Int {
            val s = g.ts[x].shape
            return op(TRANSPOSE, intArrayOf(x, intTensor(perm)), IntArray(perm.size) { s[perm[it]] })
        }
        fun concat(xs: List<Int>, axis0: Int): Int {
            val s0 = g.ts[xs[0]].shape; val ax = if (axis0 < 0) axis0 + s0.size else axis0
            val out = s0.copyOf(); out[ax] = xs.sumOf { g.ts[it].shape[ax] }
            return op(CONCAT, xs.toIntArray(), out, 10) { fb -> fb.startTable(2); fb.addInt(0, ax, 0); fb.endTable() }
        }
        fun slice(x: Int, begin: IntArray, size: IntArray): Int =
            op(SLICE, intArrayOf(x, intTensor(begin), intTensor(size)), size.copyOf())
        fun fc(x: Int, w: Int, b: Int, nOut: Int): Int {
            val s = g.ts[x].shape; require(s.size == 2) { "FULLY_CONNECTED 输入 ${s.toList()} 不是二维" }
            return op(FC, intArrayOf(x, w, b), intArrayOf(s[0], nOut), 8) { fb -> fb.startTable(5); fb.endTable() }
        }
        /** 一个线性层：输入 [..., K] 压成二维 → FULLY_CONNECTED → 还原形状。biasName 为 null 时补零偏置（本图每层都有 bias） */
        fun linear(x: Int, node: Node, biasName: String?): Int {
            val s = g.ts[x].shape
            val k = s.last(); val n = node.attrs["N"]?.toInt() ?: error("${node.name} 缺 N")
            require(node.attrs["K"]?.toInt() == k) { "${node.name}：入维 ${node.attrs["K"]} ≠ $k" }
            val rows = s.dropLast(1).fold(1) { a, d -> a * d }
            val bias = if (biasName != null) floatInit(biasName) else floatConst("zb:$n", intArrayOf(n), FloatArray(n))
            val y = fc(reshape(x, intArrayOf(rows, k)), weight(node), bias, n)
            return reshape(y, IntArray(s.size) { if (it < s.size - 1) s[it] else n })
        }
        fun bmm(a: Int, b: Int): Int {
            val sa = g.ts[a].shape; val sb = g.ts[b].shape
            require(sa.size == 3 && sb.size == 3 && sa[0] == sb[0] && sa[2] == sb[1]) { "BATCH_MATMUL 形状 ${sa.toList()} × ${sb.toList()}" }
            return op(BMM, intArrayOf(a, b), intArrayOf(sa[0], sa[1], sb[2]), 101) { fb -> fb.startTable(3); fb.endTable() }
        }
        /** 三/四维 MatMul：四维时把前两维压成一个批维走三维 BATCH_MATMUL（同 MtkHubert 注意力写法） */
        fun matmul(a: Int, b: Int): Int {
            val sa = g.ts[a].shape; val sb = g.ts[b].shape
            if (sa.size == 4 && sb.size == 4) {
                val batch = sa[0] * sa[1]; require(sb[0] * sb[1] == batch) { "MatMul 批维 ${sa.toList()} × ${sb.toList()}" }
                val y = bmm(reshape(a, intArrayOf(batch, sa[2], sa[3])), reshape(b, intArrayOf(batch, sb[2], sb[3])))
                return reshape(y, intArrayOf(sa[0], sa[1], sa[2], sb[3]))
            }
            if (sa.size == 3 && sb.size == 3) return bmm(a, b)
            error("MatMul 形状 ${sa.toList()} × ${sb.toList()}")
        }

        /** RMSNorm：x / sqrt(mean(x², last) + eps) · γ（原图 Pow/ReduceMean/Add/Sqrt/Div/Mul/Mul 展开） */
        fun rms(x: Int, gammaName: String): Int {
            val inv = div(scalar(1f), sqrt(add(meanLast(mul(x, x)), scalar(1e-6f))))
            return mul(mul(x, inv), floatInit(gammaName))
        }

        /** RoPE 旋转半边：[-odd, even] 交织拼回（原图 Reshape/Gather/Neg/Unsqueeze/Concat/Reshape，用 SLICE 取偶奇） */
        fun rope(x: Int, cos: Int, sin: Int): Int {
            val s = g.ts[x].shape; require(s.size == 4 && s[3] % 2 == 0) { "RoPE 输入 ${s.toList()}" }
            val half = s[3] / 2
            val v = reshape(x, intArrayOf(s[0], s[1], s[2], half, 2))
            val even = slice(v, intArrayOf(0, 0, 0, 0, 0), intArrayOf(s[0], s[1], s[2], half, 1))
            val odd = slice(v, intArrayOf(0, 0, 0, 0, 1), intArrayOf(s[0], s[1], s[2], half, 1))
            val rot = reshape(concat(listOf(neg(odd), even), 4), s.copyOf())
            return add(mul(x, cos), mul(rot, sin))
        }

        private fun heads(x: Int): Int {
            val s = g.ts[x].shape; require(s.size == 3 && s[2] % 16 == 0) { "heads 输入 ${s.toList()}" }
            val r = reshape(x, intArrayOf(s[0], s[1], 16, s[2] / 16))
            return transpose(r, intArrayOf(0, 2, 1, 3))
        }

        fun attention(x: Int, blk: Int): Int {
            val y = rms(x, "dit.blocks.$blk.norm1.weight")
            val q = linear(y, o.node("/blocks.$blk/attn/to_q/MatMul_Q4"), "dit.blocks.$blk.attn.to_q.bias")
            val k = linear(y, o.node("/blocks.$blk/attn/to_k/MatMul_Q4"), "dit.blocks.$blk.attn.to_k.bias")
            val v = linear(y, o.node("/blocks.$blk/attn/to_v/MatMul_Q4"), "dit.blocks.$blk.attn.to_v.bias")
            val cos = floatInit("rope_cos"); val sin = floatInit("rope_sin")
            val qh = rope(heads(q), cos, sin); val kh = rope(heads(k), cos, sin); val vh = heads(v)
            val scores = mul(matmul(qh, transpose(kh, intArrayOf(0, 1, 3, 2))), scalar(0.125f))
            val ctx = matmul(softmax(scores), vh)
            val ctx2 = reshape(transpose(ctx, intArrayOf(0, 2, 1, 3)), g.ts[x].shape.copyOf())
            val out = linear(ctx2, o.node("/blocks.$blk/attn/to_out.0/MatMul_Q4"), "dit.blocks.$blk.attn.to_out.0.bias")
            return add(x, out)
        }

        fun mlp(x: Int, blk: Int): Int {
            val y = rms(x, "dit.blocks.$blk.norm2.weight")
            val z = linear(y, o.node("/blocks.$blk/mlp/ff/ff.0/ff.0.0/MatMul_Q4"), "dit.blocks.$blk.mlp.ff.0" + ".0.bias")
            val out = linear(gelu(z), o.node("/blocks.$blk/mlp/ff/ff.2/MatMul_Q4"), "dit.blocks.$blk.mlp.ff.2.bias")
            return add(x, out)
        }

        fun block(x: Int, blk: Int): Int = mlp(attention(x, blk), blk)

        /** onnx::Add_* / onnx::Mul_* 初始值按在图里首次出现的顺序（即 Euler 步顺序） */
        private fun initializersInOrder(prefix: String): List<String> {
            val seen = LinkedHashSet<String>()
            for (n in o.order) for (inp in n.inputs) if (inp.startsWith(prefix) && o.has(inp)) seen += inp
            return seen.toList()
        }

        /** 写整张 flow_head 图，返回输出张量序号 */
        fun build(): Int {
            val noise = g.input("noise", intArrayOf(1, 1, 64))
            val cond = g.input("cond", intArrayOf(1, 1, 896))
            val hist = g.input("latent_history", intArrayOf(1, 1, 64))
            val cfg = g.input("cfg_scale", IntArray(0))
            val xNode = o.node("/x_embedder/MatMul_Q4")
            val cNode = o.node("/cond_embedder/MatMul_Q4")
            // hist_token 只算一次（每步都一样）；cond_token 先算基底，逐步加各自的时间步张量
            val histToken = linear(concat(listOf(hist, hist), 0), xNode, "dit.x_embedder.bias")
            val zero896 = floatConst("zero896", intArrayOf(1, 1, 896), FloatArray(896))
            val condBase = linear(concat(listOf(cond, zero896), 0), cNode, "dit.c_embedder.cond_embedder.bias")
            val steps = initializersInOrder("onnx::Add_")
            val dts = initializersInOrder("onnx::Mul_")
            require(steps.size == 10 && dts.size == 10) { "时间步张量 Add ${steps.size} / Mul ${dts.size}，期望各 10（模型版本变了？）" }
            require(g.ts[condBase].shape.contentEquals(intArrayOf(2, 1, 1024))) { "cond_token 形状 ${g.ts[condBase].shape.toList()}" }
            var cur = noise
            for (step in 0 until 10) {
                val xTok = linear(concat(listOf(cur, cur), 0), xNode, "dit.x_embedder.bias")
                val condTok = add(condBase, floatInit(steps[step]))
                var h = concat(listOf(condTok, histToken, xTok), 1)
                for (blk in 0 until 8) h = block(h, blk)
                h = rms(h, "dit.final_layer.norm_final.weight")
                val vel = linear(h, o.node("/final_layer/linear/MatMul_Q4"), "dit.final_layer.linear.bias")
                val last = slice(vel, intArrayOf(0, 2, 0), intArrayOf(2, 1, 64))
                val p0 = slice(last, intArrayOf(0, 0, 0), intArrayOf(1, 1, 64))
                val p1 = slice(last, intArrayOf(1, 0, 0), intArrayOf(1, 1, 64))
                val guided = add(p0, mul(sub(p0, p1), cfg))
                cur = add(cur, mul(guided, floatInit(dts[step])))
            }
            return cur
        }
    }

    /** 从 flow_head.onnx 写出天玑 NPU 的 .tflite；返回算子数 */
    fun writeTflite(src: File, out: File): Int {
        val o = Onnx(src)
        val b = B(o)
        val y = b.build()
        MtkVocoder.write(b.g, y, out, "micmask_ming_flow")
        return b.g.ops.size
    }
}
