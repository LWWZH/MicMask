package com.taocrypt.micmask

import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.Build
import android.os.PowerManager
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

/**
 * TTS 基准模式（给外部测试者在真机上跑同口径数据，issue #40）。
 *
 * 口径与 #40 里 Qwen3-TTS 那组对齐：每个后端 × 每条语料 1 次 warmup（丢弃）+ 3 次测量取中位数，固定种子，
 * ORT CPU、intra-op 线程默认 4（可调）、ALL_OPT。语料同那组的 zh-short（23 字）/ zh-long（159 字）/ en-short；
 * GSV 只测中文，Ming 加英文短句。
 *
 * 指标：冷加载耗时、总合成时间、RTF、首个可播块（第一段出声的时间；整段生成的后端等于总时间）、各阶段耗时、ms/帧、
 * 每后端单独的峰值 VmHWM（每个后端开始前写 /proc/self/clear_refs 清零，清不掉时如实记为累计值），
 * 每次测量前后的 thermal status 与电量，机型 / SoC / SDK / ORT 版本。
 * Ming 先用内置参考音频 lingguang.wav 在端上建音色（单独记编码耗时与峰值，一次性开销），再用这个音色跑基准；
 * Ming 行跑在哪由页面 NPU 开关选：关 = CPU（ming），开 = 本机 NPU（骁龙 ming_npu / 天玑 ming_mtk_npu），开但不可用记跳过原因；
 * NPU 行若实际回退 CPU（校验没过等），记错误不记数，避免把 CPU 数字记成 NPU。
 *
 * 结果：<外部目录>/bench/<时间>/bench.json + 每条 WAV（中位那次）；[zip] 再加日志打成一个 zip 供分享。
 */
object TtsBench {
    private const val SEED = 1895L
    const val RUNS = 3

    class Case(val id: String, val text: String)

    val ZH_SHORT = Case("zh-short", "傍晚的风从山口吹过来，远处的云慢慢染成了金色。")
    val ZH_LONG = Case("zh-long", "清晨的校园里，鸟鸣声从树梢间传来，学生们拎着书包从校门口走进来，三三两两地谈论着昨天的作业和即将到来的运动会。" +
        "操场上，跑道被朝阳染成浅浅的金色，几位体育老师正在检查器械，为下午的比赛做准备。图书馆的阅览室也早早亮起了灯，" +
        "窗边坐着几个备考的学生，他们埋头翻书，笔尖在纸上沙沙作响，整个校园在新的一天里显得安静而充满希望。")
    val EN_SHORT = Case("en-short", "The evening wind is blowing softly over the hills.")

    @Volatile var lastDir: File? = null; private set

    // ------------------------------------------------------------------ 设备状态

    fun thermal(ctx: Context): Int = if (Build.VERSION.SDK_INT >= 29)
        runCatching { (ctx.getSystemService(Context.POWER_SERVICE) as PowerManager).currentThermalStatus }.getOrDefault(-1) else -1

    private fun headroom(ctx: Context): Double = if (Build.VERSION.SDK_INT >= 30)
        runCatching { (ctx.getSystemService(Context.POWER_SERVICE) as PowerManager).getThermalHeadroom(0).toDouble() }.getOrDefault(-1.0) else -1.0

    private fun battery(ctx: Context): JSONObject {
        val i = ctx.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        val bm = ctx.getSystemService(Context.BATTERY_SERVICE) as BatteryManager
        return JSONObject().put("pct", bm.getIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY))
            .put("temp_c", (i?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, -10) ?: -10) / 10.0)
            .put("charging", (i?.getIntExtra(BatteryManager.EXTRA_PLUGGED, 0) ?: 0) != 0)
    }

    private fun state(ctx: Context) = JSONObject().put("thermal", thermal(ctx)).put("headroom", headroom(ctx)).put("battery", battery(ctx))
        .put("time", System.currentTimeMillis())

    /** 错误连同 cause 链一起记：外层常是 NoClassDefFoundError 之类只有类名的壳，根本原因在最深处 */
    private fun errText(e: Throwable): String = generateSequence(e) { it.cause?.takeIf { c -> c !== it } }
        .joinToString(" <- ") { t -> t.message?.takeIf { it.isNotBlank() }?.let { "${t.javaClass.simpleName}: $it" } ?: t.javaClass.simpleName }

    private fun resetPeak(): Boolean = runCatching { File("/proc/self/clear_refs").writeText("5"); true }.getOrDefault(false)
    private fun peak() = micmask.core.MingEngine.peakRssMiB()

    private fun device(ctx: Context, threads: Int): JSONObject {
        val am = ctx.getSystemService(Context.ACTIVITY_SERVICE) as android.app.ActivityManager
        val mi = android.app.ActivityManager.MemoryInfo().also { am.getMemoryInfo(it) }
        val ver = runCatching { ctx.packageManager.getPackageInfo(ctx.packageName, 0).versionName }.getOrDefault("?")
        return JSONObject()
            .put("manufacturer", Build.MANUFACTURER).put("model", Build.MODEL).put("device", Build.DEVICE)
            .put("soc", if (Build.VERSION.SDK_INT >= 31) "${Build.SOC_MANUFACTURER} ${Build.SOC_MODEL}" else Build.HARDWARE)
            .put("hardware", Build.HARDWARE).put("android", Build.VERSION.RELEASE).put("sdk", Build.VERSION.SDK_INT)
            .put("abi", Build.SUPPORTED_ABIS.joinToString(",")).put("cores", Runtime.getRuntime().availableProcessors())
            .put("ram_mib", mi.totalMem shr 20)
            .put("ort", runCatching { ai.onnxruntime.OrtEnvironment.getEnvironment().version }.getOrDefault("?"))
            .put("litert", MingMtkNpu.LITERT_VERSION).put("mtk_npu_supported", MingMtkNpu.supported())
            .put("app", "${ctx.packageName} $ver").put("git", BuildConfig.GIT_HEAD).put("build", BuildConfig.BUILD_STAMP).put("build_type", BuildConfig.BUILD_TYPE)
            .put("threads", threads).put("ep", "CPU").put("opt", "ALL_OPT").put("seed", SEED)
            .put("protocol", "1 warmup + $RUNS measured, median")
            .put("streaming", "first_chunk_ms = first streamed PCM chunk (Ming streams, first 6 frames then doubling; GSV synthesizes whole segments, the first segment is split at its first comma into a 6-14 unit lead chunk, so first_chunk_ms = lead chunk done); rtf includes streaming overhead")
    }

    // ------------------------------------------------------------------ 统计

    private fun median(xs: List<Double>): Double { val s = xs.sorted(); val n = s.size; return if (n == 0) 0.0 else if (n % 2 == 1) s[n / 2] else (s[n / 2 - 1] + s[n / 2]) / 2 }

    private class Run(val r: TtsHub.Result, val before: JSONObject, val after: JSONObject) {
        val audioS = r.audio.size.toDouble() / r.sampleRate
        val rtf = if (audioS > 0) r.synthMs / 1000.0 / audioS else 0.0
        /** 真实首块：流式回调第一次送出音频的时间（Ming 流式；GSV/远程整段出，等于第一段完成）；都没有时用总时间 */
        val first = when { r.firstAudioMs > 0 -> r.firstAudioMs; r.firstSegMs > 0 -> r.firstSegMs; else -> r.synthMs }
    }

    private fun caseJson(c: Case, warm: Run, runs: List<Run>): JSONObject {
        val j = JSONObject().put("id", c.id).put("chars", c.text.length).put("text", c.text)
        fun med(f: (Run) -> Double) = median(runs.map(f))
        j.put("synth_ms", med { it.r.synthMs.toDouble() }).put("rtf", med { it.rtf }).put("first_chunk_ms", med { it.first.toDouble() })
            .put("audio_s", med { it.audioS }).put("frames", med { it.r.steps.toDouble() }).put("segments", runs.first().r.segments)
        val stages = JSONObject()
        for (k in runs.first().r.stageMs.keys) stages.put(k, med { (it.r.stageMs[k] ?: 0L).toDouble() })
        j.put("stage_ms", stages)
        val ar = med { (it.r.stageMs["AR"] ?: 0L).toDouble() }; val fr = med { it.r.steps.toDouble() }
        if (fr > 0) j.put("ms_per_frame", ar / fr)
        j.put("runs", JSONArray().apply {
            for ((i, x) in (listOf(warm) + runs).withIndex()) put(JSONObject().put("warmup", i == 0).put("synth_ms", x.r.synthMs).put("rtf", x.rtf)
                .put("first_chunk_ms", x.first).put("audio_s", x.audioS).put("frames", x.r.steps).put("stage_ms", JSONObject(x.r.stageMs as Map<*, *>))
                .put("before", x.before).put("after", x.after))
        })
        return j
    }

    // ------------------------------------------------------------------ 主流程

    private fun runBackend(ctx: Context, label: String, o: TtsHub.Opts, cases: List<Case>, threads: Int, outDir: File, onLine: (String) -> Unit, expectNpuMarker: String? = null): JSONObject {
        val j = JSONObject().put("backend", label)
        TtsHub.unavailable(ctx, o)?.let { return j.put("skipped", it) }
        TtsHub.release(); TtsHub.cache.clear(); System.gc()
        j.put("peak_reset", resetPeak())
        val arr = JSONArray()
        var loadMs = -1L; var loadLog = ""
        for (c in cases) {
            fun one(tag: String): Run {
                onLine(tr("基准：{0} {1} {2}…", label, c.id, tag))
                TtsHub.cache.clear()
                val b = state(ctx)
                // 走流式回调（Ming 边合成边出块），首块按真实送出时间算；RTF 含流式的 vocoder 额外开销
                val r = TtsHub.synthesize(ctx, c.text, o, threads = threads, onAudio = { _, _ -> })
                if (r.loadMs > 0 && loadMs < 0) loadMs = r.loadMs
                // 加载行从任一次成功合成的日志里找（不只看 loadMs 的那次）：某次预热加载完才抛错时，下一次成功的日志没有加载行，
                // 但再下一次若触发了重新加载也能补上；始终找不到就按 NPU 未生效处理（见下面检查）
                if (loadLog.isBlank()) r.log.lineSequence().firstOrNull { it.contains("引擎加载") }?.let { loadLog = it }
                return Run(r, b, state(ctx))
            }
            val cj = runCatching {
                val warm = one(tr("预热"))
                // NPU 行必须真在 NPU 上：加载日志里没有对应厂商的 NPU 描述（包括根本没找到加载行）就是回退了 CPU，记错误不记数
                if (expectNpuMarker != null && !loadLog.contains(expectNpuMarker))
                    error("NPU 未生效（加载日志无「$expectNpuMarker」），已回退 CPU")
                val runs = (1..RUNS).map { one("$it/$RUNS") }
                // 单帧回退过 CPU 的数据也不是纯 NPU 口径（MingBackend 的 npu_fallback_frames 计数）：同样记错误不记数
                val fbFrames = (listOf(warm) + runs).sumOf { it.r.stageMs["npu_fallback_frames"] ?: 0L }
                if (expectNpuMarker != null && fbFrames > 0)
                    error("NPU 未生效（$fbFrames 帧回退 CPU，不作纯 NPU 口径）")
                val mid = runs.sortedBy { it.r.synthMs }[runs.size / 2]
                File(outDir, "${label}_${c.id}.wav").writeBytes(WavBytes.encode16(peakNorm(mid.r.audio), mid.r.sampleRate))
                caseJson(c, warm, runs).put("log", mid.r.log)
            }.getOrElse { e -> L.e("基准 $label ${c.id} 失败", e); JSONObject().put("id", c.id).put("error", errText(e)) }
            arr.put(cj)
            val s = if (cj.has("error")) tr("失败 {0}", cj.optString("error")) else "RTF %.2f，首块 %.1f s，总 %.1f s".format(cj.optDouble("rtf"), cj.optDouble("first_chunk_ms") / 1000, cj.optDouble("synth_ms") / 1000)
            L.i("基准 $label ${c.id}：$s")
        }
        j.put("load_ms", loadMs).put("load_info", loadLog).put("cases", arr).put("peak_vmhwm_mib", peak())
        TtsHub.release()
        return j
    }

    /** 跑完整基准；返回给人看的摘要。阻塞，十几到几十分钟。 */
    fun run(ctx: Context, base: TtsHub.Opts, threads: Int, onLine: (String) -> Unit): String {
        val ts = SimpleDateFormat("yyyyMMdd-HHmmss", Locale.US).format(Date())
        val ext = ctx.getExternalFilesDir(null) ?: ctx.filesDir
        val outDir = File(ext, "bench/$ts").apply { mkdirs() }
        lastDir = outDir
        val root = JSONObject().put("kind", "micmask-tts-bench").put("version", 1).put("started", ts).put("device", device(ctx, threads))
            .put("state_start", state(ctx))
        L.i("===== TTS 基准开始 $ts 线程 $threads =====")
        val sum = StringBuilder()
        val backends = JSONArray()
        val common = base.copy(seedLocked = true, seed = SEED, mingNpu = false, leadChunk = true)

        // 1. GSV（只测中文）
        backends.put(runBackend(ctx, "gsv", common.copy(backend = TtsHub.GSV), listOf(ZH_SHORT, ZH_LONG), threads, outDir, onLine))

        // 2. Ming：先建音色（一次性开销），再用它跑基准
        var mingVoice = MingVoices.BUILTIN
        val clone = JSONObject()
        when {
            !MingAssetStore.ready(ctx) -> clone.put("skipped", tr("Ming 离线模型还没下载"))
            !MingAssetStore.cloneReady(ctx) -> clone.put("skipped", tr("建音色的模型还没下载"))
            runCatching { ctx.assets.open("ming_bench/lingguang.wav").close() }.isFailure -> clone.put("skipped", "no lingguang.wav asset")
            else -> runCatching {
                onLine(tr("基准：Ming 建音色…"))
                TtsHub.release(); System.gc()
                clone.put("peak_reset", resetPeak())
                val wav = File(ctx.cacheDir, "bench_lingguang.wav")
                ctx.assets.open("ming_bench/lingguang.wav").use { i -> wav.outputStream().use { i.copyTo(it) } }
                val b = state(ctx); val t0 = System.currentTimeMillis()
                val name = MingVoices.create(ctx, android.net.Uri.fromFile(wav), "bench_lingguang", MingBackend.REF_TEXT_DEFAULT) {}
                clone.put("encode_ms", System.currentTimeMillis() - t0).put("peak_vmhwm_mib", peak()).put("before", b).put("after", state(ctx))
                val (mine, _) = MingVoices.load(ctx, name); val (ref, _) = MingVoices.load(ctx, MingVoices.BUILTIN)
                var d = 0.0; var x = 0.0; var y = 0.0
                for (i in mine.spk.indices) { d += mine.spk[i] * ref.spk[i]; x += mine.spk[i] * mine.spk[i]; y += ref.spk[i] * ref.spk[i] }
                clone.put("ref_audio_s", 3.29).put("frames", mine.frames).put("spk_cos_vs_python", d / Math.sqrt(x * y))
                mingVoice = name
            }.onFailure { L.e("基准 Ming 建音色失败", it); clone.put("error", errText(it)) }
        }
        root.put("ming_clone", clone)
        if (clone.has("encode_ms")) sum.append(tr("Ming 建音色：{0} ms，峰值 {1} MiB\n", clone.optLong("encode_ms"), clone.optLong("peak_vmhwm_mib")))
        val ming = common.copy(backend = TtsHub.MING, mingVoice = mingVoice)
        // Ming 行跑在哪由页面 NPU 开关选（和手动合成同一个开关）：关 = CPU ming，开 = 本机 NPU
        //（骁龙 ming_npu / 天玑 ming_mtk_npu，MingBackend 内部按芯片分发），语料三种情况都是 zh-short / zh-long / en-short；
        // 开但本机不可用记跳过，不回退 CPU 跑。首次跑 NPU 时的写图/编译耗时记进该行 load_ms，如实记。
        val snap = MingNpu.supported()
        val mtk = CpuPin.mediaTek
        // neither-chip（非骁龙非天玑）时行名仍记 ming 并用 unavailableAny 的口径给原因，不冒名天玑
        val mingLabel = when { !base.mingNpu -> "ming"; snap -> "ming_npu"; mtk -> "ming_mtk_npu"; else -> "ming" }
        val npuSkipWhy = if (!base.mingNpu) null else when { snap -> MingNpu.unavailable(ctx); mtk -> MingMtkNpu.unavailable(ctx); else -> MingNpu.unavailableAny(ctx) }
        val mingMarker = if (!base.mingNpu) null else if (snap) "骁龙 NPU" else if (mtk) "天玑 NPU" else null
        if (npuSkipWhy != null) backends.put(JSONObject().put("backend", mingLabel).put("skipped", npuSkipWhy).put("voice", mingVoice))
        else backends.put(runBackend(ctx, mingLabel, ming.copy(mingNpu = base.mingNpu), listOf(ZH_SHORT, ZH_LONG, EN_SHORT), threads, outDir, onLine, expectNpuMarker = mingMarker).put("voice", mingVoice))

        root.put("backends", backends).put("state_end", state(ctx)).put("finished", SimpleDateFormat("yyyyMMdd-HHmmss", Locale.US).format(Date()))
        // 全程最高温控等级
        var maxT = -1
        for (i in 0 until backends.length()) backends.getJSONObject(i).optJSONArray("cases")?.let { cs ->
            for (k in 0 until cs.length()) cs.getJSONObject(k).optJSONArray("runs")?.let { rs ->
                for (r in 0 until rs.length()) maxT = maxOf(maxT, rs.getJSONObject(r).getJSONObject("after").optInt("thermal", -1)) } }
        root.put("thermal_max", maxT)
        File(outDir, "bench.json").writeText(root.toString(2))

        for (i in 0 until backends.length()) {
            val b = backends.getJSONObject(i); val name = b.optString("backend")
            if (b.has("skipped")) { sum.append("$name：${tr("跳过")}（${b.optString("skipped")}）\n"); continue }
            sum.append("$name：${tr("加载")} ${b.optLong("load_ms")} ms，${tr("峰值")} ${b.optLong("peak_vmhwm_mib")} MiB\n")
            val cs = b.getJSONArray("cases")
            for (k in 0 until cs.length()) { val c = cs.getJSONObject(k)
                if (c.has("error")) sum.append("  ${c.optString("id")}：${tr("失败")} ${c.optString("error")}\n")
                else sum.append("  %s：RTF %.2f，%s %.1f s，%s %.1f s\n".format(c.optString("id"), c.optDouble("rtf"), tr("首块"), c.optDouble("first_chunk_ms") / 1000, tr("总"), c.optDouble("synth_ms") / 1000))
            }
        }
        val b0 = root.getJSONObject("state_start").getJSONObject("battery").optInt("pct"); val b1 = root.getJSONObject("state_end").getJSONObject("battery").optInt("pct")
        sum.append(tr("温控最高 {0}，电量 {1}% → {2}%", maxT, b0, b1))
        L.i("===== TTS 基准完成 → ${outDir.absolutePath}\n$sum")
        return sum.toString()
    }

    /** 把最近一次结果（bench.json + WAV）和日志打成一个 zip，放在 cache/benchshare/ 供分享 */
    fun zip(ctx: Context): File {
        val dir = lastDir ?: (ctx.getExternalFilesDir(null) ?: ctx.filesDir).let { File(it, "bench") }.listFiles()?.filter { it.isDirectory }?.maxByOrNull { it.name }
            ?: throw IllegalStateException(tr("还没有基准结果"))
        val outDir = File(ctx.cacheDir, "benchshare").apply { mkdirs(); listFiles()?.forEach { it.delete() } }
        val dev = Build.MODEL.replace(Regex("[^A-Za-z0-9_-]"), "")
        val out = File(outDir, "micmask-tts-bench-$dev-${dir.name}.zip")
        val log = runCatching { L.zipForFeedback(ctx, 8L shl 20) }.getOrNull()
        ZipOutputStream(out.outputStream().buffered()).use { z ->
            for (f in dir.listFiles().orEmpty().sortedBy { it.name }) { z.putNextEntry(ZipEntry(f.name)); f.inputStream().use { it.copyTo(z) }; z.closeEntry() }
            if (log != null) { z.putNextEntry(ZipEntry("logs.zip")); log.inputStream().use { it.copyTo(z) }; z.closeEntry() }
        }
        return out
    }
}
