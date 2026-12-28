package com.taocrypt.micmask

import android.content.Context
import android.speech.tts.TextToSpeech
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.net.HttpURLConnection
import java.net.URL

/**
 * TTS 一键自测（真机一轮测全流程用）。依次：
 *  1. 每个可用后端（GSV / Ming / 远程）：固定种子 1895、清缓存，冷启动合成短中文（Ming、远程再加短英文和一段长中文），
 *     记加载耗时、分阶段耗时、RTF、峰值内存；再跑一次同样文本确认缓存命中。
 *  2. 本机 HTTP 接口：开着就请求 /health 与 /tts。
 *  3. 系统 TTS：查 MicMask 是否已注册为引擎、是否是默认引擎。
 * 报告：<外部目录>/tts_selftest.json；音频：output/selftest 目录下的 wav。返回给人看的摘要。
 */
object TtsSelfTest {
    private const val SEED = 1895L
    private val ZH_SHORT = "傍晚的风从山口吹过来，远处的云慢慢染成了金色。"
    private val ZH_LONG = "今天下午我们在会议室把新版本过了一遍，大家都觉得声音自然了很多。下周三，也就是12月30日，可以先发给大约20%的用户试用。"
    private val EN_SHORT = "The evening wind drifts down from the hills, and the far clouds slowly turn to gold."

    fun run(ctx: Context, base: TtsHub.Opts, onLine: (String) -> Unit): String {
        val ext = ctx.getExternalFilesDir(null) ?: ctx.filesDir
        val outDir = File(ext, "output/selftest").apply { mkdirs() }
        val root = JSONObject().put("time", System.currentTimeMillis()).put("device", "${android.os.Build.MANUFACTURER} ${android.os.Build.MODEL}")
            .put("soc", if (android.os.Build.VERSION.SDK_INT >= 31) android.os.Build.SOC_MODEL else android.os.Build.HARDWARE)
            .put("sdk", android.os.Build.VERSION.SDK_INT)
        val sum = StringBuilder()
        val backends = JSONArray()
        for (id in listOf(TtsHub.GSV, TtsHub.MING, TtsHub.REMOTE)) {
            val o = base.copy(backend = id, seedLocked = true, seed = SEED, mingNpu = false)
            val j = JSONObject().put("backend", id)
            val why = TtsHub.unavailable(ctx, o)
            if (why != null) { j.put("skipped", why); backends.put(j); sum.append("$id：跳过（$why）\n"); continue }
            onLine(tr("自测：{0} 加载并合成…", id))
            TtsHub.release(); TtsHub.cache.clear(); System.gc()
            // 清掉进程峰值内存记录（VmHWM），让每个后端的峰值各算各的（Linux 4.0+；失败就是累计值）
            j.put("peak_reset", runCatching { File("/proc/self/clear_refs").writeText("5"); true }.getOrDefault(false))
            val cases = if (id == TtsHub.GSV) listOf("zh_short" to ZH_SHORT, "zh_long" to ZH_LONG)
                        else listOf("zh_short" to ZH_SHORT, "en_short" to EN_SHORT, "zh_long" to ZH_LONG)
            val arr = JSONArray()
            for ((k, pair) in cases.withIndex()) {
                val (name, text) = pair
                onLine(tr("自测：{0} {1}（{2}/{3}）…", id, name, k + 1, cases.size))
                val t0 = System.currentTimeMillis()
                val c = JSONObject().put("case", name).put("text", text)
                runCatching { TtsHub.synthesize(ctx, text, o) }.onSuccess { r ->
                    val wall = System.currentTimeMillis() - t0
                    val sec = r.audio.size.toDouble() / r.sampleRate
                    c.put("ok", true).put("audio_s", sec).put("wall_ms", wall).put("synth_ms", r.synthMs)
                        .put("rtf", if (sec > 0) r.synthMs / 1000.0 / sec else 0.0).put("segments", r.segments).put("steps", r.steps)
                        .put("stage_ms", JSONObject(r.stageMs as Map<*, *>)).put("peak_rss_mib", micmask.core.MingEngine.peakRssMiB())
                        .put("log", r.log)
                    File(outDir, "${id}_$name.wav").writeBytes(WavBytes.encode16(peakNorm(r.audio), r.sampleRate))
                    if (k == 0) {
                        // 第一句再跑一次：应全部命中缓存
                        val r2 = TtsHub.synthesize(ctx, text, o)
                        c.put("cache_hits_rerun", r2.cacheHits).put("cache_rerun_ms", r2.synthMs)
                    }
                    sum.append("%s %s：%.2f s 音频，RTF %.2f，峰值 %d MiB\n".format(id, name, sec, if (sec > 0) r.synthMs / 1000.0 / sec else 0.0, micmask.core.MingEngine.peakRssMiB()))
                }.onFailure { e ->
                    c.put("ok", false).put("error", e.message ?: e.toString())
                    sum.append("$id $name：失败 ${e.message}\n")
                }
                arr.put(c)
            }
            j.put("cases", arr); backends.put(j)
        }
        TtsHub.release()
        root.put("backends", backends)

        // Ming + NPU（骁龙 QNN / 天玑 LiteRT，按芯片）：短中文跑一次，确认 flow 真在 NPU 上
        if (MingAssetStore.ready(ctx) && MingNpu.unavailableAny(ctx) == null) {
            onLine(tr("自测：Ming NPU…"))
            val c = JSONObject()
            runCatching {
                TtsHub.release(); TtsHub.cache.clear()
                val t0 = System.currentTimeMillis()
                val r = TtsHub.synthesize(ctx, ZH_SHORT, base.copy(backend = TtsHub.MING, mingNpu = true, seedLocked = true, seed = SEED))
                val sec = r.audio.size.toDouble() / r.sampleRate
                val onNpu = r.log.contains("骁龙 NPU") || r.log.contains("天玑 NPU")
                val fbFrames = r.stageMs["npu_fallback_frames"] ?: 0L
                c.put("wall_ms", System.currentTimeMillis() - t0).put("rtf", r.synthMs / 1000.0 / sec).put("stage_ms", JSONObject(r.stageMs as Map<*, *>))
                    .put("log", r.log).put("on_npu", onNpu).put("npu_fallback_frames", fbFrames)
                    .put("npu_kind", when { r.log.contains("天玑 NPU") -> "ming_mtk_npu"; onNpu -> "ming_npu"; else -> "cpu_fallback" })
                File(outDir, "ming_npu_zh_short.wav").writeBytes(WavBytes.encode16(peakNorm(r.audio), r.sampleRate))
                sum.append("Ming NPU zh_short：RTF %.2f%s\n".format(r.synthMs / 1000.0 / sec,
                    if (!onNpu) tr("（NPU 未生效）") else if (fbFrames > 0) tr("（单帧回退 CPU {0} 帧）", fbFrames) else ""))
                TtsHub.release()
            }.onFailure { c.put("error", it.message); sum.append(tr("Ming NPU：失败 {0}\n", it.message)) }
            root.put("ming_npu", c)
        }

        // Ming 建音色：用 debug 包里的上游参考音频 lingguang.wav 建一个，和 Python 预算的内置音色比说话人向量，再用它合成一句
        if (MingAssetStore.ready(ctx) && MingAssetStore.cloneReady(ctx) && runCatching { ctx.assets.open("ming_bench/lingguang.wav").close() }.isSuccess) {
            onLine(tr("自测：Ming 建音色…"))
            val c = JSONObject()
            runCatching {
                val wav = File(ctx.cacheDir, "selftest_lingguang.wav")
                ctx.assets.open("ming_bench/lingguang.wav").use { i -> wav.outputStream().use { i.copyTo(it) } }
                val t0 = System.currentTimeMillis()
                val name = MingVoices.create(ctx, android.net.Uri.fromFile(wav), "selftest_clone", MingBackend.REF_TEXT_DEFAULT) {}
                c.put("create_ms", System.currentTimeMillis() - t0)
                val (mine, _) = MingVoices.load(ctx, name); val (ref, _) = MingVoices.load(ctx, MingVoices.BUILTIN)
                fun cos(a: FloatArray, b: FloatArray): Double { var d = 0.0; var x = 0.0; var y = 0.0; for (i in a.indices) { d += a[i] * b[i]; x += a[i] * a[i]; y += b[i] * b[i] }; return d / Math.sqrt(x * y) }
                c.put("frames", mine.frames).put("frames_python", ref.frames).put("spk_cos_vs_python", cos(mine.spk, ref.spk))
                if (mine.frames == ref.frames) c.put("lat_cos_vs_python", cos(mine.lat, ref.lat))
                val r = TtsHub.synthesize(ctx, ZH_SHORT, base.copy(backend = TtsHub.MING, mingVoice = name, seedLocked = true, seed = SEED))
                File(outDir, "ming_clone_zh_short.wav").writeBytes(WavBytes.encode16(peakNorm(r.audio), r.sampleRate))
                c.put("synth_rtf", r.synthMs / 1000.0 / (r.audio.size.toDouble() / r.sampleRate))
                sum.append(tr("Ming 建音色：{0} ms，说话人向量与 Python 相似度 %.4f\n", c.optLong("create_ms")).format(c.optDouble("spk_cos_vs_python")))
                TtsHub.release()
            }.onFailure { c.put("error", it.message); sum.append(tr("Ming 建音色：失败 {0}\n", it.message)) }
            root.put("ming_clone", c)
        }

        // 本机 HTTP 接口
        val p = Prefs.main(ctx)
        val http = JSONObject().put("enabled", p.getBoolean("ttsHttpOn", false)).put("running", TtsHttpServer.running)
        if (TtsHttpServer.running) {
            onLine(tr("自测：本机接口…"))
            val port = p.getInt("ttsHttpPort", TtsHttpServer.DEFAULT_PORT); val token = p.getString("ttsHttpToken", "") ?: ""
            fun get(path: String): Pair<Int, ByteArray> {
                val c = (URL("http://127.0.0.1:$port$path").openConnection() as HttpURLConnection).apply {
                    connectTimeout = 3000; readTimeout = 180_000; if (token.isNotBlank()) setRequestProperty("Authorization", "Bearer $token") }
                return try { c.responseCode to ((if (c.responseCode == 200) c.inputStream else c.errorStream)?.use { it.readBytes() } ?: ByteArray(0)) } finally { c.disconnect() }
            }
            runCatching {
                val (hc, hb) = get("/health"); http.put("health", hc).put("health_body", String(hb))
                val t0 = System.currentTimeMillis()
                val (tc, tb) = get("/tts?text=" + java.net.URLEncoder.encode("接口测试，一二三。", "UTF-8") + "&seed=$SEED")
                http.put("tts", tc).put("tts_bytes", tb.size).put("tts_ms", System.currentTimeMillis() - t0)
                if (tc == 200) File(outDir, "http_tts.wav").writeBytes(tb) else http.put("tts_error", String(tb).take(300))
                sum.append(tr("本机接口：health {0}，tts {1}（{2} 字节）\n", hc, tc, tb.size))
            }.onFailure { http.put("error", it.message); sum.append(tr("本机接口：失败 {0}\n", it.message)) }
        } else sum.append(tr("本机接口：未开启\n"))
        root.put("http", http)

        // 系统 TTS 引擎
        runCatching {
            val lock = Object(); var engines: List<String> = emptyList(); var def = ""
            var tts: TextToSpeech? = null
            tts = TextToSpeech(ctx) { _ ->
                engines = tts?.engines?.map { it.name } ?: emptyList(); def = tts?.defaultEngine ?: ""
                synchronized(lock) { lock.notifyAll() }
            }
            synchronized(lock) { lock.wait(5000) }
            tts.shutdown()
            val reg = ctx.packageName in engines
            root.put("system_tts", JSONObject().put("registered", reg).put("default", def == ctx.packageName).put("engines", JSONArray(engines)))
            sum.append(tr("系统 TTS：{0}，{1}\n", if (reg) tr("已注册") else tr("未注册"), if (def == ctx.packageName) tr("是默认引擎") else tr("默认引擎 {0}", def)))
        }.onFailure { root.put("system_tts", JSONObject().put("error", it.message)) }

        val f = File(ext, "tts_selftest.json"); f.writeText(root.toString(2))
        L.i("TTS 自测完成 → ${f.absolutePath}\n$sum")
        return sum.toString().trimEnd() + "\n" + tr("报告：{0}", f.absolutePath)
    }
}
