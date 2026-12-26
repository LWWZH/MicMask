package com.taocrypt.micmask

import android.content.Context
import android.os.Build
import micmask.core.MingBenchFiles
import micmask.core.MingEngine
import micmask.core.Wav
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

/**
 * Ming-3.0-tts-0.5B 真机基准（仅 debug 包，路线第 2 步）。文件驱动，和 TTSAUTORUN 一样：
 * ```
 * <外部目录>/MINGBENCH          存在即触发
 * <外部目录>/ming/              模型：llm_decode.onnx llm_weights.bin flow_head.onnx aggregator.onnx vocoder.onnx token_embedding.onnx
 * <外部目录>/ming_threads.txt   可选，ORT 线程数（默认 4）
 * <外部目录>/ming_runs.txt      可选，每条测几次（默认 3，另加 1 次预热不计）
 * ```
 * 结果：`<外部目录>/ming_bench.json`（每次的分阶段耗时、RTF、峰值 VmHWM）和 `<外部目录>/output/ming/<名称>.wav`。
 * 音色与 token id 是电脑上预先算好的（assets/ming_bench，见 tools/ming_bench_prep.py），
 * 所以只测 AR + flow + 声码器，不含分词与参考音频特征提取。
 */
object MingBench {
    private const val TAG = "MingBench"
    private val PROMPTS = listOf("zh_short", "zh_long", "en_short")

    fun requested(ctx: Context): Boolean =
        BuildConfig.DEBUG && ctx.getExternalFilesDir(null)?.let { File(it, "MINGBENCH").exists() } == true

    fun run(ctx: Context) {
        val ext = ctx.getExternalFilesDir(null) ?: return
        val out = File(ext, "ming_bench.json")
        val rep = JSONObject()
        fun intFile(n: String, d: Int) = File(ext, n).takeIf { it.exists() }?.readText()?.trim()?.toIntOrNull() ?: d
        val threads = intFile("ming_threads.txt", 4)
        val runs = intFile("ming_runs.txt", 3).coerceIn(1, 10)
        rep.put("device", "${Build.MANUFACTURER} ${Build.MODEL}")
        rep.put("soc", if (Build.VERSION.SDK_INT >= 31) "${Build.SOC_MANUFACTURER} ${Build.SOC_MODEL}" else Build.HARDWARE)
        rep.put("sdk", Build.VERSION.SDK_INT)
        rep.put("threads", threads); rep.put("runs", runs)
        rep.put("model", "KuroiSenko/ming-3.0-tts-0.5b-onnx@761bd0dc, decode-only")
        L.i("=== $TAG 触发 threads=$threads runs=$runs ===")
        val dir = File(ext, "ming")
        val e = MingEngine(dir)
        try {
            val miss = e.missing()
            require(miss.isEmpty()) { "ming/ 缺少：" + miss.joinToString() }
            rep.put("model_mb", MingEngine.FILES.sumOf { File(dir, it).length() } / 1_000_000)
            val rssBefore = MingEngine.peakRssMiB()
            val t0 = System.currentTimeMillis()
            val info = e.load(threads)
            rep.put("load_ms", System.currentTimeMillis() - t0)
            rep.put("rss_before_mib", rssBefore)
            L.i("$TAG $info")
            val voice = ctx.assets.open("ming_bench/voice.bin").use(MingBenchFiles::readVoice)
            val wavDir = File(ext, "output/ming").also { it.mkdirs() }
            val results = JSONArray()
            for (name in PROMPTS) {
                val p = ctx.assets.open("ming_bench/$name.ids").use(MingBenchFiles::readPrompt)
                for (k in 0..runs) {
                    val (wav, t) = e.synthesize(p, voice, seed = 1895L + k)
                    val sec = wav.size.toDouble() / MingEngine.SAMPLE_RATE
                    val o = JSONObject()
                        .put("name", name).put("warmup", k == 0).put("run", k)
                        .put("text", p.text).put("audio_s", "%.2f".format(sec).toDouble())
                        .put("total_ms", t.totalMs).put("rtf", "%.2f".format(t.totalMs / 1000.0 / sec).toDouble())
                        .put("frames", t.frames).put("ar_ms_per_frame", "%.1f".format(t.arMsPerFrame()).toDouble())
                        .put("embed_ms", t.embedMs).put("prefill_ms", t.prefillMs).put("prefill_tokens", t.prefillTokens)
                        .put("flow_ms", t.flowMs).put("agg_ms", t.aggMs).put("decode_ms", t.decodeMs)
                        .put("vocoder_ms", t.vocoderMs).put("peak_rss_mib", MingEngine.peakRssMiB())
                    results.put(o)
                    L.i("$TAG $name run=$k ${"%.2f".format(sec)}s rtf=${o.get("rtf")} $t peak=${o.get("peak_rss_mib")}MiB")
                    if (k == 1) Wav.write(File(wavDir, "$name.wav"), wav, MingEngine.SAMPLE_RATE)
                    rep.put("results", results)
                    out.writeText(rep.toString(1))
                }
            }
            rep.put("peak_rss_mib", MingEngine.peakRssMiB())
            rep.put("ok", true)
            L.i("=== $TAG DONE === ${out.absolutePath}")
        } catch (t: Throwable) {
            rep.put("ok", false).put("error", "${t.javaClass.simpleName}: ${t.message}")
            L.e("=== $TAG FAILED ===", t)
        } finally {
            e.close()
            out.writeText(rep.toString(1))
        }
    }
}
