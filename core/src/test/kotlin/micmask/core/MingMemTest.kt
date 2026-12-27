package micmask.core

import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

/**
 * Ming 内存/速度剖析（需要模型）：MING_DIR=… ./gradlew :core:test --tests micmask.core.MingMemTest
 * 打印加载后常驻、每次合成的峰值（VmHWM，合成前写 clear_refs 清零）与分阶段耗时。线程数 MING_THREADS（默认 2）。
 */
class MingMemTest {
    private fun status(k: String): Long = File("/proc/self/status").readLines().first { it.startsWith(k) }.split(Regex("\\s+"))[1].toLong() / 1024
    private fun resetPeak() = runCatching { File("/proc/self/clear_refs").writeText("5") }.isSuccess

    @Test fun profile() {
        val dir = System.getenv("MING_DIR")?.let(::File)
        assumeTrue("未设 MING_DIR，跳过", dir != null && dir.isDirectory)
        val bench = File(System.getProperty("user.dir")).resolve("../app/src/debug/assets/ming_bench").canonicalFile
        val voice = File(bench, "voice.bin").inputStream().use(MingBenchFiles::readVoice)
        val threads = System.getenv("MING_THREADS")?.toInt() ?: 2
        System.gc()
        val base = status("VmRSS")
        val e = MingEngine(dir!!)
        val t0 = System.currentTimeMillis()
        val info = e.load(threads)
        println("MEM base=${base}MiB load=${System.currentTimeMillis() - t0}ms afterLoad=${status("VmRSS")}MiB (+${status("VmRSS") - base}) $info")
        // 从文字分词建提示词（带 textPos），同一句重合成也只复用到目标文本之前，和真机基准口径一致
        val tok = QwenTokenizer.load(dir)
        val texts = mapOf("zh_short" to "傍晚的风从山口吹过来，远处的云慢慢染成了金色。",
            "zh_pen" to "窗边坐着几个备考的学生，他们埋头翻书，笔尖在纸上沙沙作响。",
            "en_short" to "The evening wind drifts down from the hills, and the far clouds slowly turn to gold.")
        for (name in listOf("zh_short", "zh_short", "zh_pen", "en_short")) {
            val p = MingPrompt.build(tok, "诶，你今天有空吗？我们能不能聊聊这件事啊？", texts.getValue(name), voice.frames)
            System.gc(); resetPeak()
            val before = status("VmRSS")
            val (wav, t) = e.synthesize(p, voice, seed = 1895)
            val sec = wav.size / MingEngine.SAMPLE_RATE.toDouble()
            println("MEM $name rssBefore=${before}MiB peak=${status("VmHWM")}MiB (+${status("VmHWM") - base} over base) after=${status("VmRSS")}MiB " +
                "audio=${"%.2f".format(sec)}s rtf=${"%.2f".format(t.totalMs / 1000.0 / sec)} $t")
        }
        e.close()
    }
}

/** mmap 嵌入表与 ORT 会话（Gather→Cast）逐位一致 */
class MmapEmbeddingTest {
    @Test fun matchesOrtSession() {
        val dir = System.getenv("MING_DIR")?.let(::File)
        assumeTrue("未设 MING_DIR，跳过", dir != null && File(dir, "token_embedding.onnx").isFile)
        val f = File(dir, "token_embedding.onnx")
        val emb = MmapEmbedding(f)
        check(emb.rows == 151936 && emb.dim == 896) { "形状 ${emb.rows}x${emb.dim}" }
        val ids = intArrayOf(0, 1, 151643, 151652, 151705, 151706, 151935, 104, 99489, 3837)
        val mine = emb.lookup(ids)
        val env = ai.onnxruntime.OrtEnvironment.getEnvironment()
        val ref = env.createSession(f.absolutePath).use { s ->
            ai.onnxruntime.OnnxTensor.createTensor(env, java.nio.LongBuffer.wrap(LongArray(ids.size) { ids[it].toLong() }), longArrayOf(1, ids.size.toLong())).use { t ->
                s.run(mapOf("input_ids" to t)).use { r -> val b = (r.get(0) as ai.onnxruntime.OnnxTensor).floatBuffer; FloatArray(b.remaining()).also { b.get(it) } }
            }
        }
        check(ref.size == mine.size)
        for (i in ref.indices) check(java.lang.Float.floatToIntBits(ref[i]) == java.lang.Float.floatToIntBits(mine[i])) { "第 $i 个不一致：${ref[i]} vs ${mine[i]}" }
    }
}
