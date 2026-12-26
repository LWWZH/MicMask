package micmask.core

import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

/**
 * 需要模型：MING_DIR=<ming-3.0-tts-0.5b-onnx 目录> ./gradlew :core:test --tests micmask.core.MingEngineTest
 * 没设环境变量时跳过。输入来自 app/src/debug/assets/ming_bench（tools/ming_bench_prep.py）。
 */
class MingEngineTest {
    @Test fun synthesizesBenchPrompts() {
        val dir = System.getenv("MING_DIR")?.let(::File)
        assumeTrue("未设 MING_DIR，跳过", dir != null && dir.isDirectory)
        val bench = File(System.getProperty("user.dir")).resolve("../app/src/debug/assets/ming_bench").canonicalFile
        val voice = File(bench, "voice.bin").inputStream().use(MingBenchFiles::readVoice)
        val e = MingEngine(dir!!)
        check(e.missing().isEmpty()) { "缺 ${e.missing()}" }
        println(e.load(threads = 2))
        val out = File(System.getenv("MING_OUT") ?: "build/ming").also { it.mkdirs() }
        for (name in listOf("zh_short", "en_short")) {
            val p = File(bench, "$name.ids").inputStream().use(MingBenchFiles::readPrompt)
            val (wav, t) = e.synthesize(p, voice, seed = 1895)
            check(wav.size == t.frames * MingEngine.SAMPLES_PER_FRAME) { "波形长度 ${wav.size} 与帧数 ${t.frames} 不符" }
            check(t.frames in 10 until MingEngine.MAX_FRAMES) { "$name 帧数 ${t.frames}：没有正常判停" }
            val sec = wav.size / MingEngine.SAMPLE_RATE.toDouble()
            println("$name「${p.text}」${"%.2f".format(sec)} s  $t  rtf=${"%.2f".format(t.totalMs / 1000.0 / sec)} peak=${MingEngine.peakRssMiB()}MiB")
            Wav.write(File(out, "$name.wav"), wav, MingEngine.SAMPLE_RATE)
        }
        e.close()
    }

    /** 端到端：文字 → Kotlin 分词与提示词 → 合成（不依赖预算 .ids） */
    @Test fun synthesizesFromText() {
        val dir = System.getenv("MING_DIR")?.let(::File)
        assumeTrue("未设 MING_DIR，跳过", dir != null && dir.isDirectory && QwenTokenizer.FILES.all { File(dir, it).isFile })
        val bench = File(System.getProperty("user.dir")).resolve("../app/src/debug/assets/ming_bench").canonicalFile
        val voice = File(bench, "voice.bin").inputStream().use(MingBenchFiles::readVoice)
        val tok = QwenTokenizer.load(dir!!)
        val e = MingEngine(dir); println(e.load(threads = 2))
        val out = File(System.getenv("MING_OUT") ?: "build/ming").also { it.mkdirs() }
        val text = "今天是2026年12月27日，Hello MicMask！"
        val p = MingPrompt.build(tok, "诶，你今天有空吗？我们能不能聊聊这件事啊？", text, voice.frames)
        val (wav, t) = e.synthesize(p, voice, seed = 1895)
        check(t.frames in 10 until MingEngine.MAX_FRAMES) { "帧数 ${t.frames}：没有正常判停" }
        println("text「$text」${"%.2f".format(wav.size / MingEngine.SAMPLE_RATE.toDouble())} s  $t")
        Wav.write(File(out, "from_text.wav"), wav, MingEngine.SAMPLE_RATE)
        e.close()
    }
}
