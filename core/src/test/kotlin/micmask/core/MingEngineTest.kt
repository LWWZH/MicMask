package micmask.core

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File
import java.nio.FloatBuffer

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

    /**
     * FlowRunner 路径（骁龙 QNN / 天玑 LiteRT 都走这里）：用同一个 ORT flow 会话包成 FlowRunner，
     * 与 CPU 路径同种子同提示词合成，波形应逐样本相同（runner 只换调用方式，不换数值）；
     * 流式回调那条分支（onAudio）也走一遍，拼接结果同样应相同。
     */
    @Test fun synthesizesViaFlowRunner() {
        val dir = System.getenv("MING_DIR")?.let(::File)
        assumeTrue("未设 MING_DIR，跳过", dir != null && dir.isDirectory)
        val bench = File(System.getProperty("user.dir")).resolve("../app/src/debug/assets/ming_bench").canonicalFile
        val voice = File(bench, "voice.bin").inputStream().use(MingBenchFiles::readVoice)
        val p = File(bench, "zh_short.ids").inputStream().use(MingBenchFiles::readPrompt)
        val e = MingEngine(dir!!)
        println(e.load(threads = 2))
        try {
            val (wavCpu, tCpu) = e.synthesize(p, voice, seed = 1895)
            val env = OrtEnvironment.getEnvironment()
            val cpu = e.flowCpu!!
            e.flowRunner = FlowRunner { noise, cond, hist, cfg ->
                fun t(a: FloatArray, vararg shape: Long) = OnnxTensor.createTensor(env, FloatBuffer.wrap(a), shape)
                val ins = mapOf(
                    "noise" to t(noise, 1, 1, 64), "cond" to t(cond, 1, 1, 896),
                    "latent_history" to t(hist, 1, 1, 64), "cfg_scale" to t(floatArrayOf(cfg)),
                )
                try { cpu.run(ins).use { r -> val b = (r.get(0) as OnnxTensor).floatBuffer; FloatArray(b.remaining()).also { b.get(it) } } }
                finally { ins.values.forEach { it.close() } }
            }
            val (wavRunner, tRunner) = e.synthesize(p, voice, seed = 1895)
            assertTrue("帧数不同：CPU ${tCpu.frames} vs runner ${tRunner.frames}", tCpu.frames == tRunner.frames)
            assertTrue("runner 路径波形与 CPU 不同", wavCpu.contentEquals(wavRunner))
            // 流式分支：onAudio 拼出的波形应等于整段结果
            val pieces = ArrayList<FloatArray>()
            val (wavStream, tStream) = e.synthesize(p, voice, seed = 1895, onAudio = { pieces += it })
            assertTrue("流式帧数不同", tStream.frames == tRunner.frames)
            assertTrue("流式 runner 波形与 CPU 不同", wavCpu.contentEquals(wavStream))
            val joined = FloatArray(pieces.sumOf { it.size }).also { a -> var o = 0; for (x in pieces) { System.arraycopy(x, 0, a, o, x.size); o += x.size } }
            assertTrue("流式分块拼接与整段不同", wavCpu.contentEquals(joined))
            println("flowRunner 路径：帧数 ${tRunner.frames}，与 CPU 波形逐样本相同（含流式）")
        } finally {
            e.flowRunner = null
            e.close()
        }
    }
}
