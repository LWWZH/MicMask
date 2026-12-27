package micmask.core

import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File
import kotlin.math.abs
import kotlin.math.log10

/**
 * 流式 vocoder 与整句一次输出对比（需要模型）：MING_DIR=… ./gradlew :core:test --tests micmask.core.MingStreamTest
 * 同一种子各跑一次整句、一次流式，比 SNR、块边界跳变、首块时间。WAV 写到 MING_OUT（默认 build/ming）。
 * 额外文字用 MING_STREAM_TEXT（Kotlin 分词），默认含「笔尖在纸上沙沙作响」那句（真机 ASR 有误的一句）。
 */
class MingStreamTest {
    @Test fun streamMatchesWhole() {
        val dir = System.getenv("MING_DIR")?.let(::File)
        assumeTrue("未设 MING_DIR，跳过", dir != null && dir.isDirectory && QwenTokenizer.FILES.all { File(dir, it).isFile })
        val bench = File(System.getProperty("user.dir")).resolve("../app/src/debug/assets/ming_bench").canonicalFile
        val voice = File(bench, "voice.bin").inputStream().use(MingBenchFiles::readVoice)
        val tok = QwenTokenizer.load(dir!!)
        val e = MingEngine(dir); println(e.load(System.getenv("MING_THREADS")?.toInt() ?: 2))
        val out = File(System.getenv("MING_OUT") ?: "build/ming").also { it.mkdirs() }
        val text = System.getenv("MING_STREAM_TEXT") ?: "窗边坐着几个备考的学生，他们埋头翻书，笔尖在纸上沙沙作响。"
        val prompts = listOf("zh_short" to File(bench, "zh_short.ids").inputStream().use(MingBenchFiles::readPrompt),
            "pen" to MingPrompt.build(tok, "诶，你今天有空吗？我们能不能聊聊这件事啊？", text, voice.frames))
        for ((name, p) in prompts) {
            val (whole, tw) = e.synthesize(p, voice, seed = 1895)
            val chunks = ArrayList<Int>()
            val (st, ts) = e.synthesize(p, voice, seed = 1895, onAudio = { chunks.add(it.size / MingEngine.SAMPLES_PER_FRAME) })
            check(st.size == whole.size) { "$name 长度 ${st.size} vs ${whole.size}" }
            var sig = 0.0; var err = 0.0
            for (i in whole.indices) { sig += whole[i].toDouble() * whole[i]; val d = (st[i] - whole[i]).toDouble(); err += d * d }
            val snr = if (err == 0.0) Double.POSITIVE_INFINITY else 10 * log10(sig / err)
            // 块边界处相邻样本差，与整句同位置比
            var off = 0; var jump = 0.0
            for (c in chunks.dropLast(1)) { off += c * MingEngine.SAMPLES_PER_FRAME; jump = maxOf(jump, abs((st[off] - st[off - 1]) - (whole[off] - whole[off - 1])).toDouble()) }
            println("STREAM $name「${p.text}」frames=${ts.frames} chunks=$chunks snr=${"%.1f".format(snr)}dB boundaryJumpDiff=${"%.2e".format(jump)}\n" +
                "  whole:  $tw\n  stream: $ts")
            check(snr > 60) { "$name 流式与整句差太多：$snr dB" }
            check(chunks.first() == MingEngine.STREAM_FIRST) { "首块帧数 ${chunks.first()}" }
            Wav.write(File(out, "${name}_whole.wav"), whole, MingEngine.SAMPLE_RATE)
            Wav.write(File(out, "${name}_stream.wav"), st, MingEngine.SAMPLE_RATE)
        }
        e.close()
    }
}
