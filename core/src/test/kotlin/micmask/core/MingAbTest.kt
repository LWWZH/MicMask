package micmask.core

import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

/**
 * 批量预填 vs 逐 token 预填的听感 A/B（需要模型；MING_AB=1 才跑，较慢）。每种模式 × 种子 × 文本写一条 WAV 到 MING_OUT/ab，
 * 之后用 ASR 脚本比可懂度。
 */
class MingAbTest {
    @Test fun batchVsStep() {
        val dir = System.getenv("MING_DIR")?.let(::File)
        assumeTrue("未设 MING_DIR / MING_AB，跳过", dir != null && System.getenv("MING_AB") == "1")
        val bench = File(System.getProperty("user.dir")).resolve("../app/src/debug/assets/ming_bench").canonicalFile
        val voice = File(bench, "voice.bin").inputStream().use(MingBenchFiles::readVoice)
        val tok = QwenTokenizer.load(dir!!)
        val out = File(System.getenv("MING_OUT") ?: "build/ming", "ab").also { it.mkdirs() }
        val texts = listOf("pen" to "窗边坐着几个备考的学生，他们埋头翻书，笔尖在纸上沙沙作响。",
            "short" to "傍晚的风从山口吹过来，远处的云慢慢染成了金色。",
            "seg5" to "整个校园在新的一天里显得安静而充满希望。").filter { it.first in (System.getenv("MING_AB_TEXTS") ?: "pen,seg5").split(",") }
        val seeds = (System.getenv("MING_AB_SEEDS") ?: "1895,1,2,3").split(",").map { it.trim().toLong() }
        for (mode in listOf("batch", "step")) {
            if (mode == "batch") System.setProperty("micmask.ming.batch", "1") else System.clearProperty("micmask.ming.batch")
            val e = MingEngine(dir); println("AB load $mode: " + e.load(2))
            for ((name, text) in texts) for (seed in seeds) {
                val p = MingPrompt.build(tok, "诶，你今天有空吗？我们能不能聊聊这件事啊？", text, voice.frames)
                val (wav, t) = e.synthesize(p, voice, seed = seed)
                println("AB $mode $name seed=$seed frames=${t.frames} prefill=${t.prefillMs}")
                Wav.write(File(out, "${mode}_${name}_$seed.wav"), wav, MingEngine.SAMPLE_RATE)
            }
            e.close()
        }
        System.clearProperty("micmask.ming.batch")
    }
}
