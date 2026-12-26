package micmask.core

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

/**
 * Kotlin Qwen2 分词与 Python tokenizers 0.22 对拍。需要词表：MING_DIR=<ming 模型目录>（vocab.json / merges.txt / added_tokens.json），
 * 没设时跳过。对拍数据由 tools/ming_tok_fixture.py 生成。
 */
class QwenTokenizerTest {
    private fun dir(): File? = System.getenv("MING_DIR")?.let(::File)?.takeIf { d -> QwenTokenizer.FILES.all { File(d, it).isFile } }

    @Test fun matchesPythonFixture() {
        val d = dir(); assumeTrue("未设 MING_DIR 或缺词表，跳过", d != null)
        val t0 = System.nanoTime()
        val tok = QwenTokenizer.load(d!!)
        println("加载 ${(System.nanoTime() - t0) / 1_000_000} ms")
        @Suppress("UNCHECKED_CAST")
        val cases = MiniJson.parse(javaClass.getResource("/ming_tok_fixture.json")!!.readText()) as List<Map<String, Any?>>
        val bad = ArrayList<String>()
        for (c in cases) {
            val text = c["text"] as String
            val want = (c["ids"] as List<*>).map { (it as Number).toInt() }.toIntArray()
            val got = tok.encode(text)
            if (!want.contentEquals(got)) bad += "「$text」\n  py=${want.toList()}\n  kt=${got.toList()}"
        }
        bad.take(10).forEach(::println)
        assertEquals("${bad.size}/${cases.size} 条不一致", 0, bad.size)
    }

    /** 用 Kotlin 拼出的提示词与 debug 资产里 Python 预算的 .ids 完全一致 */
    @Test fun promptMatchesBenchIds() {
        val d = dir(); assumeTrue("未设 MING_DIR 或缺词表，跳过", d != null)
        val tok = QwenTokenizer.load(d!!)
        val bench = File(System.getProperty("user.dir")).resolve("../app/src/debug/assets/ming_bench").canonicalFile
        val voice = File(bench, "voice.bin").inputStream().use(MingBenchFiles::readVoice)
        val ref = "诶，你今天有空吗？我们能不能聊聊这件事啊？"   // 与 ming_bench_prep.py 用法里的 --ref-text 相同
        for (name in listOf("zh_short", "zh_long", "en_short")) {
            val want = File(bench, "$name.ids").inputStream().use(MingBenchFiles::readPrompt)
            val got = MingPrompt.build(tok, ref, want.text, voice.frames)
            assertEquals(name, want.spkPos, got.spkPos)
            assertEquals(name, want.latPos, got.latPos)
            assertArrayEquals(name, want.ids, got.ids)
        }
    }
}
