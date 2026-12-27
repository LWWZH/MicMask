package micmask.core

import java.io.File
import java.text.Normalizer
import java.util.regex.Pattern

/**
 * Qwen2 字节级 BPE 分词器（Ming-3.0-tts 用），与 HuggingFace tokenizers 0.22 对 tokenizer.json 的行为一致：
 *  1. 先按 added tokens（`<|im_start|>`、`<audio>` 等特殊词，不做规范化）整词切开，最长优先；
 *  2. 其余文本 NFC 规范化 → Qwen2 预分词正则（Isolated）→ GPT-2 字节到可见字符映射 → BPE 合并（按 merges.txt 排名）。
 * 只做编码（合成用不到解码）。文件：vocab.json、merges.txt、added_tokens.json（随模型下载）。
 * 对拍：core/src/test 的 QwenTokenizerTest 与 tools/ming_tok_fixture.py 生成的 Python 结果逐条比较。
 */
class QwenTokenizer(vocab: Map<String, Int>, merges: List<String>, added: Map<String, Int>) {
    companion object {
        val FILES = listOf("vocab.json", "merges.txt", "added_tokens.json")

        /**
         * Qwen2 tokenizer.json 里的预分词正则。Android 的 java.util.regex 不支持
         * UNICODE_CHARACTER_CLASS flag（编译时抛 IllegalArgumentException），所以不带 flag：
         * \s / \S 用 Unicode White_Space 的显式字符集展开，与 Rust 正则以及带该 flag 时
         * Java 的 \s 完全一致；收缩词用 [sS] 等显式大小写，避开 (?i:...) 在不同引擎上的差异。
         */
        private val WS = "\t\n\u000B\u000C\r\u0020\u0085\u00A0\u1680\u2000-\u200A\u2028\u2029\u202F\u205F\u3000"
        private val PRE = Pattern.compile(
            "'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD]" +
                "|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^$WS\\p{L}\\p{N}]+[\\r\\n]*" +
                "|[$WS]*[\\r\\n]+|[$WS]+(?![^$WS])|[$WS]+")

        /** GPT-2 的字节 → 可见 Unicode 字符表 */
        private val BYTE2CHAR: CharArray = run {
            val bs = ArrayList<Int>()
            bs += ('!'.code..'~'.code); bs += (0xA1..0xAC); bs += (0xAE..0xFF)
            val cs = ArrayList(bs); var n = 0
            for (b in 0..255) if (b !in bs) { bs += b; cs += 256 + n; n++ }
            CharArray(256).also { t -> for (i in bs.indices) t[bs[i]] = cs[i].toChar() }
        }

        fun load(dir: File): QwenTokenizer {
            @Suppress("UNCHECKED_CAST")
            fun map(n: String) = (MiniJson.parse(File(dir, n).readText()) as Map<String, Any?>).mapValues { (it.value as Number).toInt() }
            val merges = File(dir, "merges.txt").readLines().filter { it.isNotEmpty() && !it.startsWith("#version") }
            return QwenTokenizer(map("vocab.json"), merges, map("added_tokens.json"))
        }
    }

    private val vocab = HashMap(vocab)
    private val ranks = HashMap<String, Int>(merges.size * 2).apply {
        merges.forEachIndexed { i, m -> putIfAbsent(m, i) }   // 键为 "左 右"（与 merges.txt 原文一致）
    }
    private val added = HashMap(added)
    private val addedByFirst: Map<Char, List<String>> = added.keys.groupBy { it[0] }.mapValues { e -> e.value.sortedByDescending { it.length } }
    private val cache = object : LinkedHashMap<String, IntArray>(256, 0.75f, true) {
        override fun removeEldestEntry(e: MutableMap.MutableEntry<String, IntArray>?) = size > 4096
    }

    fun encode(text: String): IntArray {
        val out = ArrayList<Int>(text.length)
        var i = 0; var plain = 0
        while (i < text.length) {
            val hit = addedByFirst[text[i]]?.firstOrNull { text.startsWith(it, i) }
            if (hit == null) { i++; continue }
            if (plain < i) encodePlain(text.substring(plain, i), out)
            out += added.getValue(hit)
            i += hit.length; plain = i
        }
        if (plain < text.length) encodePlain(text.substring(plain), out)
        return out.toIntArray()
    }

    private fun encodePlain(s: String, out: MutableList<Int>) {
        val m = PRE.matcher(Normalizer.normalize(s, Normalizer.Form.NFC))
        while (m.find()) {
            val piece = m.group()
            val ids = synchronized(cache) { cache[piece] } ?: bpe(piece).also { synchronized(cache) { cache[piece] = it } }
            ids.forEach { out += it }
        }
    }

    private fun bpe(piece: String): IntArray {
        val bytes = piece.toByteArray(Charsets.UTF_8)
        val word = ArrayList<String>(bytes.size)
        for (b in bytes) word += BYTE2CHAR[b.toInt() and 0xFF].toString()
        while (word.size > 1) {
            var best = Int.MAX_VALUE; var at = -1
            for (k in 0 until word.size - 1) {
                val r = ranks[word[k] + " " + word[k + 1]] ?: continue
                if (r < best) { best = r; at = k }
            }
            if (at < 0) break
            // 同一对在词里可能出现多次：从左到右全部合并（与 tokenizers 按排名逐个合并的结果相同）
            val a = word[at]; val b = word[at + 1]
            var k = 0
            while (k < word.size - 1) {
                if (word[k] == a && word[k + 1] == b) { word[k] = a + b; word.removeAt(k + 1) }
                k++
            }
        }
        return IntArray(word.size) { vocab[word[it]] ?: throw IllegalStateException("词表里没有 \"${word[it]}\"（片段 \"$piece\"）") }
    }
}

/**
 * Ming-3.0-tts 合成提示词（与 tools/ming_bench_prep.py / 上游 prompt_contract.py 的布局一致）。
 * 各段分别编码再拼接（分段边界会影响 BPE，必须与 Python 一样分开编码）。
 * [refText] 为建音色时参考音频的转写；[voiceFrames] 为音色缓存里参考潜变量的帧数（每帧一个 `<audioPatch>`）。
 */
object MingPrompt {
    const val VISION_START = "<|vision_start|>"
    const val SPEAKER_SLOT = 151652        // <|vision_pad|>，说话人嵌入放在它后面一位（与 Python spk_pos 相同算法）
    const val AUDIO_PATCH = 151705

    fun lang(text: String): String = if (text.count { it.code in 0x4E00..0x9FFF } * 2 >= text.count { it.isLetter() }) "Chinese" else "English"

    fun build(tok: QwenTokenizer, refText: String, text: String, voiceFrames: Int, language: String = lang(text)): MingEngine.Prompt {
        val parts = listOf(
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n", "<|im_start|>user\n",
            "Please generate speech based on the following description.\nTarget language: $language.\n",
            "  speaker_1:", VISION_START, "<|vision_pad|>", "<|vision_end|>\n",
            " Text input:\n", refText, text,
            "<|im_end|>\n", "<|im_start|>assistant\n", "<audio>",
        )
        val ids = ArrayList<Int>()
        var textPos = 0
        for ((k, p) in parts.withIndex()) { if (k == 9) textPos = ids.size; tok.encode(p).forEach { ids += it } }
        val spkPos = ids.indexOf(SPEAKER_SLOT) + 1
        check(spkPos > 0) { "提示词里没有说话人占位" }
        val latPos = ids.size
        repeat(voiceFrames) { ids += AUDIO_PATCH }
        return MingEngine.Prompt(ids.toIntArray(), spkPos, latPos, text, textPos)
    }
}
