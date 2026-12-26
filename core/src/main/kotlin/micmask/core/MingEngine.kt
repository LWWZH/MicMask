package micmask.core

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.DataInputStream
import java.io.File
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.LongBuffer
import java.util.Random

/**
 * Ming-3.0-tts-0.5B 端侧推理（ONNX，KuroiSenko/ming-3.0-tts-0.5b-onnx @761bd0dc，MIT；
 * 上游 inclusionAI/Ming-3.0-tts-0.5B，MIT）。路线第 8 步的引擎核心，当前用于真机基准。
 *
 * 流水线（每帧 80 ms，44.1 kHz）：
 * ```
 * token_embedding(ids) → 说话人槽 / 参考 latent 槽（aggregator）拼进去
 * → llm_decode 逐 token 预填
 * → 循环：flow_head(noise, hidden, history, cfg) → latent；stop_logits 判停；aggregator(latent) → llm_decode
 * → vocoder(全部 latent) → 波形
 * ```
 *
 * 只加载 llm_decode、不加载 llm_prefill：两张图共用 llm_weights.bin，但两个会话会各自预打包一份
 * 8-bit 权重（各约 490 MiB）。逐 token 预填多花一两秒，峰值省一半（沙盒 1.6 GiB → 0.84 GiB）。
 * token_embedding（fp16 表，约 260 MiB）只在算嵌入时临时打开，用完就关。
 */
class MingEngine(private val dir: File) {
    companion object {
        const val SAMPLE_RATE = 44100
        const val HIDDEN = 896
        const val LATENT = 64
        const val SAMPLES_PER_FRAME = 3528
        const val MAX_FRAMES = 140
        const val CFG = 2.0f
        val FILES = listOf("llm_decode.onnx", "llm_weights.bin", "flow_head.onnx", "aggregator.onnx", "vocoder.onnx", "token_embedding.onnx")

        /** 进程峰值常驻内存（VmHWM，MiB）；读不到返回 -1 */
        fun peakRssMiB(): Long = runCatching {
            File("/proc/self/status").readLines().first { it.startsWith("VmHWM") }
                .split(Regex("\\s+"))[1].toLong() / 1024
        }.getOrDefault(-1L)
    }

    /** 参考音色：说话人槽向量 [896] + 参考 latent [frames, 64] */
    class Voice(val spk: FloatArray, val lat: FloatArray, val frames: Int)

    /** 一段文本的 token id；[spkPos] 是说话人槽位置，[latPos] 起是 frames 个参考 latent 槽 */
    class Prompt(val ids: IntArray, val spkPos: Int, val latPos: Int, val text: String)

    class Timings {
        var embedMs = 0L; var prefillMs = 0L; var flowMs = 0L; var aggMs = 0L
        var decodeMs = 0L; var vocoderMs = 0L; var frames = 0; var prefillTokens = 0; var totalMs = 0L
        fun arMsPerFrame(): Double = if (frames == 0) 0.0 else (flowMs + aggMs + decodeMs).toDouble() / frames
        override fun toString() = "embed=$embedMs prefill=$prefillMs($prefillTokens tok) flow=$flowMs agg=$aggMs " +
            "decode=$decodeMs vocoder=$vocoderMs frames=$frames ar=${"%.1f".format(arMsPerFrame())}ms/帧 total=$totalMs"
    }

    private var env: OrtEnvironment? = null
    private var opts: OrtSession.SessionOptions? = null
    private var decode: OrtSession? = null
    private var flow: OrtSession? = null
    private var agg: OrtSession? = null
    private var vocoder: OrtSession? = null
    private var kvIn: List<String> = emptyList()

    val loaded get() = decode != null && flow != null && agg != null && vocoder != null

    /** NPU 上的 flow_head（同输入输出，由 App 侧 MingNpu 打开并校验）；为 null 时用 CPU 的 4 位图。调用方负责关闭。 */
    @Volatile var flowNpu: OrtSession? = null
    /** CPU 的 flow_head，供 NPU 校验对比 */
    val flowCpu: OrtSession? get() = flow

    fun missing(): List<String> = FILES.filter { !File(dir, it).isFile }

    fun load(threads: Int = 4): String {
        val e = OrtEnvironment.getEnvironment(); env = e
        val o = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(threads)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
        opts = o
        val t0 = System.currentTimeMillis()
        fun open(n: String) = e.createSession(File(dir, n).absolutePath, o)
        decode = open("llm_decode.onnx")
        flow = open("flow_head.onnx")
        agg = open("aggregator.onnx")
        vocoder = open("vocoder.onnx")
        // decode 的输出 2.. 是 present_key/value_i，下一步对应输入名 past_key/value_i
        kvIn = decode!!.outputNames.drop(2).map { it.replace("present_", "past_") }
        return "ming loaded ${System.currentTimeMillis() - t0} ms kv=${kvIn.size} rss=${peakRssMiB()}MiB"
    }

    fun close() {
        listOf(decode, flow, agg, vocoder).forEach { runCatching { it?.close() } }
        decode = null; flow = null; agg = null; vocoder = null
        runCatching { opts?.close() }; opts = null
    }

    private fun f32(a: FloatArray, vararg shape: Long) = OnnxTensor.createTensor(env, FloatBuffer.wrap(a), shape)
    private fun i64(a: LongArray, vararg shape: Long) = OnnxTensor.createTensor(env, LongBuffer.wrap(a), shape)
    private fun floats(t: OnnxTensor): FloatArray { val b = t.floatBuffer; return FloatArray(b.remaining()).also { b.get(it) } }

    /** 临时打开 token_embedding 算嵌入，用完即关（它不参与之后的循环） */
    private fun embed(ids: IntArray): FloatArray {
        val s = env!!.createSession(File(dir, "token_embedding.onnx").absolutePath, opts)
        try {
            i64(LongArray(ids.size) { ids[it].toLong() }, 1, ids.size.toLong()).use { t ->
                s.run(mapOf("input_ids" to t)).use { r -> return floats(r.get(0) as OnnxTensor) }
            }
        } finally { s.close() }
    }

    private fun aggregate(latent: FloatArray, off: Int): FloatArray =
        f32(latent.copyOfRange(off, off + LATENT), 1, 1, LATENT.toLong()).use { t ->
            agg!!.run(mapOf("latent" to t)).use { r -> floats(r.get(0) as OnnxTensor) }
        }

    /**
     * 合成一段。返回 44.1 kHz 单声道波形。
     * @param seed flow 噪声种子
     */
    fun synthesize(p: Prompt, v: Voice, seed: Long, cfg: Float = CFG, maxFrames: Int = MAX_FRAMES,
                   onFrame: ((Int) -> Unit)? = null): Pair<FloatArray, Timings> {
        check(loaded) { "Ming 未加载" }
        val t = Timings(); val tAll = System.currentTimeMillis()
        val rng = Random(seed)
        val dec = decode!!; val fl = flowNpu ?: flow!!; val ag = agg!!

        // 1. 嵌入：token → 说话人槽 → 参考 latent 槽
        var t0 = System.currentTimeMillis()
        val n = p.ids.size
        val emb = embed(p.ids)
        System.arraycopy(v.spk, 0, emb, p.spkPos * HIDDEN, HIDDEN)
        for (k in 0 until v.frames) System.arraycopy(aggregate(v.lat, k * LATENT), 0, emb, (p.latPos + k) * HIDDEN, HIDDEN)
        t.embedMs = System.currentTimeMillis() - t0

        // 2. 逐 token 预填。kv 持有上一步的 Result，其输出张量直接作为下一步的 past 输入
        t0 = System.currentTimeMillis()
        val empty = ArrayList<OnnxTensor>()
        var kv: OrtSession.Result? = null
        fun step(x: OnnxTensor, pos: Int): OrtSession.Result {
            val feed = HashMap<String, OnnxTensor>(kvIn.size + 3)
            val tPos = i64(longArrayOf(pos.toLong()), 1, 1)
            val tMask = f32(FloatArray(pos + 1), 1, 1, 1, (pos + 1).toLong())
            feed["inputs_embeds"] = x; feed["position_ids"] = tPos; feed["attention_mask"] = tMask
            val prev = kv
            if (prev == null) {
                if (empty.isEmpty()) repeat(kvIn.size) { empty.add(f32(FloatArray(0), 1, 2, 0, LATENT.toLong())) }
                kvIn.forEachIndexed { i, name -> feed[name] = empty[i] }
            } else kvIn.forEachIndexed { i, name -> feed[name] = prev.get(i + 2) as OnnxTensor }
            try { return dec.run(feed) } finally { tPos.close(); tMask.close(); prev?.close() }
        }
        try {
            for (i in 0 until n) {
                f32(emb.copyOfRange(i * HIDDEN, (i + 1) * HIDDEN), 1, 1, HIDDEN.toLong()).use { x -> kv = step(x, i) }
            }
            empty.forEach { it.close() }; empty.clear()
            t.prefillMs = System.currentTimeMillis() - t0; t.prefillTokens = n

            // 3. 逐帧：flow → 判停 → aggregator → decode
            val lats = ArrayList<FloatArray>()
            var hist: OnnxTensor = f32(v.lat.copyOfRange((v.frames - 1) * LATENT, v.frames * LATENT), 1, 1, LATENT.toLong())
            var histRes: OrtSession.Result? = null
            val cfgT = f32(floatArrayOf(cfg))
            var cur = n
            try {
                for (f in 0 until maxFrames) {
                    val r = kv!!
                    t0 = System.currentTimeMillis()
                    val noise = f32(FloatArray(LATENT) { rng.nextGaussian().toFloat() }, 1, 1, LATENT.toLong())
                    val fr = noise.use {
                        fl.run(mapOf("noise" to noise, "cond" to (r.get(0) as OnnxTensor), "latent_history" to hist, "cfg_scale" to cfgT))
                    }
                    t.flowMs += System.currentTimeMillis() - t0
                    val sampled = fr.get(0) as OnnxTensor
                    lats.add(floats(sampled))
                    histRes?.close() ?: hist.close()
                    hist = sampled; histRes = fr
                    t.frames = f + 1
                    onFrame?.invoke(f + 1)

                    val stop = floats(r.get(1) as OnnxTensor)
                    val pStop = 1.0 / (1.0 + Math.exp((stop[0] - stop[1]).toDouble()))
                    if (pStop > 0.5 && f > 3) break

                    t0 = System.currentTimeMillis()
                    val ar = ag.run(mapOf("latent" to sampled))
                    t.aggMs += System.currentTimeMillis() - t0
                    t0 = System.currentTimeMillis()
                    ar.use { kv = step(it.get(0) as OnnxTensor, cur) }
                    t.decodeMs += System.currentTimeMillis() - t0
                    cur++
                }
            } finally {
                cfgT.close(); histRes?.close() ?: hist.close()
            }

            // 4. 声码器
            t0 = System.currentTimeMillis()
            val all = FloatArray(lats.size * LATENT).also { a -> lats.forEachIndexed { i, l -> System.arraycopy(l, 0, a, i * LATENT, LATENT) } }
            val wav = f32(all, 1, lats.size.toLong(), LATENT.toLong()).use { x ->
                vocoder!!.run(mapOf("latents" to x)).use { r -> floats(r.get(0) as OnnxTensor) }
            }
            t.vocoderMs = System.currentTimeMillis() - t0
            t.totalMs = System.currentTimeMillis() - tAll
            return wav to t
        } finally {
            kv?.close(); empty.forEach { it.close() }
        }
    }
}

/** tools/ming_bench_prep.py 产出的音色与 token id 文件 */
object MingBenchFiles {
    private fun le(ins: InputStream, n: Int): ByteBuffer =
        ByteBuffer.wrap(ByteArray(n).also { DataInputStream(ins).readFully(it) }).order(ByteOrder.LITTLE_ENDIAN)

    private fun magic(ins: InputStream, m: String) {
        val b = ByteArray(8); DataInputStream(ins).readFully(b)
        require(String(b, Charsets.US_ASCII) == m) { "不是 $m 文件" }
    }

    fun readVoice(ins: InputStream): MingEngine.Voice {
        magic(ins, "MINGV001")
        val nf = le(ins, 4).int
        require(nf in 1..2000) { "参考帧数异常：$nf" }
        val spk = FloatArray(MingEngine.HIDDEN).also { le(ins, it.size * 4).asFloatBuffer().get(it) }
        val lat = FloatArray(nf * MingEngine.LATENT).also { le(ins, it.size * 4).asFloatBuffer().get(it) }
        return MingEngine.Voice(spk, lat, nf)
    }

    fun readPrompt(ins: InputStream): MingEngine.Prompt {
        magic(ins, "MINGI001")
        val h = le(ins, 12); val n = h.int; val spk = h.int; val lat = h.int
        require(n in 1..8192 && spk in 0 until n && lat in 0..n) { "token 文件头异常" }
        val ids = IntArray(n).also { le(ins, n * 4).asIntBuffer().get(it) }
        val tl = le(ins, 4).int
        val text = String(le(ins, tl).array(), Charsets.UTF_8)
        return MingEngine.Prompt(ids, spk, lat, text)
    }
}
