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
 * flow_head 的可替换实现（CPU ORT 之外的同输入输出后端，如骁龙 QNN / 天玑 LiteRT）。
 * 纯 FloatArray 接口：core 不依赖 LiteRT，App 侧把 CompiledModel 包成这个接口注入。
 * [run]：noise[64]、cond[896]、hist[64]、cfg → latent[64]。
 */
fun interface FlowRunner {
    fun run(noise: FloatArray, cond: FloatArray, hist: FloatArray, cfg: Float): FloatArray
}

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
 * 流式（传 onAudio 时）：vocoder 是因果的（滑窗因果注意力 + 末尾 iSTFT 重叠相加），喂前 n 帧时前 n-1 帧的输出
 * 与整句一次跑逐样本一致（沙盒实测 SNR >200 dB），只有最后一帧要等下一帧。于是每到第 6、12、24、48、96… 帧，
 * 用「已生成的全部帧」跑一次 vocoder，送出新定稿的那几帧；判停后再跑一次送出剩余部分。不需要交叉淡化，拼接处无跳变。
 * 代价：vocoder 总计算约为整句一次的 2–2.5 倍（真机整句 vocoder 约 9 ms/帧，AR 约 98 ms/帧，总耗时约 +8–10%）。
 *
 * 只加载 llm_decode、不加载 llm_prefill：两张图共用 llm_weights.bin，但两个会话会各自预打包一份
 * 8-bit 权重（各约 490 MiB）。逐 token 预填多花一两秒，峰值省一半（沙盒 1.6 GiB → 0.84 GiB）。
 * token_embedding（fp16 表，约 260 MiB）不开 ORT 会话：直接 mmap 模型文件里的 raw_data，按 id 取行（[MmapEmbedding]）。
 * 以前每段临时开一次会话，每段约 0.9 s（真机），且瞬时多占约 520 MiB（模型字节 + 张量副本），是真机峰值 2119 MiB 的主因。
 */
class MingEngine(private val dir: File, private val wantBatch: Boolean = System.getProperty("micmask.ming.batch") == "1") {
    companion object {
        const val SAMPLE_RATE = 44100
        const val HIDDEN = 896
        const val LATENT = 64
        const val SAMPLES_PER_FRAME = 3528
        const val MAX_FRAMES = 140
        const val CFG = 2.0f
        /** 流式时第一块的帧数（6 帧 = 0.48 s），之后每块翻倍 */
        const val STREAM_FIRST = 6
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
    /** [textPos]：目标文本从第几个 token 开始（之前是同一音色各段共用的前缀）；未知时不限 */
    class Prompt(val ids: IntArray, val spkPos: Int, val latPos: Int, val text: String, val textPos: Int = Int.MAX_VALUE)

    class Timings {
        var embedMs = 0L; var prefillMs = 0L; var flowMs = 0L; var aggMs = 0L
        var decodeMs = 0L; var vocoderMs = 0L; var frames = 0; var prefillTokens = 0; var totalMs = 0L
        /** 从调用开始到第一次 onAudio 的时间（不流式时为整段完成时间）；vocoder 跑了几次 */
        var firstAudioMs = 0L; var vocoderRuns = 0
        /** 预填时直接复用的前缀 token 数 */
        var prefixReused = 0
        fun arMsPerFrame(): Double = if (frames == 0) 0.0 else (flowMs + aggMs + decodeMs).toDouble() / frames
        override fun toString() = "embed=$embedMs prefill=$prefillMs($prefillTokens tok+$prefixReused reused) flow=$flowMs agg=$aggMs " +
            "decode=$decodeMs vocoder=$vocoderMs($vocoderRuns×) first=$firstAudioMs frames=$frames ar=${"%.1f".format(arMsPerFrame())}ms/帧 total=$totalMs"
    }

    private var env: OrtEnvironment? = null
    private var opts: OrtSession.SessionOptions? = null
    private var decode: OrtSession? = null
    private var flow: OrtSession? = null
    private var agg: OrtSession? = null
    private var vocoder: OrtSession? = null
    private var kvIn: List<String> = emptyList()
    private var table: MmapEmbedding? = null
    /** 参考 latent 槽经 aggregator 后的嵌入，按音色对象缓存（同一音色每段都一样，真机约 5 ms × 帧数/段） */
    private var slotVoice: Voice? = null
    private var slotEmb: FloatArray? = null
    /**
     * decode 会话用的是批量图（[MingBatchGraph]）：预填一次喂整段。默认关（[wantBatch]）：
     * 数值等同官方 llm_prefill，比逐 token 快约 4 倍，但沙盒 ASR A/B（10 个种子）在「笔尖在纸上沙沙作响」一句上明显变差
     * （CER 3.8% → 9.2%，「笔尖」常被读成「已经」），短句则持平或略好。留作开关，等真机听感再定。
     */
    var batchPrefill = false; private set
    /** 上一次预填的 token 与各层 KV（[1,2,len,64]），按音色对象；新提示词与它的公共前缀（系统提示、说话人槽、参考文本）直接复用 */
    private var pfxVoice: Voice? = null
    private var pfxIds: IntArray? = null
    private var pfxKv: Array<FloatArray>? = null

    val loaded get() = decode != null && flow != null && agg != null && vocoder != null

    /**
     * NPU 上的 flow_head（同输入输出，由 App 侧打开并校验：骁龙 MingNpu 的 ORT 会话包装、
     * 或天玑 MingMtkNpu 的 LiteRT 包装）；为 null 时用 CPU 的 4 位图。调用方负责关闭。
     */
    @Volatile var flowRunner: FlowRunner? = null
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
        table = MmapEmbedding(File(dir, "token_embedding.onnx"))
        // 优先用改成可批量的 decode 图（同一份权重、同一个会话）；改不了或打不开就退回原图逐 token 预填
        val bf = if (wantBatch) MingBatchGraph.ensure(dir) else null
        decode = bf?.let { f -> runCatching { e.createSession(f.absolutePath, o) }.getOrNull() }
        batchPrefill = decode != null
        if (decode == null) decode = open("llm_decode.onnx")
        flow = open("flow_head.onnx")
        agg = open("aggregator.onnx")
        vocoder = open("vocoder.onnx")
        // decode 的输出 2.. 是 present_key/value_i，下一步对应输入名 past_key/value_i
        kvIn = decode!!.outputNames.drop(2).map { it.replace("present_", "past_") }
        return "ming loaded ${System.currentTimeMillis() - t0} ms kv=${kvIn.size} prefill=${if (batchPrefill) "batch" else "step"} rss=${peakRssMiB()}MiB"
    }

    fun close() {
        listOf(decode, flow, agg, vocoder).forEach { runCatching { it?.close() } }
        decode = null; flow = null; agg = null; vocoder = null; table = null; slotVoice = null; slotEmb = null
        pfxVoice = null; pfxIds = null; pfxKv = null
        runCatching { opts?.close() }; opts = null
    }

    private fun f32(a: FloatArray, vararg shape: Long) = OnnxTensor.createTensor(env, FloatBuffer.wrap(a), shape)
    private fun i64(a: LongArray, vararg shape: Long) = OnnxTensor.createTensor(env, LongBuffer.wrap(a), shape)
    private fun floats(t: OnnxTensor): FloatArray { val b = t.floatBuffer; return FloatArray(b.remaining()).also { b.get(it) } }

    /** token id → 嵌入（mmap 表，不开会话） */
    internal fun embed(ids: IntArray): FloatArray = table!!.lookup(ids)

    private fun aggregate(latent: FloatArray, off: Int): FloatArray =
        f32(latent.copyOfRange(off, off + LATENT), 1, 1, LATENT.toLong()).use { t ->
            agg!!.run(mapOf("latent" to t)).use { r -> floats(r.get(0) as OnnxTensor) }
        }

    /**
     * 合成一段。返回 44.1 kHz 单声道波形。
     * @param seed flow 噪声种子
     * @param onAudio 不为 null 时流式送出波形块（见类注释）；返回的波形就是这些块按顺序的拼接
     */
    fun synthesize(p: Prompt, v: Voice, seed: Long, cfg: Float = CFG, maxFrames: Int = MAX_FRAMES,
                   onFrame: ((Int) -> Unit)? = null, onAudio: ((FloatArray) -> Unit)? = null,
                   streamFirst: Int = STREAM_FIRST): Pair<FloatArray, Timings> {
        check(loaded) { "Ming 未加载" }
        val t = Timings(); val tAll = System.currentTimeMillis()
        val rng = Random(seed)
        val dec = decode!!; val fl = flow!!; val ag = agg!!
        val runner = flowRunner

        // 1. 嵌入：token → 说话人槽 → 参考 latent 槽
        var t0 = System.currentTimeMillis()
        val n = p.ids.size
        val emb = embed(p.ids)
        System.arraycopy(v.spk, 0, emb, p.spkPos * HIDDEN, HIDDEN)
        val slots = slotEmb.takeIf { slotVoice === v } ?: FloatArray(v.frames * HIDDEN).also { a ->
            for (k in 0 until v.frames) System.arraycopy(aggregate(v.lat, k * LATENT), 0, a, k * HIDDEN, HIDDEN)
            slotVoice = v; slotEmb = a
        }
        System.arraycopy(slots, 0, emb, p.latPos * HIDDEN, v.frames * HIDDEN)
        t.embedMs = System.currentTimeMillis() - t0

        // 2. 预填：批量图一次喂整段（因果掩码），否则逐 token。kv 持有上一步的 Result，其输出张量直接作为下一步的 past 输入
        t0 = System.currentTimeMillis()
        val empty = ArrayList<OnnxTensor>()
        var kv: OrtSession.Result? = null
        fun step(x: OnnxTensor, pos: Int, q: Int = 1): OrtSession.Result {
            val feed = HashMap<String, OnnxTensor>(kvIn.size + 3)
            val tot = pos + q
            val tPos = i64(LongArray(q) { (pos + it).toLong() }, 1, q.toLong())
            // 第 i 个新 token 只看位置 ≤ pos+i；q=1 时全 0（与原来一致）
            val tMask = f32(FloatArray(q * tot) { k -> if (k % tot > pos + k / tot) -1e9f else 0f }, 1, 1, q.toLong(), tot.toLong())
            feed["inputs_embeds"] = x; feed["position_ids"] = tPos; feed["attention_mask"] = tMask
            val prev = kv
            if (prev == null) {
                if (empty.isEmpty()) repeat(kvIn.size) { empty.add(f32(FloatArray(0), 1, 2, 0, LATENT.toLong())) }
                kvIn.forEachIndexed { i, name -> feed[name] = empty[i] }
            } else kvIn.forEachIndexed { i, name -> feed[name] = prev.get(i + 2) as OnnxTensor }
            try { return dec.run(feed) } finally { tPos.close(); tMask.close(); prev?.close() }
        }
        try {
            // 公共前缀：同一音色下各段只在目标文本处开始不同，前面那段 KV 逐位相同（因果），直接从缓存切出来当 past
            var start = 0
            val cIds = pfxIds; val cKv = pfxKv
            if (cIds != null && cKv != null && pfxVoice === v) {
                // 只复用到目标文本之前：同一段文本重合成也按「新文本」算，基准数字不被重复语料夸大
                while (start < minOf(n - 1, cIds.size, p.textPos) && cIds[start] == p.ids[start]) start++
                if (start > 0) {
                    val lc = cIds.size
                    val past = Array(kvIn.size) { i ->
                        val src = cKv[i]; val a = FloatArray(2 * start * LATENT)
                        for (h in 0 until 2) System.arraycopy(src, h * lc * LATENT, a, h * start * LATENT, start * LATENT)
                        f32(a, 1, 2, start.toLong(), LATENT.toLong())
                    }
                    empty.addAll(past)   // 第一步用它们当 past（step 里 prev==null 时取 empty），预填完统一关
                }
            }
            t.prefixReused = start
            if (batchPrefill) f32(emb.copyOfRange(start * HIDDEN, n * HIDDEN), 1, (n - start).toLong(), HIDDEN.toLong()).use { x -> kv = step(x, start, n - start) }
            else for (i in start until n) {
                f32(emb.copyOfRange(i * HIDDEN, (i + 1) * HIDDEN), 1, 1, HIDDEN.toLong()).use { x -> kv = step(x, i) }
            }
            empty.forEach { it.close() }; empty.clear()
            run {   // 存这次预填的 KV 供下一段复用（约 n×48×2×64×4 字节，120 token ≈ 2.9 MB）
                val r0 = kv!!
                pfxKv = Array(kvIn.size) { i -> val b = (r0.get(i + 2) as OnnxTensor).floatBuffer; FloatArray(b.remaining()).also { b.get(it) } }
                pfxIds = p.ids.copyOf(); pfxVoice = v
            }
            t.prefillMs = System.currentTimeMillis() - t0; t.prefillTokens = n - start

            // 3. 逐帧：flow → 判停 →（流式送块）→ aggregator → decode
            val lats = ArrayList<FloatArray>()
            val pieces = ArrayList<FloatArray>()
            var done = 0; var target = streamFirst.coerceAtLeast(1)
            fun vocode(): FloatArray {
                val t1 = System.currentTimeMillis()
                val all = FloatArray(lats.size * LATENT).also { a -> lats.forEachIndexed { i, l -> System.arraycopy(l, 0, a, i * LATENT, LATENT) } }
                val w = f32(all, 1, lats.size.toLong(), LATENT.toLong()).use { x ->
                    vocoder!!.run(mapOf("latents" to x)).use { r -> floats(r.get(0) as OnnxTensor) }
                }
                t.vocoderMs += System.currentTimeMillis() - t1; t.vocoderRuns++
                return w
            }
            fun emit(w: FloatArray, upTo: Int) {
                if (upTo <= done) return
                val piece = w.copyOfRange(done * SAMPLES_PER_FRAME, minOf(w.size, upTo * SAMPLES_PER_FRAME))
                done = upTo; pieces.add(piece)
                if (t.firstAudioMs == 0L) t.firstAudioMs = System.currentTimeMillis() - tAll
                onAudio?.invoke(piece)
            }
            // latent_history：一开始是参考 latent 的最后一帧，之后是上一帧 flow 输出。
            // CPU 路径全程用张量（hist / histRes 持有）；runner 路径用 FloatArray（histArr），
            // 喂 aggregator 时临时包成张量（sampledOut），aggregator 跑完即关。
            var histArr = v.lat.copyOfRange((v.frames - 1) * LATENT, v.frames * LATENT)
            var hist: OnnxTensor? = if (runner == null) f32(histArr, 1, 1, LATENT.toLong()) else null
            var histRes: OrtSession.Result? = null
            val cfgT = if (runner == null) f32(floatArrayOf(cfg)) else null
            // runner 路径下本帧喂 aggregator 的临时张量：aggregator 跑完（或判停）就关并清掉；
            // onFrame / vocode / aggregator 中途抛异常时由下面 finally 关（CPU 路径由 histRes 持有，不走这条）
            var pendingOut: OnnxTensor? = null
            var cur = n
            try {
                for (f in 0 until maxFrames) {
                    val r = kv!!
                    t0 = System.currentTimeMillis()
                    val sampledArr: FloatArray
                    val sampledOut: OnnxTensor
                    var fr: OrtSession.Result? = null
                    if (runner != null) {
                        val noiseArr = FloatArray(LATENT) { rng.nextGaussian().toFloat() }
                        sampledArr = runner.run(noiseArr, floats(r.get(0) as OnnxTensor), histArr, cfg)
                        require(sampledArr.size == LATENT) { "FlowRunner 输出 ${sampledArr.size} ≠ $LATENT" }
                        sampledOut = f32(sampledArr.copyOf(), 1, 1, LATENT.toLong())
                        pendingOut = sampledOut
                    } else {
                        val noise = f32(FloatArray(LATENT) { rng.nextGaussian().toFloat() }, 1, 1, LATENT.toLong())
                        fr = noise.use {
                            fl.run(mapOf("noise" to noise, "cond" to (r.get(0) as OnnxTensor), "latent_history" to hist!!, "cfg_scale" to cfgT!!))
                        }
                        sampledOut = fr.get(0) as OnnxTensor
                        sampledArr = floats(sampledOut)
                    }
                    t.flowMs += System.currentTimeMillis() - t0
                    lats.add(sampledArr)
                    if (runner != null) {
                        histArr = sampledArr
                    } else {
                        histRes?.close() ?: hist?.close()
                        hist = sampledOut; histRes = fr
                    }
                    t.frames = f + 1
                    onFrame?.invoke(f + 1)

                    val stop = floats(r.get(1) as OnnxTensor)
                    val pStop = 1.0 / (1.0 + Math.exp((stop[0] - stop[1]).toDouble()))
                    if (pStop > 0.5 && f > 3) {
                        pendingOut?.close(); pendingOut = null
                        break
                    }
                    // 流式：喂入 n 帧时前 n-1 帧已定稿
                    if (onAudio != null && lats.size - 1 >= target) { emit(vocode(), lats.size - 1); target *= 2 }

                    t0 = System.currentTimeMillis()
                    val ar = ag.run(mapOf("latent" to sampledOut))
                    t.aggMs += System.currentTimeMillis() - t0
                    pendingOut?.close(); pendingOut = null
                    t0 = System.currentTimeMillis()
                    ar.use { kv = step(it.get(0) as OnnxTensor, cur) }
                    t.decodeMs += System.currentTimeMillis() - t0
                    cur++
                }
            } finally {
                pendingOut?.close()
                cfgT?.close(); histRes?.close() ?: hist?.close()
            }

            // 4. 声码器（流式时送出剩余部分）
            emit(vocode(), lats.size)
            val wav = if (pieces.size == 1) pieces[0] else FloatArray(pieces.sumOf { it.size }).also { a ->
                var o = 0; for (x in pieces) { System.arraycopy(x, 0, a, o, x.size); o += x.size } }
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
