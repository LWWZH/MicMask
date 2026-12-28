package com.taocrypt.micmask

import ai.onnxruntime.OrtEnvironment
import android.content.Context
import micmask.core.FlowRunner
import micmask.core.MingEngine
import micmask.core.MingBenchFiles
import micmask.core.MingPrompt
import micmask.core.QwenTokenizer
import micmask.core.Resampler
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.io.File
import java.net.HttpURLConnection
import java.net.URL
import java.net.URLEncoder
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Ming-3.0-tts-0.5B 端侧后端（实验）。模型来自 [MingAssetStore]，文字端上分词（[QwenTokenizer]）。
 * 音色：内置一个（上游参考音频 lingguang.wav 算出的 voice_lingguang.bin，MIT），建音色（路线第 7 步）以后加。
 * 每段 ≤140 帧（约 11 s），中文按约 4 字/秒留余量取 40 字一段。
 */
class MingBackend(private val ctx: Context, private val npu: Boolean = false) : TtsBackend {
    companion object {
        const val VOICE_DEFAULT = "lingguang"
        const val REF_TEXT_DEFAULT = "诶，你今天有空吗？我们能不能聊聊这件事啊？"
    }
    override val id = "ming"
    override val sampleRate = MingEngine.SAMPLE_RATE
    override val maxSegmentUnits = 40
    override val latinOk = true

    private var engine: MingEngine? = null
    private var tok: QwenTokenizer? = null
    /** 当前音色（按名字缓存一个） */
    private var voiceName = ""
    private var voice: MingEngine.Voice? = null
    private var refText = REF_TEXT_DEFAULT
    override val loaded: Boolean get() = engine?.loaded == true && tok != null

    override fun load(threads: Int): String {
        close()
        val dir = MingAssetStore.dir(ctx)
        val miss = MingAssetStore.missing(ctx)
        if (miss.isNotEmpty()) return tr("Ming 模型缺 {0} 个文件，请先在 TTS 页下载", miss.size)
        val t0 = System.currentTimeMillis()
        tok = QwenTokenizer.load(dir)
        val tTok = System.currentTimeMillis() - t0
        val e = MingEngine(dir)
        val info = runCatching { e.load(threads) }.getOrElse { e.close(); return "Ming 加载失败：${it.message}" }
        engine = e
        var npuInfo = ""
        if (npu) {
            // 按芯片分发：骁龙走 QNN（MingNpu），天玑走 LiteRT（MingMtkNpu）；都包成 FlowRunner 注入引擎
            val onNpuErr: (Throwable) -> Unit = { L.e("Ming NPU 打开失败", it) }
            if (QnnPack.deviceArch() != null) {
                val o = runCatching { MingNpu.open(ctx, e.flowCpu!!) }.onFailure(onNpuErr).getOrNull()
                if (o != null) {
                    val w = withCpuFallback(o.runner, e.flowCpu!!, "骁龙 NPU")
                    e.flowRunner = w; npuSession = o.session; flowRunner = w; npuInfo = "; " + o.desc
                } else npuInfo = "; NPU 不可用，flow 用 CPU"
            } else if (MingMtkNpu.supported()) {
                val o = runCatching { MingMtkNpu.open(ctx, e.flowCpu!!) }.onFailure(onNpuErr).getOrNull()
                if (o != null) {
                    val w = withCpuFallback(o, e.flowCpu!!, "天玑 NPU")
                    e.flowRunner = w; flowRunner = w; npuCloser = o; npuInfo = "; " + o.desc
                } else npuInfo = "; NPU 不可用，flow 用 CPU"
            } else npuInfo = "; NPU 不可用，flow 用 CPU"
        }
        return "tokenizer ${tTok}ms; $info$npuInfo"
    }

    override fun synthesize(req: TtsRequest, onStep: ((Int) -> Unit)?): TtsSegmentResult = run(req, onStep, null)

    /** 流式：首块 6 帧（0.48 s），之后每块翻倍，vocoder 因果所以拼接与整段一致（见 [MingEngine]） */
    override fun synthesizeStream(req: TtsRequest, onStep: ((Int) -> Unit)?, onAudio: (FloatArray) -> Unit): TtsSegmentResult =
        run(req, onStep, onAudio)

    private fun run(req: TtsRequest, onStep: ((Int) -> Unit)?, onAudio: ((FloatArray) -> Unit)?): TtsSegmentResult {
        val e = engine ?: error(tr("未加载")); val t = tok!!
        val want = req.voice.ifBlank { VOICE_DEFAULT }
        if (voice == null || voiceName != want) {
            val (v, rt) = MingVoices.load(ctx, want); voice = v; refText = rt; voiceName = want
        }
        val v = voice!!
        val t0 = System.currentTimeMillis()
        val p = MingPrompt.build(t, refText, req.text, v.frames)
        val tokMs = System.currentTimeMillis() - t0
        val fbBefore = npuFallbackCount.get()
        val (wav, tm) = e.synthesize(p, v, req.seed, onFrame = onStep, onAudio = onAudio)
        val st = linkedMapOf("tokenize" to tokMs, "embed" to tm.embedMs, "prefill" to tm.prefillMs,
            "AR" to (tm.flowMs + tm.aggMs + tm.decodeMs), "flow" to tm.flowMs, "aggregator" to tm.aggMs, "decode" to tm.decodeMs,
            "vocoder" to tm.vocoderMs)
        // 单帧回退 CPU 的次数（借 stageMs 通道记数，不是毫秒）：基准据此判断这段是不是纯 NPU 口径
        val fbDelta = npuFallbackCount.get() - fbBefore
        if (fbDelta > 0) st["npu_fallback_frames"] = fbDelta.toLong()
        return TtsSegmentResult(wav, tm.frames, st, System.currentTimeMillis() - t0)
    }

    /** 本次 load 后 NPU 单帧失败、改用 CPU 的帧数（见 [withCpuFallback]） */
    private val npuFallbackCount = java.util.concurrent.atomic.AtomicInteger(0)

    /**
     * 给 NPU runner 包一层单帧兜底：这一帧 NPU 调用抛异常（LiteRT invoke 失败、输出非有限值等）就用
     * CPU 的同一张 flow 图算这一帧，不整段失败。回退计数进 [npuFallbackCount]，首帧和每 20 帧写一条日志；
     * CPU 那帧再失败就照常抛出。基准的纯 NPU 口径由 TtsBench 按 npu_fallback_frames 判断，不认这种混合数据。
     */
    private fun withCpuFallback(primary: FlowRunner, cpu: ai.onnxruntime.OrtSession, label: String): FlowRunner {
        val cpuRunner = MingNpu.OrtRunner(OrtEnvironment.getEnvironment(), cpu)
        return FlowRunner { noise, cond, hist, cfg ->
            try { primary.run(noise, cond, hist, cfg) }
            catch (t: Exception) {
                val n = npuFallbackCount.incrementAndGet()
                if (n == 1 || n % 20 == 0) L.w("Ming flow（$label）单帧失败，第 $n 帧回退 CPU，本帧改用 CPU：${t.message}")
                cpuRunner.run(noise, cond, hist, cfg)
            }
        }
    }

    private var npuSession: ai.onnxruntime.OrtSession? = null
    private var flowRunner: FlowRunner? = null
    /** 天玑路径的会话自带环境/模型（LiteRT），关它；骁龙路径的会话由 npuSession 关 */
    private var npuCloser: java.io.Closeable? = null
    /** flow 实际在 NPU 上 */
    val onNpu get() = flowRunner != null

    override fun close() {
        engine?.flowRunner = null
        runCatching { npuCloser?.close() }; npuCloser = null
        runCatching { npuSession?.close() }; npuSession = null
        flowRunner = null
        npuFallbackCount.set(0)
        engine?.close(); engine = null; tok = null; voice = null
    }
}

/** 远程合成服务的配置（存主配置，App 私有）。 */
data class TtsRemoteConfig(
    /** "gsv"：GPT-SoVITS api_v2（GET /tts）；"openai"：OpenAI 兼容 POST /v1/audio/speech */
    val kind: String = "gsv",
    val baseUrl: String = "",
    val apiKey: String = "",
    /** gsv：服务端上的参考音频路径与其文本、语言 */
    val refAudioPath: String = "",
    val promptText: String = "",
    val promptLang: String = "zh",
    val textLang: String = "zh",
    /** openai：模型与音色 */
    val model: String = "tts-1",
    val voice: String = "alloy",
) {
    val usable get() = baseUrl.startsWith("http://") || baseUrl.startsWith("https://")

    fun toJson(): String = JSONObject().apply {
        put("kind", kind); put("baseUrl", baseUrl); put("apiKey", apiKey); put("refAudioPath", refAudioPath)
        put("promptText", promptText); put("promptLang", promptLang); put("textLang", textLang); put("model", model); put("voice", voice)
    }.toString()

    companion object {
        fun fromJson(s: String?): TtsRemoteConfig = runCatching {
            val o = JSONObject(s ?: return TtsRemoteConfig())
            TtsRemoteConfig(o.optString("kind", "gsv"), o.optString("baseUrl"), o.optString("apiKey"), o.optString("refAudioPath"),
                o.optString("promptText"), o.optString("promptLang", "zh"), o.optString("textLang", "zh"),
                o.optString("model", "tts-1"), o.optString("voice", "alloy"))
        }.getOrDefault(TtsRemoteConfig())
    }
}

/**
 * 远程后端：调用户自己的合成服务，返回的 WAV 统一重采样到 [sampleRate]（32 kHz，与 GSV 端侧一致）。
 * 种子：gsv 传 seed（api_v2 支持），openai 无此参数。
 */
class RemoteBackend(private val cfg: TtsRemoteConfig) : TtsBackend {
    /** 配置变了缓存 key 就变 */
    override val id = "remote:" + cfg.kind + ":" + Integer.toHexString(cfg.toJson().hashCode())
    override val sampleRate = 32000
    override val maxSegmentUnits = 120
    override val latinOk = true
    private var ok = false
    override val loaded get() = ok

    override fun load(threads: Int): String {
        ok = cfg.usable
        return if (ok) "remote ${cfg.kind} ${cfg.baseUrl.trimEnd('/')}" else tr("远程合成地址无效：{0}", cfg.baseUrl)
    }

    override fun synthesize(req: TtsRequest, onStep: ((Int) -> Unit)?): TtsSegmentResult {
        val t0 = System.currentTimeMillis()
        val base = cfg.baseUrl.trimEnd('/')
        val bytes = when (cfg.kind) {
            "openai" -> http("$base/v1/audio/speech", JSONObject().apply {
                put("model", cfg.model); put("input", req.text); put("voice", cfg.voice); put("response_format", "wav")
            }.toString())
            else -> {
                fun q(s: String) = URLEncoder.encode(s, "UTF-8")
                http("$base/tts?text=${q(req.text)}&text_lang=${q(cfg.textLang)}&ref_audio_path=${q(cfg.refAudioPath)}" +
                    "&prompt_lang=${q(cfg.promptLang)}&prompt_text=${q(cfg.promptText)}&media_type=wav&streaming_mode=false" +
                    "&seed=${req.seed}&top_k=${req.topK}&top_p=${req.topP}&temperature=${req.temperature}&repetition_penalty=${req.repetition}", null)
            }
        }
        val netMs = System.currentTimeMillis() - t0
        val (pcm, sr) = WavBytes.decode(bytes)
        val out = if (sr == sampleRate) pcm else Resampler(sr, sampleRate).resample(pcm)
        return TtsSegmentResult(out, 0, linkedMapOf("network" to netMs, "decode" to System.currentTimeMillis() - t0 - netMs),
            System.currentTimeMillis() - t0)
    }

    private fun http(url: String, jsonBody: String?): ByteArray {
        val c = (URL(url).openConnection() as HttpURLConnection).apply {
            connectTimeout = 10_000; readTimeout = 180_000
            setRequestProperty("User-Agent", "MicMask")
            if (cfg.apiKey.isNotBlank()) setRequestProperty("Authorization", "Bearer " + cfg.apiKey)
            if (jsonBody != null) {
                requestMethod = "POST"; doOutput = true
                setRequestProperty("Content-Type", "application/json")
                outputStream.use { it.write(jsonBody.toByteArray()) }
            }
        }
        try {
            val code = c.responseCode
            if (code != 200) {
                val msg = runCatching { c.errorStream?.use { it.readBytes().decodeToString().take(300) } }.getOrNull()
                throw java.io.IOException("HTTP $code ${msg ?: ""}".trim())
            }
            return c.inputStream.use { it.readBytes() }
        } finally { c.disconnect() }
    }

    override fun close() { ok = false }
}

/** 最小 WAV 解析：PCM 16/24/32 位或 32 位浮点，多声道取均值。 */
object WavBytes {
    fun decode(b: ByteArray): Pair<FloatArray, Int> {
        val bb = ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN)
        require(b.size >= 12 && String(b, 0, 4) == "RIFF" && String(b, 8, 4) == "WAVE") { tr("返回的不是 WAV（{0} 字节）", b.size) }
        var pos = 12; var fmt = 0; var ch = 1; var sr = 0; var bits = 16; var dataOff = -1; var dataLen = 0
        while (pos + 8 <= b.size) {
            val id = String(b, pos, 4); val len = bb.getInt(pos + 4)
            if (id == "fmt ") { fmt = bb.getShort(pos + 8).toInt() and 0xFFFF; ch = bb.getShort(pos + 10).toInt(); sr = bb.getInt(pos + 12); bits = bb.getShort(pos + 22).toInt() }
            if (id == "data") { dataOff = pos + 8; dataLen = if (len <= 0 || dataOff + len > b.size) b.size - dataOff else len; break }
            pos += 8 + len + (len and 1)
        }
        require(dataOff > 0 && sr > 0 && ch > 0) { tr("WAV 头不完整") }
        val isFloat = fmt == 3
        val bps = bits / 8; val frames = dataLen / (bps * ch)
        val out = FloatArray(frames)
        for (i in 0 until frames) {
            var acc = 0f
            for (c in 0 until ch) {
                val o = dataOff + (i * ch + c) * bps
                acc += when {
                    isFloat && bits == 32 -> bb.getFloat(o)
                    bits == 16 -> bb.getShort(o) / 32768f
                    bits == 24 -> (((b[o].toInt() and 0xFF) or ((b[o + 1].toInt() and 0xFF) shl 8) or (b[o + 2].toInt() shl 16)) / 8388608f)
                    bits == 32 -> bb.getInt(o) / 2147483648f
                    else -> error(tr("不支持 {0} 位 WAV", bits))
                }
            }
            out[i] = acc / ch
        }
        return out to sr
    }

    /** 16 位 PCM 单声道 WAV（本机接口与系统 TTS 用） */
    fun encode16(pcm: FloatArray, sr: Int): ByteArray {
        val o = ByteArrayOutputStream(44 + pcm.size * 2)
        val h = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
        h.put("RIFF".toByteArray()).putInt(36 + pcm.size * 2).put("WAVE".toByteArray()).put("fmt ".toByteArray())
            .putInt(16).putShort(1).putShort(1).putInt(sr).putInt(sr * 2).putShort(2).putShort(16)
            .put("data".toByteArray()).putInt(pcm.size * 2)
        o.write(h.array())
        val d = ByteBuffer.allocate(pcm.size * 2).order(ByteOrder.LITTLE_ENDIAN)
        for (v in pcm) d.putShort((v.coerceIn(-1f, 1f) * 32767f).toInt().toShort())
        o.write(d.array())
        return o.toByteArray()
    }
}
