package com.taocrypt.micmask

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.net.Uri
import micmask.core.MingBenchFiles
import micmask.core.MingEngine
import micmask.core.Resampler
import java.io.DataOutputStream
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer

/**
 * Ming 音色（路线第 7 步）：参考音频 + 它的文字 → 音色文件（MINGV001：说话人槽向量 896 + 参考潜变量 [帧, 64]）。
 * 流程与 tools/ming_bench_prep.py 一致：
 *  - 16 kHz → [SpeakerFbank]（Kaldi fbank + CMN）→ CAM++（复用声纹模型 [SpeakerEmbedder]）→ speaker_projection → 896 维；
 *  - 44.1 kHz，左侧补零到 3528 的整数倍 → audio_encoder（posterior_noise 用固定种子的高斯噪声）→ 潜变量。
 * 参考音频截到 [MAX_SEC] 秒（潜变量每帧占一个提示词位置，太长拖慢每段合成）。
 * 内置音色：assets ming/voice_lingguang.bin（上游参考音频 lingguang.wav，MIT）。
 * 用户音色：<ming 目录>/voices/<名字>.bin + <名字>.txt（参考文字）。
 */
object MingVoices {
    const val BUILTIN = MingBackend.VOICE_DEFAULT
    const val MAX_SEC = 10
    const val MIN_SEC = 2

    class Entry(val name: String, val builtin: Boolean, val refText: String, val frames: Int)

    fun dir(ctx: Context) = File(MingAssetStore.dir(ctx), "voices").apply { mkdirs() }

    fun list(ctx: Context): List<Entry> {
        val user = dir(ctx).listFiles { f -> f.name.endsWith(".bin") }.orEmpty().sortedBy { it.name }.mapNotNull { f ->
            val n = f.name.removeSuffix(".bin")
            runCatching { Entry(n, false, File(f.parentFile, "$n.txt").readText().trim(), f.inputStream().use(MingBenchFiles::readVoice).frames) }.getOrNull()
        }
        return listOf(Entry(BUILTIN, true, MingBackend.REF_TEXT_DEFAULT, 42)) + user
    }

    /** 读音色与参考文字；找不到用户音色时回退到内置 */
    fun load(ctx: Context, name: String): Pair<MingEngine.Voice, String> {
        if (name != BUILTIN) {
            val f = File(dir(ctx), "$name.bin")
            if (f.isFile) return f.inputStream().use(MingBenchFiles::readVoice) to File(dir(ctx), "$name.txt").readText().trim()
        }
        return ctx.assets.open("ming/voice_$BUILTIN.bin").use(MingBenchFiles::readVoice) to MingBackend.REF_TEXT_DEFAULT
    }

    fun delete(ctx: Context, name: String) {
        if (name == BUILTIN) return
        File(dir(ctx), "$name.bin").delete(); File(dir(ctx), "$name.txt").delete()
    }

    fun safeName(s: String) = s.trim().replace(Regex("""[\\/:*?"<>|\s]+"""), "_").take(32).ifEmpty { "voice" }

    /** 建音色；返回音色名。阻塞，几秒到十几秒（audio_encoder 约 500 MB 要临时加载）。 */
    fun create(ctx: Context, uri: Uri, nameIn: String, refText: String, progress: (String) -> Unit): String {
        require(refText.isNotBlank()) { tr("请填写参考音频里说的话") }
        require(MingAssetStore.cloneReady(ctx)) { tr("建音色的模型还没下载") }
        val name = safeName(nameIn).let { if (it == BUILTIN) it + "_1" else it }
        progress(tr("解码音频…"))
        val tmp = File(ctx.cacheDir, "mingref_${System.currentTimeMillis()}.f32")
        val (dec, raw) = AudioIo.decodeKeep(ctx, uri, tmp)
        try {
            val sec = raw.frames.toDouble() / raw.rate
            require(sec >= MIN_SEC) { tr("参考音频太短（{0} 秒），至少 {1} 秒", "%.1f".format(sec), MIN_SEC) }
            // 原采样率单声道（截到 MAX_SEC）
            val n = minOf(raw.frames, raw.rate.toLong() * MAX_SEC).toInt()
            val mono = FloatArray(n)
            java.io.RandomAccessFile(tmp, "r").use { raf ->
                val fb = raf.channel.map(java.nio.channels.FileChannel.MapMode.READ_ONLY, 0, n * 8L).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
                for (i in 0 until n) mono[i] = (fb.get(2 * i) + fb.get(2 * i + 1)) * 0.5f
            }
            val x16 = dec.samples.copyOf(minOf(dec.samples.size, 16000 * MAX_SEC))
            val env = OrtEnvironment.getEnvironment()
            val md = MingAssetStore.dir(ctx)
            // 1. 说话人槽
            progress(tr("提取声纹…"))
            val e192 = SpeakerEmbedder(Voiceprint.modelFile(ctx)!!, threads = 2).use { it.embed(x16) } ?: error(tr("参考音频里有效语音太少"))
            val spk = OrtSession.SessionOptions().use { o ->
                env.createSession(File(md, "speaker_projection.onnx").absolutePath, o).use { s ->
                    OnnxTensor.createTensor(env, FloatBuffer.wrap(e192), longArrayOf(1, 192)).use { t ->
                        s.run(mapOf("spk_emb" to t)).use { r -> floats(r.get(0) as OnnxTensor) }
                    }
                }
            }
            require(spk.size == MingEngine.HIDDEN) { "speaker_projection 输出 ${spk.size}" }
            // 2. 参考潜变量
            progress(tr("编码参考音频…"))
            val w44 = if (raw.rate == MingEngine.SAMPLE_RATE) mono else Resampler.convert(mono, raw.rate, MingEngine.SAMPLE_RATE)
            val pad = (MingEngine.SAMPLES_PER_FRAME - w44.size % MingEngine.SAMPLES_PER_FRAME) % MingEngine.SAMPLES_PER_FRAME
            val wav = FloatArray(pad + w44.size).also { System.arraycopy(w44, 0, it, pad, w44.size) }
            val nf = wav.size / MingEngine.SAMPLES_PER_FRAME
            val rng = java.util.Random(1895)
            val noise = FloatArray(nf * MingEngine.LATENT) { rng.nextGaussian().toFloat() }
            val lat = OrtSession.SessionOptions().use { o ->
                o.setIntraOpNumThreads(4)
                env.createSession(File(md, "audio_encoder.onnx").absolutePath, o).use { s ->
                    OnnxTensor.createTensor(env, FloatBuffer.wrap(wav), longArrayOf(1, wav.size.toLong())).use { w ->
                        OnnxTensor.createTensor(env, FloatBuffer.wrap(noise), longArrayOf(1, nf.toLong(), MingEngine.LATENT.toLong())).use { z ->
                            s.run(mapOf("waveform" to w, "posterior_noise" to z)).use { r -> floats(r.get(0) as OnnxTensor) }
                        }
                    }
                }
            }
            require(lat.size == nf * MingEngine.LATENT) { "audio_encoder 输出 ${lat.size}，应为 ${nf * MingEngine.LATENT}" }
            // 3. 落盘（与 ming_bench_prep.py 的 voice.bin 同格式）
            val f = File(dir(ctx), "$name.bin")
            DataOutputStream(f.outputStream().buffered()).use { o ->
                o.write("MINGV001".toByteArray())
                val bb = ByteBuffer.allocate(4 + (spk.size + lat.size) * 4).order(ByteOrder.LITTLE_ENDIAN)
                bb.putInt(nf); spk.forEach { bb.putFloat(it) }; lat.forEach { bb.putFloat(it) }
                o.write(bb.array())
            }
            File(dir(ctx), "$name.txt").writeText(refText.trim())
            L.i("Ming 音色 $name：参考 ${"%.1f".format(minOf(sec, MAX_SEC.toDouble()))} s，$nf 帧")
            return name
        } finally { tmp.delete() }
    }

    private fun floats(t: OnnxTensor): FloatArray { val b = t.floatBuffer; return FloatArray(b.remaining()).also { b.get(it) } }
}
