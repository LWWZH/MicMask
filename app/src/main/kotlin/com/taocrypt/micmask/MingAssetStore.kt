package com.taocrypt.micmask

import android.content.Context
import micmask.core.MingEngine
import java.io.File

/**
 * Ming-3.0-tts-0.5B 离线模型（实验）：App 内一键下载，不进仓库、不进 APK。
 *
 *  - 来源：KuroiSenko/ming-3.0-tts-0.5b-onnx，钉在 revision 761bd0dc（2026-12-22）；MIT。
 *    上游权重 inclusionAI/Ming-3.0-tts-0.5B，MIT。见 NOTICE.md。
 *  - 只下合成要用的 6 个模型文件（约 1.04 GB）+ 3 个分词器文件（约 4.3 MB）：只用 llm_decode（不下 llm_prefill，见 [MingEngine]），
 *    不下 LoRA 图和建音色用的 audio_encoder / speaker_embedding（路线第 7 步再加）。
 *  - 镜像：hf-mirror.com / hf-mirror.net / aifasthub.com / hf-cdn.sufy.com / huggingface.co（2026-12-27 实测五个都能按
 *    revision 取到同一文件、支持 Range；海外出口时除 hf-mirror.net 外多数会 302 到 HF 的 CDN），下载前并发测速排序（[com.taocrypt.micmask.repo.ModelRepo.rankMirrors]），
 *    每个文件按排好的顺序试，校验大小 + sha256（sha256 与 HF 的 LFS oid 一致）。和声纹模型同一套 downloadDirect。
 *  - 目录：<外部私有目录>/ming（外部建不出用内部）；MINGBENCH 基准也读这里。
 */
object MingAssetStore {
    class Spec(val file: String, val size: Long, val sha256: String)

    const val REPO = "KuroiSenko/ming-3.0-tts-0.5b-onnx"
    const val REVISION = "761bd0dc9eebcb08c3bde162bf242e248d805013"

    val MODELS = listOf(
        Spec("llm_decode.onnx", 1_195_927L, "07443eb23d472d092d56f509942d32086f8c5f17356b336adec8559b19b170f7"),
        Spec("llm_weights.bin", 402_554_880L, "b7a6524811172406535ad9389cad5ccc499066a1d356c728afc6f71b00e8cf30"),
        Spec("flow_head.onnx", 65_190_049L, "501cfb180523842dd1da0deb185707d143877af346dff0cc458fc62d98a2e8d1"),
        Spec("aggregator.onnx", 64_022_540L, "1aec6f1d9cfda69fb96e0b803addcf881616ad0af2c0a211ae08e288a1dc61b9"),
        Spec("vocoder.onnx", 234_957_699L, "e87d375790cf848fad0837d0193bcebf8b31ae100b2eac2a3846d40fd79d3e55"),
        Spec("token_embedding.onnx", 272_269_730L, "7dd1fb19d4908c3da001742a04c19cf29a14c623f39bf65db1ddf58063868424"),
        // 分词器（core/QwenTokenizer），端上把文字直接转 token，不再依赖预算的 .ids
        Spec("vocab.json", 2_776_833L, "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"),
        Spec("merges.txt", 1_671_853L, "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5"),
        Spec("added_tokens.json", 1_785L, "34394b1e16d7da2db16618bd43a0f970902ade0075480bcd812fe62d559ec319"),
    )
    val TOTAL_BYTES: Long get() = MODELS.sumOf { it.size }

    /** 建音色另需（约 495 MB）：audio_encoder 把参考音频编成潜变量，speaker_projection 把 CAM++ 声纹投到 896 维。CAM++ 本身复用声纹模型（[Voiceprint]，同一文件，沙盒对拍 cos 0.99999994）。 */
    val CLONE = listOf(
        Spec("audio_encoder.onnx", 493_727_722L, "043cae457ed1631792c2654635cfbf1650df2464dc747885fc93b0b4e18b2b21"),
        Spec("speaker_projection.onnx", 692_162L, "22fec4117cb5841603cb6830f4b71d19de0f80d719faf828d6e6a247245442e9"),
    )
    val CLONE_BYTES: Long get() = CLONE.sumOf { it.size } + com.taocrypt.micmask.SpeakerEmbedder.SIZE

    /** 镜像根地址（同一 revision）；下载前测速排序 */
    val MIRRORS = listOf(
        "https://hf-mirror.com",
        "https://hf-mirror.net",
        "https://aifasthub.com",
        "https://hf-cdn.sufy.com",
        "https://huggingface.co",
    )
    fun url(base: String, s: Spec) = "$base/$REPO/resolve/$REVISION/${s.file}"

    fun externalDir(ctx: Context) = File(ctx.getExternalFilesDir(null) ?: File(ctx.filesDir, "ext"), "ming")
    fun internalDir(ctx: Context) = File(ctx.filesDir, "ming")

    /** 已有文件的目录优先；都没有就用外部（建不出用内部） */
    fun dir(ctx: Context): File =
        listOf(externalDir(ctx), internalDir(ctx)).firstOrNull { d -> MODELS.any { File(d, it.file).length() == it.size } }
            ?: Dirs.extOrInternal(externalDir(ctx), internalDir(ctx), "Ming")

    private fun ok(d: File, s: Spec) = File(d, s.file).length() == s.size
    fun missing(ctx: Context): List<Spec> = dir(ctx).let { d -> MODELS.filter { !ok(d, it) } }
    fun ready(ctx: Context) = missing(ctx).isEmpty()
    fun bytes(ctx: Context): Long = listOf(externalDir(ctx), internalDir(ctx)).sumOf { d -> (MODELS + CLONE).sumOf { File(d, it.file).takeIf { f -> f.isFile }?.length() ?: 0L } }

    /**
     * 下载缺的文件。先测速给镜像排序，每个文件按这个顺序试（失败自动换下一个）。
     * [progress] 为合计进度与当前文件名。失败抛异常，消息给用户看。
     */
    fun download(ctx: Context, progress: (Float, String) -> Unit) {
        val d = dir(ctx)
        val probe = MODELS.first()   // 最小的文件测速（1 KB 区间）
        val order = com.taocrypt.micmask.repo.ModelRepo.rankMirrors(MIRRORS.map { url(it, probe) })
            .map { u -> MIRRORS.first { u.startsWith(it) } }
        L.i("Ming 下载：镜像顺序 ${order.joinToString()}")
        val total = TOTAL_BYTES.toFloat()
        var before = 0L
        for (s in MODELS) {
            if (!ok(d, s)) {
                com.taocrypt.micmask.repo.ModelRepo.downloadDirect(order.map { url(it, s) }, File(d, s.file), s.sha256, s.size) { p ->
                    progress((before + p * s.size) / total, s.file)
                }
            }
            before += s.size
        }
        check(MingEngine.FILES.all { File(d, it).isFile }) { "Ming 文件清单与引擎不一致" }
        progress(1f, "")
    }

    fun cloneReady(ctx: Context) = dir(ctx).let { d -> CLONE.all { ok(d, it) } } && Voiceprint.modelReady(ctx)

    /** 下载建音色要的文件（含声纹模型），只下缺的 */
    fun downloadClone(ctx: Context, progress: (Float, String) -> Unit) {
        val d = dir(ctx)
        val order = com.taocrypt.micmask.repo.ModelRepo.rankMirrors(MIRRORS.map { url(it, CLONE[1]) }).map { u -> MIRRORS.first { u.startsWith(it) } }
        val total = CLONE_BYTES.toFloat(); var before = 0L
        for (s in CLONE) {
            if (!ok(d, s)) com.taocrypt.micmask.repo.ModelRepo.downloadDirect(order.map { url(it, s) }, File(d, s.file), s.sha256, s.size) { p ->
                progress((before + p * s.size) / total, s.file) }
            before += s.size
        }
        if (!Voiceprint.modelReady(ctx)) Voiceprint.download(ctx) { p -> progress((before + p * com.taocrypt.micmask.SpeakerEmbedder.SIZE) / total, com.taocrypt.micmask.SpeakerEmbedder.MODEL) }
        progress(1f, "")
    }

    /** 两处都删，返回释放的字节数 */
    fun delete(ctx: Context): Long {
        var b = 0L
        for (d in listOf(externalDir(ctx), internalDir(ctx))) for (s in MODELS + CLONE) {
            val f = File(d, s.file)
            if (f.isFile) { b += f.length(); f.delete() }
            File(d, s.file + ".part").delete()
        }
        // 端上由 llm_decode.onnx 改出的批量图（MingBatchGraph）
        for (d in listOf(externalDir(ctx), internalDir(ctx))) File(d, micmask.core.MingBatchGraph.OUT).let { if (it.isFile) { b += it.length(); it.delete() } }
        return b
    }
}
