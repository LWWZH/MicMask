package micmask.core

import java.io.File

/**
 * 把 llm_decode.onnx（只吃 1 个 token）改成可一次吃多个 token 的图（llm_decode_batch.onnx），用于批量预填。
 *
 * 导出时 q_len 被固定成 1：每层 4 个 Reshape 的目标形状常量是 [1,1,14,64] / [1,1,2,64] / [1,1,896]，
 * 输入 inputs_embeds / position_ids / attention_mask 的 q 维声明为 1。改法全部等长、原地改字节，不重排 protobuf：
 * - Reshape 形状常量第二维 1 → 0（ONNX Reshape 里 0 表示沿用输入的该维，即 q_len）；
 * - 输入的那一维 Dimension{dim_value=1}（字节 08 01）→ Dimension{dim_param=""}（字节 12 00，未知维）。
 * 权重仍在 llm_weights.bin（外部数据，按相对路径找），所以输出文件必须和它放在同一目录。
 * 同一个会话既批量预填又逐帧解码，不会像另开 llm_prefill 那样再预打包一份权重（+约 490 MiB）。
 * 沙盒对拍：批量预填的 last_hidden / stop_logits 与官方 llm_prefill.onnx 逐位一致。
 */
object MingBatchGraph {
    const val OUT = "llm_decode_batch.onnx"

    private class F(val num: Int, val wire: Int, val start: Int, val vStart: Int, val end: Int, val varint: Long)

    private fun varint(b: ByteArray, p: IntArray): Long {
        var r = 0L; var s = 0
        while (true) { val x = b[p[0]++].toInt() and 0xFF; r = r or ((x and 0x7F).toLong() shl s); if (x and 0x80 == 0) return r; s += 7 }
    }

    private fun fields(b: ByteArray, from: Int, to: Int): List<F> {
        val out = ArrayList<F>(); val p = intArrayOf(from)
        while (p[0] < to) {
            val st = p[0]; val key = varint(b, p); val num = (key ushr 3).toInt(); val wire = (key and 7).toInt()
            when (wire) {
                0 -> { val vs = p[0]; val v = varint(b, p); out.add(F(num, 0, st, vs, p[0], v)) }
                1 -> { out.add(F(num, 1, st, p[0], p[0] + 8, 0)); p[0] += 8 }
                2 -> { val n = varint(b, p).toInt(); val vs = p[0]; p[0] += n; out.add(F(num, 2, st, vs, p[0], n.toLong())) }
                5 -> { out.add(F(num, 5, st, p[0], p[0] + 4, 0)); p[0] += 4 }
                else -> error("wire $wire @$st")
            }
        }
        return out
    }

    private fun str(b: ByteArray, f: F) = String(b, f.vStart, f.end - f.vStart, Charsets.UTF_8)
    private fun sub(b: ByteArray, f: F, num: Int) = fields(b, f.vStart, f.end).filter { it.num == num && it.wire == 2 }

    /** 改好的图（已存在且比源新就直接用）；改不了返回 null（调用方退回逐 token 预填） */
    fun ensure(dir: File): File? = runCatching {
        val src = File(dir, "llm_decode.onnx"); val dst = File(dir, OUT)
        if (dst.isFile && dst.lastModified() >= src.lastModified() && dst.length() == src.length()) return dst
        val b = src.readBytes()
        val n = patch(b)
        require(n.first == 96 && n.second == 3) { "改动数不符：reshape=${n.first} 输入=${n.second}" }
        val tmp = File(dir, "$OUT.tmp"); tmp.writeBytes(b)
        require(tmp.renameTo(dst)) { "重命名失败" }
        dst
    }.getOrNull()

    /** 原地改字节；返回（改了几个 Reshape 常量，改了几个输入维） */
    internal fun patch(b: ByteArray): Pair<Int, Int> {
        val graph = fields(b, 0, b.size).first { it.num == 7 && it.wire == 2 }
        val gf = fields(b, graph.vStart, graph.end)
        // NodeProto: 1 input, 2 output, 4 op_type, 5 attribute
        val nodes = gf.filter { it.num == 1 && it.wire == 2 }.map { nf ->
            val fs = fields(b, nf.vStart, nf.end)
            Triple(fs.firstOrNull { it.num == 4 && it.wire == 2 }?.let { str(b, it) } ?: "", fs, nf)
        }
        val shapeNames = HashSet<String>()
        for ((op, fs, _) in nodes) if (op == "Reshape") fs.filter { it.num == 1 && it.wire == 2 }.getOrNull(1)?.let { shapeNames.add(str(b, it)) }
        var reshapes = 0
        for ((op, fs, _) in nodes) {
            if (op != "Constant") continue
            val out = fs.firstOrNull { it.num == 2 && it.wire == 2 }?.let { str(b, it) } ?: continue
            if (out !in shapeNames) continue
            val attr = fs.firstOrNull { it.num == 5 && it.wire == 2 } ?: continue
            val t = sub(b, attr, 5).firstOrNull() ?: continue          // AttributeProto.t
            val tf = fields(b, t.vStart, t.end)
            val dims = tf.filter { it.num == 1 && it.wire == 0 }.map { it.varint }
            if (tf.firstOrNull { it.num == 2 && it.wire == 0 }?.varint != 7L) continue   // INT64
            val raw = tf.firstOrNull { it.num == 9 && it.wire == 2 }
            if (dims.size != 1 || dims[0] !in 3L..4L) continue
            if (raw != null) {
                val bb = java.nio.ByteBuffer.wrap(b, raw.vStart, raw.end - raw.vStart).order(java.nio.ByteOrder.LITTLE_ENDIAN)
                val v0 = bb.getLong(raw.vStart); val v1 = bb.getLong(raw.vStart + 8)
                if (v0 == 1L && v1 == 1L) { for (k in 0 until 8) b[raw.vStart + 8 + k] = 0; reshapes++ }
            } else {
                // int64_data（packed，字段 7）：第二个 varint 是单字节 0x01 → 0x00
                val packed = tf.firstOrNull { it.num == 7 && it.wire == 2 } ?: continue
                if (b[packed.vStart].toInt() == 1 && b[packed.vStart + 1].toInt() == 1) { b[packed.vStart + 1] = 0; reshapes++ }
            }
        }
        // 输入：ValueInfoProto 1 name, 2 type → TypeProto 1 tensor_type → 2 shape → 1 dim（Dimension：1 dim_value / 2 dim_param）
        val want = mapOf("inputs_embeds" to 1, "position_ids" to 1, "attention_mask" to 2)
        var inputs = 0
        for (vi in gf.filter { it.num == 11 && it.wire == 2 }) {
            val vf = fields(b, vi.vStart, vi.end)
            val name = vf.firstOrNull { it.num == 1 && it.wire == 2 }?.let { str(b, it) } ?: continue
            val idx = want[name] ?: continue
            val type = vf.firstOrNull { it.num == 2 && it.wire == 2 } ?: continue
            val tt = sub(b, type, 1).firstOrNull() ?: continue
            val shape = sub(b, tt, 2).firstOrNull() ?: continue
            val dim = sub(b, shape, 1).getOrNull(idx) ?: continue
            if (dim.end - dim.vStart == 2 && b[dim.vStart].toInt() == 0x08 && b[dim.vStart + 1].toInt() == 0x01) {
                b[dim.vStart] = 0x12; b[dim.vStart + 1] = 0x00; inputs++
            }
        }
        return reshapes to inputs
    }
}
