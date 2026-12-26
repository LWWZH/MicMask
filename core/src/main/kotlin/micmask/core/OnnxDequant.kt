package micmask.core

import java.io.BufferedOutputStream
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.OutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * 把 ONNX 里的 com.microsoft::MatMulNBits（4/8 位分块量化）改写成普通 MatMul + 还原后的权重，给 NPU（QNN HTP 不支持 MatMulNBits）用。
 * 与 tools/ming_dequant.py 同算法（对拍见 core 测试 OnnxDequantTest）：W[n,k] = (q − zp) · scale，zp 缺省 2^(bits−1)，
 * 权重转置成 [K, N]；共用同一份量化权重的节点（flow_head 把 10 步 Euler 展开，502 个节点共用 51 份）只还原一次。
 * [fp16] 时权重存 fp16 并在图开头插 Cast→float（体积减半，HTP 本来就按 fp16 算）。
 *
 * 纯手写 protobuf 流式改写：只解析 graph 的 node / initializer，其余字段原样拷贝；输出直接写文件，内存只占输入大小 + 单个权重。
 */
object OnnxDequant {
    class Stats(val replaced: Int, val uniqueWeights: Int, val bytesOut: Long)

    // ------------------------------------------------------------------ protobuf 基础
    private class Field(val num: Int, val wire: Int, val start: Int, val end: Int, val valueStart: Int, val varint: Long)

    private fun readVarint(b: ByteArray, p: IntArray): Long {
        var r = 0L; var s = 0
        while (true) { val x = b[p[0]++].toInt() and 0xFF; r = r or ((x and 0x7F).toLong() shl s); if (x < 0x80) return r; s += 7 }
    }

    private fun fields(b: ByteArray, from: Int, to: Int): List<Field> {
        val out = ArrayList<Field>(); val p = intArrayOf(from)
        while (p[0] < to) {
            val st = p[0]; val key = readVarint(b, p); val num = (key ushr 3).toInt(); val wire = (key and 7).toInt()
            when (wire) {
                0 -> { val v = readVarint(b, p); out += Field(num, 0, st, p[0], p[0], v) }
                1 -> { p[0] += 8; out += Field(num, 1, st, p[0], p[0] - 8, 0) }
                2 -> { val len = readVarint(b, p).toInt(); val vs = p[0]; p[0] += len; out += Field(num, 2, st, p[0], vs, 0) }
                5 -> { p[0] += 4; out += Field(num, 5, st, p[0], p[0] - 4, 0) }
                else -> error("protobuf wire type $wire @${st}")
            }
        }
        return out
    }

    private fun str(b: ByteArray, f: Field) = String(b, f.valueStart, f.end - f.valueStart, Charsets.UTF_8)

    private class W { val o = ByteArrayOutputStream()
        fun varint(v0: Long) { var v = v0; while (v and 0x7FL.inv() != 0L) { o.write(((v and 0x7F) or 0x80).toInt()); v = v ushr 7 }; o.write(v.toInt()) }
        fun key(num: Int, wire: Int) = varint(((num shl 3) or wire).toLong())
        fun int(num: Int, v: Long) { key(num, 0); varint(v) }
        fun bytes(num: Int, b: ByteArray) { key(num, 2); varint(b.size.toLong()); o.write(b) }
        fun str(num: Int, s: String) = bytes(num, s.toByteArray(Charsets.UTF_8))
        fun toByteArray(): ByteArray = o.toByteArray()
    }

    private fun writeLenField(out: OutputStream, num: Int, len: Long) {
        val w = W(); w.key(num, 2); w.varint(len); out.write(w.toByteArray())
    }

    // ------------------------------------------------------------------ ONNX 结构
    private class Node(val raw: Field, val op: String, val domain: String, val inputs: List<String>, val outputs: List<String>, val name: String, val attrs: Map<String, Long>)

    private fun parseNode(b: ByteArray, f: Field): Node {
        val ins = ArrayList<String>(); val outs = ArrayList<String>(); var op = ""; var name = ""; var dom = ""; val at = HashMap<String, Long>()
        for (x in fields(b, f.valueStart, f.end)) when (x.num) {
            1 -> ins += str(b, x); 2 -> outs += str(b, x); 3 -> name = str(b, x); 4 -> op = str(b, x); 7 -> dom = str(b, x)
            5 -> { var an = ""; var iv = 0L; var has = false
                for (y in fields(b, x.valueStart, x.end)) when (y.num) { 1 -> an = str(b, y); 3 -> { iv = y.varint; has = true } }
                if (has) at[an] = iv }
        }
        return Node(f, op, dom, ins, outs, name, at)
    }

    private class Tensor(val dims: List<Long>, val type: Int, val raw: ByteBuffer?)

    private fun parseTensor(b: ByteArray, f: Field): Pair<String, Tensor> {
        val dims = ArrayList<Long>(); var type = 0; var name = ""; var raw: ByteBuffer? = null
        for (x in fields(b, f.valueStart, f.end)) when (x.num) {
            1 -> if (x.wire == 0) dims += x.varint else { val p = intArrayOf(x.valueStart); while (p[0] < x.end) dims += readVarint(b, p) }
            2 -> type = x.varint.toInt(); 8 -> name = str(b, x)
            9 -> raw = ByteBuffer.wrap(b, x.valueStart, x.end - x.valueStart).slice().order(ByteOrder.LITTLE_ENDIAN)
        }
        return name to Tensor(dims, type, raw)
    }

    private fun tensorName(b: ByteArray, f: Field): String {
        for (x in fields(b, f.valueStart, f.end)) if (x.num == 8) return str(b, x)
        return ""
    }

    private const val FLOAT = 1; private const val UINT8 = 2; private const val FLOAT16 = 10

    /** float → IEEE 半精度，就近舍入到偶数 */
    internal fun f32ToF16(f: Float): Short {
        val x = java.lang.Float.floatToRawIntBits(f); val sign = (x ushr 16) and 0x8000
        val exp = (x ushr 23) and 0xFF; val mant = x and 0x7FFFFF
        if (exp == 0xFF) return (sign or 0x7C00 or (if (mant != 0) 0x200 else 0)).toShort()
        val e = exp - 127 + 15
        if (e >= 0x1F) return (sign or 0x7C00).toShort()
        if (e <= 0) {
            if (e < -10) return sign.toShort()
            val m = mant or 0x800000; val shift = 14 - e
            var h = m ushr shift; val rem = m and ((1 shl shift) - 1); val half = 1 shl (shift - 1)
            if (rem > half || (rem == half && (h and 1) == 1)) h++
            return (sign or h).toShort()
        }
        var h = (e shl 10) or (mant ushr 13); val rem = mant and 0x1FFF
        if (rem > 0x1000 || (rem == 0x1000 && (h and 1) == 1)) h++
        return (sign or h).toShort()
    }

    internal fun f16ToF32(h0: Short): Float {
        val h = h0.toInt() and 0xFFFF; val sign = (h and 0x8000) shl 16; val e = (h ushr 10) and 0x1F; val m = h and 0x3FF
        val bits = when {
            e == 0 -> if (m == 0) sign else { var mm = m; var ee = -14; while (mm and 0x400 == 0) { mm = mm shl 1; ee-- }; sign or ((ee + 127) shl 23) or ((mm and 0x3FF) shl 13) }
            e == 0x1F -> sign or 0x7F800000 or (m shl 13)
            else -> sign or ((e - 15 + 127) shl 23) or (m shl 13)
        }
        return java.lang.Float.intBitsToFloat(bits)
    }

    private fun floatsOf(t: Tensor): FloatArray {
        val r = t.raw ?: error("张量没有 raw_data")
        return when (t.type) {
            FLOAT -> FloatArray(r.remaining() / 4) { r.getFloat(it * 4) }
            FLOAT16 -> FloatArray(r.remaining() / 2) { f16ToF32(r.getShort(it * 2)) }
            else -> error("scale 类型 ${t.type}")
        }
    }

    /** 一份待还原权重：TensorProto 的头（dims/type/name + raw_data 的键和长度）先算好，数据写出时再算，内存只占一份 */
    private class Pending(val n: Node, val name: String, val fp16: Boolean) {
        val K = n.attrs["K"]!!.toInt(); val N = n.attrs["N"]!!.toInt()
        val dataSize = K.toLong() * N * (if (fp16) 2 else 4)
        val header: ByteArray = W().run {
            int(1, K.toLong()); int(1, N.toLong()); int(2, if (fp16) FLOAT16.toLong() else FLOAT.toLong()); str(8, name)
            key(9, 2); varint(dataSize); toByteArray()
        }
        val size get() = header.size + dataSize
    }

    /** 还原一份权重的数据（[K, N] 小端） */
    private fun dequant(n: Node, tens: Map<String, Tensor>, fp16: Boolean): ByteArray {
        val K = n.attrs["K"]!!.toInt(); val N = n.attrs["N"]!!.toInt(); val bits = (n.attrs["bits"] ?: 4L).toInt(); val bs = n.attrs["block_size"]!!.toInt()
        val q = tens[n.inputs[1]]!!.raw!!; val sc = floatsOf(tens[n.inputs[2]]!!)
        val nb = sc.size / N
        val blob = bs * bits / 8
        val zpT = n.inputs.getOrNull(3)?.takeIf { it.isNotEmpty() }?.let { tens[it]!! }
        require(n.inputs.getOrNull(4).isNullOrEmpty()) { "g_idx 不支持" }
        val zpDefault = (1 shl (bits - 1)).toFloat()
        fun zp(nIdx: Int, blk: Int): Float {
            val z = zpT ?: return zpDefault
            val r = z.raw!!
            return if (z.type == UINT8 && bits == 4) {
                val perRow = (nb + 1) / 2; val byte = r.get(nIdx * perRow + blk / 2).toInt() and 0xFF
                (if (blk % 2 == 0) byte and 0x0F else byte ushr 4).toFloat()
            } else if (z.type == UINT8) (r.get(nIdx * nb + blk).toInt() and 0xFF).toFloat() else floatsOf(z)[nIdx * nb + blk]
        }
        val es = if (fp16) 2 else 4
        val data = ByteBuffer.allocate(K * N * es).order(ByteOrder.LITTLE_ENDIAN)
        // 先按 [N, K] 算出一行，再写到转置位置 [k, n]
        val row = FloatArray(nb * bs)
        for (nn in 0 until N) {
            for (blk in 0 until nb) {
                val s = sc[nn * nb + blk]; val z = zp(nn, blk); val base = (nn * nb + blk) * blob
                for (j in 0 until bs) {
                    val v = if (bits == 4) { val by = q.get(base + j / 2).toInt() and 0xFF; if (j % 2 == 0) by and 0x0F else by ushr 4 }
                            else q.get(base + j).toInt() and 0xFF
                    row[blk * bs + j] = (v - z) * s
                }
            }
            for (k in 0 until K) { val off = (k * N + nn) * es; if (fp16) data.putShort(off, f32ToF16(row[k])) else data.putFloat(off, row[k]) }
        }
        return data.array()
    }

    private fun nodeBytes(op: String, ins: List<String>, outs: List<String>, name: String, intAttrs: Map<String, Long> = emptyMap()): ByteArray {
        val w = W()
        ins.forEach { w.str(1, it) }; outs.forEach { w.str(2, it) }; w.str(3, name); w.str(4, op)
        for ((k, v) in intAttrs) { val a = W(); a.str(1, k); a.int(3, v); a.int(20, 2 /* INT */); w.bytes(5, a.toByteArray()) }
        return w.toByteArray()
    }

    /** 改写 [src] → [dst]。没有 MatMulNBits 时也会原样写出（replaced = 0）。 */
    fun convert(src: File, dst: File, fp16: Boolean): Stats {
        val b = src.readBytes()
        val top = fields(b, 0, b.size)
        val gF = top.single { it.num == 7 }
        val gf = fields(b, gF.valueStart, gF.end)
        val nodes = gf.filter { it.num == 1 }.map { parseNode(b, it) }
        val nbits = nodes.filter { it.op == "MatMulNBits" }
        val needed = nbits.flatMap { it.inputs.drop(1).take(4) }.filter { it.isNotEmpty() }.toSet()
        val tens = HashMap<String, Tensor>()
        val initF = gf.filter { it.num == 5 }
        for (f in initF) { val nm = tensorName(b, f); if (nm in needed) tens[nm] = parseTensor(b, f).second }

        // 新节点与新权重
        val newNodes = ArrayList<ByteArray>(); val casts = ArrayList<ByteArray>(); val newInits = ArrayList<Pending>()
        val done = HashMap<List<String>, String>()
        for (n in nodes) {
            if (n.op != "MatMulNBits") { newNodes += b.copyOfRange(n.raw.valueStart, n.raw.end); continue }
            val key = n.inputs.drop(1).take(3)
            val wn = done.getOrPut(key) {
                val nm = n.inputs[1] + "_deq"
                newInits += Pending(n, nm, fp16)
                if (fp16) { casts += nodeBytes("Cast", listOf(nm), listOf(nm + "_f32"), nm + "_cast", mapOf("to" to FLOAT.toLong())); nm + "_f32" } else nm
            }
            val bias = n.inputs.getOrNull(5)?.takeIf { it.isNotEmpty() }
            if (bias != null) {
                newNodes += nodeBytes("MatMul", listOf(n.inputs[0], wn), listOf(n.outputs[0] + "_nobias"), n.name + "_mm")
                newNodes += nodeBytes("Add", listOf(n.outputs[0] + "_nobias", bias), listOf(n.outputs[0]), n.name + "_b")
            } else newNodes += nodeBytes("MatMul", listOf(n.inputs[0], wn), listOf(n.outputs[0]), n.name + "_mm")
        }
        val stillUsed = nodes.filter { it.op != "MatMulNBits" }.flatMap { it.inputs }.toSet()
        val drop = needed - stillUsed

        // 组装 graph：先 Cast 节点，再其余节点（拓扑序不变），初始化器去掉量化原件、加上还原权重，其他字段原样
        val parts = ArrayList<ByteArray>()
        fun fieldBytes(num: Int, payload: ByteArray): ByteArray { val w = W(); w.bytes(num, payload); return w.toByteArray() }
        casts.forEach { parts += fieldBytes(1, it) }
        newNodes.forEach { parts += fieldBytes(1, it) }
        for (f in gf) when (f.num) {
            1 -> {}
            5 -> if (tensorName(b, f) !in drop) parts += b.copyOfRange(f.start, f.end)
            else -> parts += b.copyOfRange(f.start, f.end)
        }
        fun lenKey(num: Int, len: Long) = W().run { key(num, 2); varint(len); toByteArray() }
        val gLen = parts.sumOf { it.size.toLong() } + newInits.sumOf { lenKey(5, it.size).size + it.size }
        var outBytes = 0L
        dst.parentFile?.mkdirs()
        val tmp = File(dst.path + ".tmp")
        BufferedOutputStream(tmp.outputStream(), 1 shl 20).use { o ->
            for (f in top) {
                if (f.num == 7) {
                    writeLenField(o, 7, gLen); parts.forEach { o.write(it) }
                    for (p in newInits) { o.write(lenKey(5, p.size)); o.write(p.header); o.write(dequant(p.n, tens, p.fp16)) }
                    outBytes += gLen
                }
                else { o.write(b, f.start, f.end - f.start); outBytes += f.end - f.start }
            }
        }
        dst.delete(); require(tmp.renameTo(dst)) { "改名失败 ${dst.name}" }
        return Stats(nbits.size, done.size, dst.length())
    }
}
