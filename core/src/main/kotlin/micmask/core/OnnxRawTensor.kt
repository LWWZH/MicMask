package micmask.core

import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel

/**
 * 在 .onnx 文件里找某个初始值（initializer）的 raw_data 字节位置，不把整个模型读进内存。
 * 只扫 protobuf 的字段头（ModelProto.graph=7 → GraphProto.initializer=5 → TensorProto），遇到大字段直接跳过，
 * 所以 260 MB 的模型也只读几 KB。用来把 token_embedding.onnx 的嵌入表直接 mmap（见 [MingEngine]）。
 *
 * 只用 RandomAccessFile / FileChannel.map，Android 与桌面 JVM 都支持。
 */
object OnnxRawTensor {
    class Loc(val name: String, val dataType: Int, val dims: LongArray, val offset: Long, val length: Long)

    const val FLOAT = 1
    const val FLOAT16 = 10

    private class Reader(private val f: RandomAccessFile) {
        val size = f.length()
        private val buf = ByteArray(1 shl 16)
        private var bufStart = 0L
        private var bufLen = 0
        var pos = 0L

        private fun byte(): Int {
            if (pos < bufStart || pos >= bufStart + bufLen) {
                f.seek(pos); bufStart = pos
                bufLen = f.read(buf, 0, buf.size).coerceAtLeast(0)
                if (bufLen == 0) error("ONNX 文件意外结束 @$pos")
            }
            return buf[(pos++ - bufStart).toInt()].toInt() and 0xFF
        }

        fun varint(): Long {
            var r = 0L; var s = 0
            while (true) {
                val b = byte(); r = r or ((b and 0x7F).toLong() shl s)
                if (b and 0x80 == 0) return r
                s += 7; require(s < 64) { "varint 过长 @$pos" }
            }
        }

        fun bytes(n: Int): ByteArray = ByteArray(n) { byte().toByte() }

        /** 跳过一个字段的值 */
        fun skip(wire: Int) {
            when (wire) {
                0 -> varint()
                1 -> pos += 8
                2 -> { val n = varint(); pos += n }
                5 -> pos += 4
                else -> error("不支持的 protobuf wire type $wire @$pos")
            }
        }
    }

    /** 找名为 [name] 的初始值；[name] 为 null 时取第一个。找不到或不是内嵌 raw_data（外部数据）时抛异常。 */
    fun find(file: File, name: String? = null): Loc = RandomAccessFile(file, "r").use { raf ->
        val r = Reader(raf)
        // ModelProto：找 graph(7)
        while (r.pos < r.size) {
            val key = r.varint(); val num = (key ushr 3).toInt(); val wire = (key and 7).toInt()
            if (num == 7 && wire == 2) {
                val gEnd = r.varint() + r.pos
                while (r.pos < gEnd) {
                    val k2 = r.varint(); val n2 = (k2 ushr 3).toInt(); val w2 = (k2 and 7).toInt()
                    if (n2 == 5 && w2 == 2) {
                        val tEnd = r.varint() + r.pos
                        val t = tensor(r, tEnd)
                        if (t != null && (name == null || t.name == name)) return t
                        r.pos = tEnd
                    } else r.skip(w2)
                }
                error("${file.name} 里没有初始值 ${name ?: ""}")
            } else r.skip(wire)
        }
        error("${file.name} 里没有 graph")
    }

    private fun tensor(r: Reader, end: Long): Loc? {
        val dims = ArrayList<Long>(); var type = 0; var tname = ""; var off = -1L; var len = 0L
        while (r.pos < end) {
            val key = r.varint(); val num = (key ushr 3).toInt(); val wire = (key and 7).toInt()
            when {
                num == 1 && wire == 0 -> dims.add(r.varint())
                num == 1 && wire == 2 -> { val e = r.varint() + r.pos; while (r.pos < e) dims.add(r.varint()) }
                num == 2 && wire == 0 -> type = r.varint().toInt()
                num == 8 && wire == 2 -> { val n = r.varint().toInt(); require(n in 0..4096) { "名字过长" }; tname = String(r.bytes(n), Charsets.UTF_8) }
                num == 9 && wire == 2 -> { len = r.varint(); off = r.pos; r.pos += len }
                else -> r.skip(wire)
            }
        }
        if (off < 0) return null
        return Loc(tname, type, dims.toLongArray(), off, len)
    }

    /** 只读映射这段 raw_data（小端）。映射是惰性的：只有读到的页才进常驻内存。 */
    fun map(file: File, loc: Loc): MappedByteBuffer = RandomAccessFile(file, "r").use { raf ->
        raf.channel.map(FileChannel.MapMode.READ_ONLY, loc.offset, loc.length).also { it.order(ByteOrder.LITTLE_ENDIAN) }
    }
}

/**
 * fp16 嵌入表 [rows, dim] 的 mmap 视图，按 token id 取行并转成 float32（与 ONNX 图里 Gather→Cast 逐位一致）。
 * 取代每段临时打开 token_embedding 会话（那样每段约 0.9 s，且瞬时多占约 520 MiB：模型字节 + 张量副本）。
 */
class MmapEmbedding(file: File, tensorName: String? = null) {
    val rows: Int
    val dim: Int
    private val buf: MappedByteBuffer

    init {
        val loc = OnnxRawTensor.find(file, tensorName)
        require(loc.dataType == OnnxRawTensor.FLOAT16 && loc.dims.size == 2) { "嵌入表应为 fp16 二维，实为 type=${loc.dataType} dims=${loc.dims.toList()}" }
        rows = loc.dims[0].toInt(); dim = loc.dims[1].toInt()
        require(loc.length == rows.toLong() * dim * 2) { "嵌入表长度 ${loc.length} 与形状不符" }
        buf = OnnxRawTensor.map(file, loc)
    }

    /** ids → [ids.size * dim]（行优先） */
    fun lookup(ids: IntArray): FloatArray {
        val out = FloatArray(ids.size * dim)
        for ((i, id) in ids.withIndex()) {
            require(id in 0 until rows) { "token id 越界：$id" }
            val base = id.toLong() * dim * 2
            for (k in 0 until dim) out[i * dim + k] = OnnxDequant.f16ToF32(buf.getShort((base + 2L * k).toInt()))
        }
        return out
    }
}
