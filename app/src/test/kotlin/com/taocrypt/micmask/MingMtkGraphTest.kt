package com.taocrypt.micmask

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * 天玑 Ming flow_head 的 .tflite 写法（[MingMtkNpu]）：真模型写出 + 结构核对。
 * 需要模型：MING_DIR=<ming-3.0-tts-0.5b-onnx 目录>（没设跳过，CI 不跑）。
 * MICMASK_MING_MTK_OUT=<目录> 时把 tflite 留在那给沙箱 Python（ai-edge-litert CPU）对 ORT 参考算 SNR。
 * 结构核对用迷你 FlatBuffer 读取器：输入名/顺序/形状、输出形状、算子集合、文件大小（51 份权重 fp32 只写一次）。
 */
class MingMtkGraphTest {
    private class Fb(val b: ByteBuffer) {
        fun u32(p: Int) = b.getInt(p)
        fun ind(p: Int) = p + b.getInt(p)
        fun field(tp: Int, f: Int): Int {
            val vt = tp - b.getInt(tp); val vl = b.getShort(vt).toInt()
            if (4 + 2 * f >= vl) return -1
            val o = b.getShort(vt + 4 + 2 * f).toInt()
            return if (o == 0) -1 else tp + o
        }
        fun tab(tp: Int, f: Int) = field(tp, f).let { if (it < 0) -1 else ind(it) }
        fun vec(tp: Int, f: Int): Pair<Int, Int> = field(tp, f).let { if (it < 0) 0 to 0 else { val v = ind(it); v + 4 to b.getInt(v) } }
        fun ints(tp: Int, f: Int): IntArray { val (p, n) = vec(tp, f); return IntArray(n) { b.getInt(p + 4 * it) } }
        fun int(tp: Int, f: Int, d: Int) = field(tp, f).let { if (it < 0) d else b.getInt(it) }
        fun byte(tp: Int, f: Int, d: Int) = field(tp, f).let { if (it < 0) d else b.get(it).toInt() }
        fun str(tp: Int, f: Int): String { val p = ind(field(tp, f)); val n = b.getInt(p); return String(ByteArray(n) { b.get(p + 4 + it) }, Charsets.UTF_8) }
        fun tabs(tp: Int, f: Int): List<Int> { val (p, n) = vec(tp, f); return List(n) { ind(p + 4 * it) } }
    }

    @Test fun realFlowHeadGraph() {
        val dir = System.getenv("MING_DIR")?.let(::File)
        assumeTrue(dir != null && File(dir, "flow_head.onnx").isFile)
        val dumpDir = System.getenv("MICMASK_MING_MTK_OUT")?.let(::File)
        val tmpDir = if (dumpDir != null) dumpDir.apply { mkdirs() }
            else kotlin.io.path.createTempDirectory("mingmtk").toFile()
        var raf: java.io.RandomAccessFile? = null
        try {
            val out = File(tmpDir, "ming_flow.tflite")
            val t0 = System.currentTimeMillis()
            val nOps = MingMtkNpu.writeTflite(File(dir, "flow_head.onnx"), out)
            println("Ming 天玑 flow 图：${out.length() shr 20} MB，$nOps 个算子，写图 ${System.currentTimeMillis() - t0} ms")
            // 51 份共享权重 fp32 约 407 MB，只写一次（写重复了会是 GB 级）
            assertTrue("文件大小异常：${out.length()}", out.length() in 380L * 1024 * 1024..430L * 1024 * 1024)

            // mmap 读（tflite 约 408 MB，不进堆；用完在 finally 里先关 channel 再删临时目录）
            val r = java.io.RandomAccessFile(out, "r").also { raf = it }
            val fb = Fb(r.channel.map(java.nio.channels.FileChannel.MapMode.READ_ONLY, 0, out.length()).order(ByteOrder.LITTLE_ENDIAN))
            assertEquals("TFL3", String(ByteArray(4) { fb.b.get(4 + it) }))
            val root = fb.ind(0)
            val codes = fb.tabs(root, 1).map { c -> maxOf(fb.byte(c, 0, 0), fb.int(c, 3, 0)) }
            val sg = fb.tabs(root, 2).single()
            val tens = fb.tabs(sg, 0)
            val names = tens.map { fb.str(it, 3) }; val shapes = tens.map { fb.ints(it, 0) }
            val ins = fb.ints(sg, 1); val outs = fb.ints(sg, 2)
            val ops = fb.tabs(sg, 3)
            assertEquals(listOf("noise", "cond", "latent_history", "cfg_scale"), ins.map { names[it] })
            assertTrue(shapes[ins[0]].contentEquals(intArrayOf(1, 1, 64)))
            assertTrue(shapes[ins[1]].contentEquals(intArrayOf(1, 1, 896)))
            assertTrue(shapes[ins[2]].contentEquals(intArrayOf(1, 1, 64)))
            assertEquals(0, shapes[ins[3]].size)
            assertEquals(listOf("y"), outs.map { names[it] })
            assertTrue(shapes[outs[0]].contentEquals(intArrayOf(1, 1, 64)))
            assertEquals(nOps, ops.size)
            val opCodes = ops.map { codes[fb.int(it, 0, 0)] }
            // 只用写图器声明过的算子（ADD/CONCAT/FC/MUL/RESHAPE/SOFTMAX/TRANSPOSE/MEAN/SUB/DIV/SLICE/SQRT/BMM/GELU）
            val allowed = setOf(0, 2, 9, 18, 22, 25, 39, 40, 41, 42, 65, 75, 126, 150)
            assertTrue("意外算子：${opCodes.toSet() - allowed}", allowed.containsAll(opCodes.toSet()))
            assertEquals(502, opCodes.count { it == 9 })   // 502 次线性层（51 份权重 × 10 步展开）
            println("Ming 天玑 flow 图结构：${tens.size} 个张量，${ops.size} 个算子，输入/输出形状对")
        } finally {
            runCatching { raf?.close() }
            if (dumpDir == null) tmpDir.deleteRecursively()
        }
    }
}
