package micmask.core

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File
import java.nio.FloatBuffer

/** MING_DIR 下的 flow_head.onnx 改写后与原图 / Python 改写结果对拍；没设时跳过。 */
class OnnxDequantTest {
    @Test fun halfRoundTrip() {
        for (v in floatArrayOf(0f, 1f, -2.5f, 65504f, 6.1e-5f, 1e-7f, 0.1f, 3.14159f)) {
            val back = OnnxDequant.f16ToF32(OnnxDequant.f32ToF16(v))
            assertEquals("$v", v, back, kotlin.math.abs(v) * 1e-3f + 6e-8f)
        }
    }

    @Test fun flowHeadMatchesQuantizedGraph() {
        val dir = System.getenv("MING_DIR")?.let(::File)
        assumeTrue(dir != null && File(dir, "flow_head.onnx").isFile)
        val out = File("build/ming_npu").apply { mkdirs() }
        val env = OrtEnvironment.getEnvironment()
        val o = OrtSession.SessionOptions().apply { setIntraOpNumThreads(2) }
        val ref = env.createSession(File(dir, "flow_head.onnx").absolutePath, o)
        val py = File(dir, "npu/flow_head_f32.onnx").takeIf { it.isFile }?.let { env.createSession(it.absolutePath, o) }
        for (fp16 in listOf(false, true)) {
            val f = File(out, if (fp16) "flow_head_f16.onnx" else "flow_head_f32.onnx")
            val t0 = System.currentTimeMillis()
            val st = OnnxDequant.convert(File(dir!!, "flow_head.onnx"), f, fp16)
            println("fp16=$fp16 替换 ${st.replaced} 节点，${st.uniqueWeights} 份权重，${st.bytesOut shr 20} MB，${System.currentTimeMillis() - t0} ms")
            assertEquals(502, st.replaced); assertEquals(51, st.uniqueWeights)
            val s = env.createSession(f.absolutePath, o)
            val rng = java.util.Random(3)
            var minRef = 1e9; var minPy = 1e9
            repeat(3) {
                fun t(n: Int, scale: Float, vararg shape: Long) = OnnxTensor.createTensor(env, FloatBuffer.wrap(FloatArray(n) { rng.nextGaussian().toFloat() * scale }), shape)
                val ins = mapOf("noise" to t(64, 1f, 1, 1, 64), "cond" to t(896, 0.5f, 1, 1, 896), "latent_history" to t(64, 1f, 1, 1, 64),
                    "cfg_scale" to OnnxTensor.createTensor(env, FloatBuffer.wrap(floatArrayOf(2f)), longArrayOf()))
                fun run(x: OrtSession) = x.run(ins).use { r -> (r.get(0) as OnnxTensor).floatBuffer.let { b -> FloatArray(b.remaining()).also { b.get(it) } } }
                val a = run(ref); val c = run(s)
                minRef = minOf(minRef, snr(a, c))
                if (py != null) minPy = minOf(minPy, snr(run(py), c))
                ins.values.forEach { it.close() }
            }
            println("fp16=$fp16 与 4 位原图 SNR ≥ %.1f dB，与 Python 改写 SNR ≥ %.1f dB".format(minRef, minPy))
            assertTrue(minRef > 15)
            if (py != null) assertTrue(if (fp16) minPy > 40 else minPy > 90)
            s.close()
        }
    }

    private fun snr(a: FloatArray, b: FloatArray): Double {
        var s = 0.0; var e = 0.0
        for (i in a.indices) { s += a[i].toDouble() * a[i]; val d = a[i] - b[i]; e += d.toDouble() * d }
        return 10 * kotlin.math.log10(s / (e + 1e-30))
    }
}
