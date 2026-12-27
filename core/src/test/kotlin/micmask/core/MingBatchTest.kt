package micmask.core

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File
import java.nio.FloatBuffer
import java.nio.LongBuffer
import java.util.Random

/** 批量 decode 图（MingBatchGraph）与官方 llm_prefill.onnx 对拍（需要模型，MING_DIR）。 */
class MingBatchTest {
    @Test fun batchGraphMatchesPrefill() {
        val dir = System.getenv("MING_DIR")?.let(::File)
        assumeTrue("未设 MING_DIR，跳过", dir != null && File(dir, "llm_prefill.onnx").isFile)
        val bytes = File(dir, "llm_decode.onnx").readBytes()
        val (r, i) = MingBatchGraph.patch(bytes)
        check(r == 96 && i == 3) { "改动数 $r/$i" }
        val f = MingBatchGraph.ensure(dir!!) ?: error("ensure 失败")
        val env = OrtEnvironment.getEnvironment()
        val n = 120; val rnd = Random(0)
        val x = FloatArray(n * 896) { (rnd.nextGaussian() * 0.05).toFloat() }
        fun run(file: File, withPast: Boolean): Pair<FloatArray, FloatArray> = OrtSession.SessionOptions().use { o ->
            o.setIntraOpNumThreads(2); o.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            env.createSession(file.absolutePath, o).use { s ->
                val feed = HashMap<String, OnnxTensor>()
                feed["inputs_embeds"] = OnnxTensor.createTensor(env, FloatBuffer.wrap(x), longArrayOf(1, n.toLong(), 896))
                feed["position_ids"] = OnnxTensor.createTensor(env, LongBuffer.wrap(LongArray(n) { it.toLong() }), longArrayOf(1, n.toLong()))
                feed["attention_mask"] = OnnxTensor.createTensor(env, FloatBuffer.wrap(FloatArray(n * n) { k -> if (k % n > k / n) -1e9f else 0f }), longArrayOf(1, 1, n.toLong(), n.toLong()))
                if (withPast) s.inputNames.filter { it.startsWith("past_") }.forEach { feed[it] = OnnxTensor.createTensor(env, FloatBuffer.wrap(FloatArray(0)), longArrayOf(1, 2, 0, 64)) }
                try {
                    s.run(feed).use { res ->
                        fun fl(t: OnnxTensor): FloatArray { val b = t.floatBuffer; return FloatArray(b.remaining()).also { b.get(it) } }
                        val h = fl(res.get(0) as OnnxTensor); fl(res.get(1) as OnnxTensor) to h.copyOfRange(h.size - 896, h.size)
                    }
                } finally { feed.values.forEach { it.close() } }
            }
        }
        val (stopB, hB) = run(f, true)
        val (stopP, hP) = run(File(dir, "llm_prefill.onnx"), false)
        var md = 0f; for (k in hB.indices) md = maxOf(md, kotlin.math.abs(hB[k] - hP[k]))
        println("BATCH stop batch=${stopB.toList()} prefill=${stopP.toList()} maxHiddenDiff=$md")
        check(md < 1e-3f) { "批量图与 llm_prefill 不一致：$md" }
    }
}
