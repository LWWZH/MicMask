package com.taocrypt.micmask

import org.junit.Assert.assertEquals
import org.junit.Test

class WavBytesTest {
    @Test fun roundTrip16() {
        val pcm = FloatArray(1000) { kotlin.math.sin(it / 10.0).toFloat() * 0.5f }
        val (back, sr) = WavBytes.decode(WavBytes.encode16(pcm, 32000))
        assertEquals(32000, sr); assertEquals(pcm.size, back.size)
        for (i in pcm.indices) assertEquals(pcm[i], back[i], 1e-4f)
    }
}
