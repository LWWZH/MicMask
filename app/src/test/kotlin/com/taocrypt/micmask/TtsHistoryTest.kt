package com.taocrypt.micmask

import org.junit.Assert.assertEquals
import org.junit.Test

class TtsHistoryTest {
    private fun e(i: Int) = TtsHistory.Entry("id$i", i.toLong(), "t$i", TtsHub.GSV, "calm", i.toLong(), 1f, 15, 1f, 1.35f,
        TtsText.Cut.DEFAULT.id, 300, true, 1f, 1000, 500, "id$i.wav")

    @Test fun trimByCountDropsOldest() {
        val rows = (1..5).map { e(it) }.toMutableList()   // 新的在前：id1 最新
        val gone = TtsHistory.trim(rows, max = 3, maxBytes = Long.MAX_VALUE) { 10 }
        assertEquals(listOf("id1", "id2", "id3"), rows.map { it.id })
        assertEquals(listOf("id5", "id4"), gone.map { it.id })
    }

    @Test fun trimByBytesKeepsNewest() {
        val rows = (1..4).map { e(it) }.toMutableList()
        TtsHistory.trim(rows, max = 10, maxBytes = 250) { 100 }
        assertEquals(listOf("id1", "id2"), rows.map { it.id })
        // 单条超限也至少留最新一条
        val one = mutableListOf(e(1), e(2))
        TtsHistory.trim(one, max = 10, maxBytes = 50) { 100 }
        assertEquals(listOf("id1"), one.map { it.id })
    }
}
