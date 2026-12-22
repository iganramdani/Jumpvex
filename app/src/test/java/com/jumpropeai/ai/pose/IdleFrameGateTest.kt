package com.jumpropeai.ai.pose

import com.jumpropeai.audio.FluxSample
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class IdleFrameGateTest {

    private fun solidLuma(w: Int, h: Int, value: Int): ByteArray = ByteArray(w * h) { value.toByte() }

    @Test
    fun skipsStaticIdleFramesAfterInitialLockAndCooldownWithHeartbeat() {
        val gate = IdleFrameGate(hadAudio = true, enabled = true)
        val staticFrame = solidLuma(160, 120, 100)
        val silentAudio = emptyList<FluxSample>()

        // 0..466 ms: initial 500 ms lock keeps ACTIVE
        for (i in 0..14) {
            val d = gate.evaluate(i * 33L, staticFrame, 160, 120, silentAudio)
            assertEquals("Initial lock frame $i should be ACTIVE", GateDecision.ACTIVE, d)
        }
        // 500..1466 ms: 1000 ms post-roll cooldown from last trigger (~462 ms) keeps ACTIVE
        assertEquals(GateDecision.ACTIVE, gate.evaluate(1000L, staticFrame, 160, 120, silentAudio))
        // After cooldown expires (> 1462 ms): enters SKIP_IDLE
        assertEquals(GateDecision.SKIP_IDLE, gate.evaluate(1600L, staticFrame, 160, 120, silentAudio))
        assertEquals(GateDecision.SKIP_IDLE, gate.evaluate(1633L, staticFrame, 160, 120, silentAudio))
        // 1 Hz heartbeat fires once >= 1000 ms after lastHeartbeatMs (~1000 ms)
        assertEquals(GateDecision.HEARTBEAT, gate.evaluate(2100L, staticFrame, 160, 120, silentAudio))
        assertEquals(GateDecision.SKIP_IDLE, gate.evaluate(2133L, staticFrame, 160, 120, silentAudio))
        assertTrue(gate.totalSkipped >= 3)
    }

    @Test
    fun wakesImmediatelyOnSmallAthleteSingleBlockMotion() {
        val gate = IdleFrameGate(hadAudio = true, enabled = true)
        val base = solidLuma(160, 120, 80)
        // Drive through initial lock + cooldown into IDLE
        gate.evaluate(0L, base, 160, 120, emptyList())
        gate.evaluate(450L, base, 160, 120, emptyList())
        gate.evaluate(1000L, base, 160, 120, emptyList())
        assertEquals(GateDecision.SKIP_IDLE, gate.evaluate(1600L, base, 160, 120, emptyList()))

        // Perturb only a single 20x15 block (1/64th of image -> ~1.5% area, simulating distant athlete)
        val moved = base.copyOf()
        for (y in 0 until 15) {
            for (x in 0 until 20) {
                moved[y * 160 + x] = 105.toByte() // +25 luma diff in 1 block
            }
        }
        assertEquals(GateDecision.ACTIVE, gate.evaluate(1633L, moved, 160, 120, emptyList()))
        assertTrue(gate.lastBlockMaxDiff >= 20f)
    }

    @Test
    fun mutedVideoUsesLowerVisualWakeThreshold() {
        val gateMuted = IdleFrameGate(hadAudio = false, enabled = true)
        val base = solidLuma(160, 120, 80)
        gateMuted.evaluate(0L, base, 160, 120, emptyList())
        gateMuted.evaluate(450L, base, 160, 120, emptyList())
        gateMuted.evaluate(1000L, base, 160, 120, emptyList())
        assertEquals(GateDecision.SKIP_IDLE, gateMuted.evaluate(1600L, base, 160, 120, emptyList()))

        // Subtle +6 luma shift wakes muted video (threshold 5.0f) even though audio-backed threshold is 7.5f
        val subtle = solidLuma(160, 120, 86)
        assertEquals(GateDecision.ACTIVE, gateMuted.evaluate(1633L, subtle, 160, 120, emptyList()))
    }

    @Test
    fun audioFluxWakesEvenWhenFrameIsStatic() {
        val gate = IdleFrameGate(hadAudio = true, enabled = true)
        val base = solidLuma(160, 120, 80)
        val audio = listOf(
            FluxSample(timestampMs = 1700L, mid = 0.05f, high1 = 0.42f, high2 = 0.1f, wideHigh = 0.45f)
        )
        gate.evaluate(0L, base, 160, 120, audio)
        gate.evaluate(450L, base, 160, 120, audio)
        gate.evaluate(1000L, base, 160, 120, audio)
        assertEquals(GateDecision.SKIP_IDLE, gate.evaluate(1600L, base, 160, 120, audio))
        // Pure music on a completely static frame stays skipped; subtle >=2 luma motion + audio wakes
        assertEquals(GateDecision.SKIP_IDLE, gate.evaluate(1640L, base, 160, 120, audio))
        val subtleMotion = solidLuma(160, 120, 83)
        assertEquals(GateDecision.ACTIVE, gate.evaluate(1680L, subtleMotion, 160, 120, audio))
    }

    @Test
    fun studioVisualWakeOverrideAndCooldownProtectSubtleFreestyleMotion() {
        val gate = IdleFrameGate(
            hadAudio = true,
            enabled = true,
            initialLockMs = 0L,
            postRollCooldownMs = 2000L,
            visualWakeThresholdOverride = 4.5f
        )
        val base = solidLuma(180, 320, 90)
        assertEquals(GateDecision.ACTIVE, gate.evaluate(0L, base, 180, 320, emptyList()))
        // Within 2000 ms post-roll cooldown stays ACTIVE
        assertEquals(GateDecision.ACTIVE, gate.evaluate(1500L, base, 180, 320, emptyList()))
        // After cooldown expires -> SKIP_IDLE
        assertEquals(GateDecision.SKIP_IDLE, gate.evaluate(2100L, base, 180, 320, emptyList()))
        // Subtle +5 luma shift wakes under 4.5f override (would stay skipped under default 7.5f)
        val subtle = solidLuma(180, 320, 95)
        assertEquals(GateDecision.ACTIVE, gate.evaluate(2133L, subtle, 180, 320, emptyList()))
    }
}
