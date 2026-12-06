package com.jumpropeai.audio

import com.jumpropeai.nativebridge.JumpvexNativeBridge
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin

class SubBandHpssAudioTest {

    private fun makeDirectFloatBuf(values: FloatArray): ByteBuffer {
        val buf = ByteBuffer.allocateDirect(values.size * 4).order(ByteOrder.LITTLE_ENDIAN)
        for (v in values) buf.putFloat(v)
        buf.rewind()
        return buf
    }

    private fun synthesizeHannBurst(
        pcm: FloatArray,
        sampleRate: Int,
        centerSec: Double,
        durationSec: Double,
        freqHz: Double,
        amplitude: Float
    ) {
        val halfSamples = ((durationSec * sampleRate) * 0.5).toInt().coerceAtLeast(1)
        val centerIdx = (centerSec * sampleRate).toInt()
        for (k in -halfSamples..halfSamples) {
            val idx = centerIdx + k
            if (idx in pcm.indices) {
                val u = (k + halfSamples).toDouble() / (2.0 * halfSamples)
                val env = 0.5 * (1.0 - cos(2.0 * PI * u))
                pcm[idx] += (amplitude * env * sin(2.0 * PI * freqHz * idx / sampleRate)).toFloat()
            }
        }
    }

    @Test
    fun nativeBridgeBatchAndRingRejectPureBassAndPureScreamAndAcceptCoincidentLag() {
        val n = 128
        val imp = FloatArray(n) { 0.02f }
        val who = FloatArray(n) { 0.01f }
        // Pure bass kick at frame 20 (no whoosh)
        imp[20] = 1.4f
        // Coincident rope whoosh at frame 50 + shoe landing 25ms (5 frames @ 200 Hz) later at frame 55
        who[50] = 1.1f
        imp[55] = 1.3f
        // Pure high-frequency scream at frame 100 (no bass impact)
        who[100] = 1.6f

        val impIn = makeDirectFloatBuf(imp)
        val whoIn = makeDirectFloatBuf(who)
        val outImp = ByteBuffer.allocateDirect(n * 4).order(ByteOrder.LITTLE_ENDIAN)
        val outWho = ByteBuffer.allocateDirect(n * 4).order(ByteOrder.LITTLE_ENDIAN)
        val outGated = ByteBuffer.allocateDirect(n * 4).order(ByteOrder.LITTLE_ENDIAN)

        val ok = JumpvexNativeBridge.hpssSubBandIsolateDirect(
            impactDirect = impIn,
            whooshDirect = whoIn,
            count = n,
            hpssWindow = 11,
            coincidenceWindow = 9,
            minImpactPerc = 0.02f,
            minWhooshPerc = 0.02f,
            outImpactPercDirect = outImp,
            outWhooshPercDirect = outWho,
            outGatedDirect = outGated
        )
        assertTrue("Expected hpssSubBandIsolateDirect to succeed", ok)
        assertEquals("Pure bass kick at frame 20 must be gated to 0", 0f, outGated.getFloat(20 * 4), 1e-6f)
        assertTrue("Coincident whoosh+impact at frame 50 must pass (> 0.5), got ${outGated.getFloat(50 * 4)}", outGated.getFloat(50 * 4) > 0.5f)
        assertEquals("Pure high scream at frame 100 must be gated to 0", 0f, outGated.getFloat(100 * 4), 1e-6f)

        // Causal streaming ring buffer check
        val stateBuf = ByteBuffer.allocateDirect(JumpvexNativeBridge.SUBBAND_STATE_BYTES).order(ByteOrder.LITTLE_ENDIAN)
        var peakAtFrame55 = 0f
        for (i in 0 until n) {
            assertTrue(
                JumpvexNativeBridge.hpssSubBandStepDirect(
                    stateDirect = stateBuf,
                    impactFlux = imp[i],
                    whooshFlux = who[i],
                    hpssWindow = 11,
                    coincidenceWindow = 9,
                    minImpactPerc = 0.02f,
                    minWhooshPerc = 0.02f
                )
            )
            val gated = stateBuf.getFloat(JumpvexNativeBridge.SUBBAND_STATE_OUT_GATED_OFFSET)
            if (i == 20 || i >= 95) {
                assertEquals("Non-coincident frame $i must yield 0 gated energy", 0f, gated, 1e-6f)
            }
            if (i == 55) {
                peakAtFrame55 = gated
                assertEquals(1f, stateBuf.getFloat(JumpvexNativeBridge.SUBBAND_STATE_OUT_COINCIDENT_OFFSET), 1e-6f)
            }
        }
        assertTrue("Streaming ring peak at frame 55 should exceed 0.5, got $peakAtFrame55", peakAtFrame55 > 0.5f)

        // Guard checks: non-direct, undersized, and aliased buffers must return false safely without throwing
        val heapBuf = ByteBuffer.allocate(n * 4).order(ByteOrder.LITTLE_ENDIAN)
        assertFalse(
            JumpvexNativeBridge.hpssSubBandIsolateDirect(
                heapBuf, whoIn, n, 11, 9, 0.02f, 0.02f, outImp, outWho, outGated
            )
        )
        assertFalse(
            JumpvexNativeBridge.hpssSubBandIsolateDirect(
                impIn, whoIn, n, 11, 9, 0.02f, 0.02f, impIn, outWho, outGated
            )
        )
        val tinyState = ByteBuffer.allocateDirect(16).order(ByteOrder.LITTLE_ENDIAN)
        assertFalse(JumpvexNativeBridge.hpssSubBandStepDirect(tinyState, 1f, 1f))
    }

    @Test
    fun stftAudioOnlyRejectsPureBassAndPureShoutsAndDetectsCoincidentJumps() {
        val sr = 16_000
        val engine = StftAudioEngine(sampleRate = sr)

        // 1. Pure 120 Hz bass kicks every 500 ms (6s) -> 0 coincident jumps
        val bassPcm = FloatArray(sr * 6)
        for (k in 1..10) {
            synthesizeHannBurst(bassPcm, sr, centerSec = k * 0.50, durationSec = 0.06, freqHz = 120.0, amplitude = 0.7f)
        }
        val bassFlux = engine.processOfflinePcm(bassPcm, sr, highRes200Hz = true)
        assertTrue("Pure bass must register bass flux", bassFlux.maxOf { it.bass } > 0.05f)
        assertEquals("Pure bass must yield 0 coincidentJumpEnergy", 0f, bassFlux.maxOf { it.coincidentJumpEnergy }, 1e-6f)

        engine.reset()
        var bassAudioOnlyCount = 0
        for (s in bassFlux) {
            if (engine.pushAndEvaluateAudioOnlyForTest(s) != null) bassAudioOnlyCount++
        }
        assertEquals("Audio-Only must report 0 jumps on pure EDM bass kicks", 0, bassAudioOnlyCount)

        // 2. Pure 4000 Hz shouts/claps every 500 ms (6s) -> 0 coincident jumps
        val shoutPcm = FloatArray(sr * 6)
        for (k in 1..10) {
            synthesizeHannBurst(shoutPcm, sr, centerSec = k * 0.50, durationSec = 0.035, freqHz = 4000.0, amplitude = 0.7f)
        }
        val shoutFlux = engine.processOfflinePcm(shoutPcm, sr, highRes200Hz = true)
        assertTrue("Pure shout must register whooshHigh flux", shoutFlux.maxOf { it.whooshHigh } > 0.005f)
        assertEquals("Pure shout must yield 0 coincidentJumpEnergy", 0f, shoutFlux.maxOf { it.coincidentJumpEnergy }, 1e-6f)

        engine.reset()
        var shoutAudioOnlyCount = 0
        for (s in shoutFlux) {
            if (engine.pushAndEvaluateAudioOnlyForTest(s) != null) shoutAudioOnlyCount++
        }
        assertEquals("Audio-Only must report 0 jumps on pure high-frequency shouts", 0, shoutAudioOnlyCount)

        // 3. Coincident 4000 Hz rope whoosh followed 20ms later by 120 Hz shoe impact -> coincidentJumpEnergy > 0
        val jumpPcm = FloatArray(sr * 4)
        for (k in 1..5) {
            val tWhip = k * 0.55
            synthesizeHannBurst(jumpPcm, sr, centerSec = tWhip, durationSec = 0.03, freqHz = 4000.0, amplitude = 0.7f)
            synthesizeHannBurst(jumpPcm, sr, centerSec = tWhip + 0.020, durationSec = 0.05, freqHz = 120.0, amplitude = 0.7f)
        }
        val jumpFlux = engine.processOfflinePcm(jumpPcm, sr, highRes200Hz = true)
        val peakCoincident = jumpFlux.maxOf { it.coincidentJumpEnergy }
        assertTrue("Coincident rope whoosh + shoe landing must produce non-zero coincidentJumpEnergy, got $peakCoincident", peakCoincident > 0.02f)

        // 4. NeuralAudioRopeIsolator 11-frame HPSS sub-band coincident isolator
        val iso = NeuralAudioRopeIsolator.isolateSubBandCoincidentSeries(jumpFlux)
        assertEquals(jumpFlux.size, iso.size)
        assertTrue("Expected coincident normalized peak > 0.5, got ${iso.maxOrNull()}", (iso.maxOrNull() ?: 0f) > 0.5f)
        val bassIso = NeuralAudioRopeIsolator.isolateSubBandCoincidentSeries(bassFlux)
        assertEquals("Sub-band isolator must strictly zero pure bass series", 0f, bassIso.maxOrNull() ?: 0f, 1e-6f)
    }
}
