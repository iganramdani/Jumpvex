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
import kotlin.math.sqrt

class WindFilterNoiseFloorTest {

    private fun rms(arr: FloatArray, start: Int, end: Int): Double {
        var sum = 0.0
        val count = (end - start).coerceAtLeast(1)
        for (i in start until end) {
            sum += arr[i].toDouble() * arr[i].toDouble()
        }
        return sqrt(sum / count)
    }

    private fun makeDirectBuffer(arr: FloatArray): ByteBuffer {
        val buf = ByteBuffer.allocateDirect(arr.size * 4).order(ByteOrder.LITTLE_ENDIAN)
        for (v in arr) buf.putFloat(v)
        buf.rewind()
        return buf
    }

    @Test
    fun highPass80HzAttenuates25HzWindRumbleAndPreserves120HzImpactAnd4kHzWhoosh() {
        val sr = 16_000
        val n = sr // 1.0 second
        val stateBuf = ByteBuffer.allocateDirect(JumpvexNativeBridge.WIND_HPF_STATE_BYTES)
            .order(ByteOrder.LITTLE_ENDIAN)

        // 1. 25 Hz outdoor wind rumble (must be attenuated > 18 dB -> RMS ratio < 0.12)
        val windIn = FloatArray(n) { i -> (0.8 * sin(2.0 * PI * 25.0 * i / sr)).toFloat() }
        val windBuf = makeDirectBuffer(windIn)
        assertTrue(
            JumpvexNativeBridge.highPassWindFilterDirect(
                pcmDirect = windBuf,
                stateDirect = stateBuf,
                count = n,
                sampleRate = sr.toFloat(),
                cutoffHz = JumpvexNativeBridge.WIND_HPF_DEFAULT_CUTOFF_HZ
            )
        )
        val windOut = FloatArray(n) { i -> windBuf.getFloat(i * 4) }
        val windRatio = rms(windOut, sr / 4, n) / rms(windIn, sr / 4, n)
        assertTrue("25 Hz wind rumble RMS ratio must be < 0.12, got $windRatio", windRatio < 0.12)

        // 2. 120 Hz shoe impact (must preserve > 85%)
        stateBuf.putFloat(0, 0f)
        stateBuf.putFloat(4, 0f)
        val impIn = FloatArray(n) { i -> (0.7 * sin(2.0 * PI * 120.0 * i / sr)).toFloat() }
        val impBuf = makeDirectBuffer(impIn)
        assertTrue(JumpvexNativeBridge.highPassWindFilterDirect(impBuf, stateBuf, n, sr.toFloat()))
        val impOut = FloatArray(n) { i -> impBuf.getFloat(i * 4) }
        val impRatio = rms(impOut, sr / 4, n) / rms(impIn, sr / 4, n)
        assertTrue("120 Hz shoe impact must preserve > 85% RMS, got $impRatio", impRatio > 0.85)

        // 3. 4000 Hz rope whoosh (must preserve > 98%)
        stateBuf.putFloat(0, 0f)
        stateBuf.putFloat(4, 0f)
        val whoIn = FloatArray(n) { i -> (0.7 * sin(2.0 * PI * 4000.0 * i / sr)).toFloat() }
        val whoBuf = makeDirectBuffer(whoIn)
        assertTrue(JumpvexNativeBridge.highPassWindFilterDirect(whoBuf, stateBuf, n, sr.toFloat()))
        val whoOut = FloatArray(n) { i -> whoBuf.getFloat(i * 4) }
        val whoRatio = rms(whoOut, sr / 4, n) / rms(whoIn, sr / 4, n)
        assertTrue("4000 Hz rope whoosh must preserve > 98% RMS, got $whoRatio", whoRatio > 0.98)
    }

    @Test
    fun adaptiveNoiseFloorRejectsWindGustsAfter2sIdleWhileDetectingCoincidentJump() {
        val sr = 16_000
        val engine = StftAudioEngine(sampleRate = sr)

        // Deterministic PRNG for turbulent wind noise across 0..4s + gusts during 2..4s
        val pcm = FloatArray(sr * 7)
        var seed = 1337L
        fun nextRand(): Float {
            seed = (seed * 1103515245L + 12345L) and 0x7FFFFFFFL
            return ((seed / 2147483647.0) * 2.0 - 1.0).toFloat()
        }
        for (i in pcm.indices) {
            val t = i.toDouble() / sr
            val wind25 = (0.45 * sin(2.0 * PI * 28.0 * t)).toFloat()
            val gustEnv = if (t in 2.2..3.6) (1.0 + 0.6 * sin(2.0 * PI * 2.5 * t)).toFloat() else 1.0f
            val turb = nextRand() * 0.018f * gustEnv
            pcm[i] = wind25 + turb
        }

        // Evaluate 0..4s wind + gusts -> 0 Audio-Only false jumps
        val windFlux = engine.processOfflinePcm(pcm.copyOfRange(0, sr * 4), sr, highRes200Hz = false)
        assertTrue(
            "Adaptive noise floor threshold must elevate above 0 under outdoor wind turbulence",
            engine.adaptiveNoiseFloorThreshold > 0.0f
        )
        var windFalseJumps = 0
        for (s in windFlux) {
            if (engine.pushAndEvaluateAudioOnlyForTest(s) != null) windFalseJumps++
        }
        assertEquals("Outdoor wind rumble + gusts must yield 0 false Audio-Only jumps", 0, windFalseJumps)

        // Now add crisp coincident 4 kHz rope whoosh + 120 Hz shoe impacts at t = 4.5s, 5.0s, 5.5s, 6.0s
        for (k in 0..3) {
            val tWhip = 4.5 + k * 0.50
            val halfW = (0.015 * sr).toInt()
            val cW = (tWhip * sr).toInt()
            for (d in -halfW..halfW) {
                val u = (d + halfW).toDouble() / (2.0 * halfW)
                val env = 0.5 * (1.0 - cos(2.0 * PI * u))
                pcm[cW + d] += (0.75 * env * sin(2.0 * PI * 4000.0 * (cW + d) / sr)).toFloat()
            }
            val halfI = (0.025 * sr).toInt()
            val cI = ((tWhip + 0.020) * sr).toInt()
            for (d in -halfI..halfI) {
                val u = (d + halfI).toDouble() / (2.0 * halfI)
                val env = 0.5 * (1.0 - cos(2.0 * PI * u))
                pcm[cI + d] += (0.75 * env * sin(2.0 * PI * 120.0 * (cI + d) / sr)).toFloat()
            }
        }
        val combinedFlux = engine.processOfflinePcm(pcm, sr, highRes200Hz = false)
        var detectedJumps = 0
        for (s in combinedFlux) {
            if (engine.pushAndEvaluateAudioOnlyForTest(s) != null) detectedJumps++
        }
        assertTrue("Real coincident jumps above outdoor wind floor must be detected (>= 2), got $detectedJumps", detectedJumps >= 2)
    }

    @Test
    fun nanAndInfSamplesNeverPoisonHighPassFilterState() {
        val stateBuf = ByteBuffer.allocateDirect(JumpvexNativeBridge.WIND_HPF_STATE_BYTES)
            .order(ByteOrder.LITTLE_ENDIAN)
        val pcm = floatArrayOf(0.1f, Float.NaN, Float.POSITIVE_INFINITY, -0.2f, 0.3f, 0.0f)
        val pcmBuf = makeDirectBuffer(pcm)
        assertTrue(JumpvexNativeBridge.highPassWindFilterDirect(pcmBuf, stateBuf, pcm.size, 16_000f))
        for (i in pcm.indices) {
            assertTrue("Sample $i must be finite", pcmBuf.getFloat(i * 4).isFinite())
        }
        assertTrue(stateBuf.getFloat(0).isFinite())
        assertTrue(stateBuf.getFloat(4).isFinite())
        val heapBuf = ByteBuffer.allocate(24).order(ByteOrder.LITTLE_ENDIAN)
        assertFalse(JumpvexNativeBridge.highPassWindFilterDirect(heapBuf, stateBuf, 6, 16_000f))
    }
}
