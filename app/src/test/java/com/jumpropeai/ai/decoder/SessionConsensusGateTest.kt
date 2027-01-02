package com.jumpropeai.ai.decoder

import com.jumpropeai.ai.signal.FeatureFrame
import com.jumpropeai.ai.temporal.TemporalOutput
import com.jumpropeai.nativebridge.JumpvexNativeBridge
import java.nio.ByteBuffer
import java.nio.ByteOrder
import org.junit.Assert.*
import org.junit.Test

class SessionConsensusGateTest {
    private fun frame(ts: Long, channels: FloatArray = FloatArray(20)): FeatureFrame =
        FeatureFrame(ts, channels, 100f, 100f, channels[15], false, true)

    private fun active(n: Int): List<FeatureFrame> = List(n) { i ->
        val c = FloatArray(20)
        val v = if (i % 2 == 0) .05f else -.05f
        c[0] = v * .6f; c[2] = v; c[3] = v; c[15] = .9f
        frame(i * 33L, c)
    }

    private fun bounce(): List<FeatureFrame> {
        val hip = floatArrayOf(0f, -.02f, -.05f, -.08f, -.09f, -.07f, -.04f, -.01f, 0f)
        val ankle = floatArrayOf(0f, -.03f, -.07f, -.11f, -.12f, -.09f, -.05f, -.01f, 0f)
        return List(9) { i ->
            val c = FloatArray(20); c[0] = hip[i]; c[2] = ankle[i]; c[3] = ankle[i]; c[15] = .9f
            frame(i * 33L, c)
        }
    }

    private fun ranges(gate: SessionConsensusGate): List<Pair<Int, Int>> =
        List(gate.sessionCount) { gate.sessionStart(it) to gate.sessionEnd(it) }

    @Test fun pythonGoldenVectorsMatchForBothGatesAndSessions() {
        val stream = javaClass.getResourceAsStream("/ai08/python_parity.tsv")!!
        var cases = 0
        stream.bufferedReader().useLines { lines -> lines.forEach { line ->
            if (!line.startsWith("#")) {
                val p = line.split('\t')
                val encoded = p.last()
                val channels = if (encoded.isEmpty()) emptyList() else encoded.split(';').map { row ->
                    row.split(',').map { it.toFloat() }.toFloatArray()
                }
                val gate = SessionConsensusGate(channels.size)
                if (p[0] == "peak") {
                    val frames = channels.mapIndexed { i, c -> frame(i * 33L, c) }
                    // The reference's standalone kinematic helper has no finite guard. Its
                    // only finite inputs are compared there; the Kotlin helper also fails closed.
                    val validKinematics = channels.all { c ->
                        c[0].isFinite() && c[2].isFinite() && c[3].isFinite() && c[15].isFinite()
                    }
                    if (validKinematics) {
                        assertEquals(p[1] + " kinematic", p[3].toBoolean(), gate.passesKinematicJumpGate(frames))
                    } else assertFalse(gate.passesKinematicJumpGate(frames))
                    assertEquals(p[1] + " consensus", p[4].toBoolean(), gate.passesPeakConsensusGate(frames, p[2].toDouble()))
                } else {
                    val ts = if (p[5].isEmpty()) emptyList() else p[5].split(',').map { it.toLong() }
                    val frames = channels.mapIndexed { i, c -> frame(ts[i], c) }
                    gate.splitSessions(frames, maxGapMs = p[2].toLong(), useFeatures = p[3].toBoolean())
                    val actual = ranges(gate).joinToString(",") { "${it.first}:${it.second}" }
                    assertEquals(p[1], p[4], actual)
                }
                cases++
            }
        } }
        assertEquals("Fixture case count guards accidental empty/truncated fixtures", 117, cases)
    }

    @Test fun bilateralOrSameFrameAudioMustSupportSingleAnkleBounce() {
        val f = bounce(); val gate = SessionConsensusGate(9)
        f.forEach { it.channels[3] = 0f }
        assertFalse(gate.passesPeakConsensusGate(f, .9))
        f[4].channels[16] = .6f; f[4].channels[17] = 1.5f
        assertTrue(gate.passesPeakConsensusGate(f, .9))
        f[4].channels[16] = 0f; f[3].channels[16] = 1f
        assertFalse(gate.passesPeakConsensusGate(f, .9))
        f.forEach { it.channels[3] = it.channels[2] }
        assertTrue(gate.passesPeakConsensusGate(f, .9))
        assertFalse(gate.passesPeakConsensusGate(f, .9, minModelScore = .95))
    }

    @Test fun wristActivityAntiShuffleGateRequiresCyclicWristOrAudio() {
        val f = bounce(); val gate = SessionConsensusGate(9)
        assertFalse(gate.passesPeakConsensusGate(f, .9, minWristActivity = .020))
        f[4].channels[10] = .030f
        assertTrue(gate.passesPeakConsensusGate(f, .9, minWristActivity = .020))
        f[4].channels[10] = Float.NaN
        assertFalse(gate.passesPeakConsensusGate(f, .9, minWristActivity = .020))
        f[4].channels[10] = 0f; f[4].channels[16] = .6f; f[4].channels[17] = 1.5f
        assertTrue(gate.passesPeakConsensusGate(f, .9, minWristActivity = .020))
    }

    @Test fun allGuardedChannelsRejectEveryNonFiniteValueAnywhereInWindow() {
        val gate = SessionConsensusGate(9)
        for (channel in intArrayOf(0, 2, 3, 15, 16, 17)) {
            for (invalid in floatArrayOf(Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY)) {
                for (index in 0..8) {
                    val f = bounce(); f[index].channels[channel] = invalid
                    assertFalse("channel=$channel index=$index", gate.passesPeakConsensusGate(f, .9))
                }
            }
        }
        assertFalse(gate.passesPeakConsensusGate(bounce(), Double.NaN))
        assertFalse(gate.passesPeakConsensusGate(bounce(), Double.POSITIVE_INFINITY))
    }

    @Test fun gapResetAndConfidenceDropoutBoundariesAreHalfOpen() {
        val f = active(35)
        for (i in 10 until 25) f[i].channels[15] = if (i == 12) Float.NaN else .05f
        val gate = SessionConsensusGate(35)
        gate.splitSessions(f)
        assertEquals(listOf(0 to 10, 25 to 35), ranges(gate))
        gate.splitSessions(emptyList())
        assertEquals(0, gate.sessionCount)
        val ts = longArrayOf(0,33,33,0,33)
        gate.splitSessions(ts.map { frame(it) }, useFeatures = false)
        assertEquals(listOf(0 to 2, 2 to 3, 3 to 5), ranges(gate))
        gate.splitSessions(listOf(frame(Long.MIN_VALUE), frame(Long.MAX_VALUE)), useFeatures = false)
        assertEquals(listOf(0 to 1, 1 to 2), ranges(gate))
    }

    @Test fun sustainedIdleRemovesWholeRunAndAudioPreventsRemoval() {
        val f = active(60)
        for (i in 15 until 45) { f[i].channels[0] = 0f; f[i].channels[2] = 0f; f[i].channels[3] = 0f }
        val gate = SessionConsensusGate(60)
        gate.splitSessions(f)
        assertEquals(listOf(0 to 15, 45 to 60), ranges(gate))
        for (i in 15 until 45) { f[i].channels[16] = .6f; f[i].channels[17] = 1.5f }
        gate.splitSessions(f)
        assertEquals(listOf(0 to 60), ranges(gate))
    }

    @Test fun configurableRunThresholdsAndGapEquality() {
        val f = active(8)
        f[2].channels[15] = .1f; f[3].channels[15] = .1f
        val gate = SessionConsensusGate(8)
        gate.splitSessions(f, minLowConfFrames = 2)
        assertEquals(listOf(0 to 2, 4 to 8), ranges(gate))
        val ts = longArrayOf(0,1000,2000,3001)
        gate.splitSessions(ts.map { frame(it) }, useFeatures = false)
        assertEquals(listOf(0 to 3, 3 to 4), ranges(gate))
    }

    @Test fun invalidConfigurationAndCapacityAreRejected() {
        val gate = SessionConsensusGate(2)
        for (operation in listOf<() -> Unit>(
            { gate.splitSessions(active(2), maxGapMs = 0) },
            { gate.splitSessions(active(2), minLowConfFrames = 0) },
            { gate.splitSessions(active(2), minIdleFrames = 0) },
            { gate.splitSessions(active(3)) },
            { gate.splitSessions(active(1), frameCount = 2) }
        )) {
            try { operation(); fail("Expected invalid configuration rejection") } catch (_: IllegalArgumentException) { }
        }
        assertFalse(gate.passesPeakConsensusGate(bounce(), .9, start = -1))
        assertFalse(gate.passesPeakConsensusGate(bounce(), .9, end = 10))
    }

    private fun outputs(f: List<FeatureFrame>): List<TemporalOutput> = f.mapIndexed { i, row ->
        TemporalOutput(row.timestampMs, if (i % 9 == 4) .9f else .1f, 0f, 0f, 1f, 0f,
            FloatArray(4), FloatArray(7), FloatArray(3))
    }

    @Test fun decoderPeakGoldenVectorsMatchPythonContract() {
        val cases = listOf(
            Triple(floatArrayOf(.1f, .8f, .8f, .1f, .1f, .9f, .1f), longArrayOf(0, 33, 66, 99, 132, 166, 199), intArrayOf(2, 5)),
            Triple(floatArrayOf(.1f, .9f, .1f, .8f, .1f, .7f, .1f), longArrayOf(0, 20, 40, 60, 80, 100, 120), intArrayOf(1)),
            Triple(floatArrayOf(.1f, .9f, .1f, .1f, .1f, .8f, .1f), longArrayOf(0, 20, 40, 60, 200, 220, 240), intArrayOf(1, 5)),
            Triple(floatArrayOf(.1f, .9f, .1f, .1f, .8f, .1f), longArrayOf(0, 20, 40, 40, 60, 80), intArrayOf(1, 4)),
            Triple(floatArrayOf(.1f, Float.NaN, .1f, .9f, .1f, Float.POSITIVE_INFINITY, .1f), longArrayOf(0, 33, 66, 99, 132, 165, 198), intArrayOf(3)),
            Triple(FloatArray(8) { .1f }, longArrayOf(0, 33, 66, 99, 132, 165, 198, 231), intArrayOf())
        )
        for ((scores, timestamps, expected) in cases) {
            assertArrayEquals(expected, StandardSkipDecoder.selectPeakIndices(scores, timestamps, .5f))
        }
        assertArrayEquals(intArrayOf(), StandardSkipDecoder.selectPeakIndices(
            floatArrayOf(.1f, .9f), longArrayOf(0, 33), .5f
        ))
        assertArrayEquals(intArrayOf(), StandardSkipDecoder.selectPeakIndices(
            floatArrayOf(.1f, .9f, .1f), longArrayOf(0, 33, 66), Float.NaN
        ))
    }

    @Test fun optInUsesConsensusWhileDefaultRetainsBaseline() {
        val f = bounce(); val t = outputs(f)
        // Negative-coordinate bounces pass Python consensus but have no positive calibrated baseline lift.
        assertTrue(StandardSkipDecoder().finalizeBatch(f, t).isEmpty())
        val experimental = StandardSkipDecoder(batchSessionConsensusEnabled = true)
        assertEquals(listOf(132L), experimental.finalizeBatch(f, t).map { it.timestampMs })
        assertEquals(listOf(132L), experimental.finalizeBatch(f, t).map { it.timestampMs })
    }

    @Test fun optInResetsRefractoryAtTimestampResetAndClipsWindowsAtGaps() {
        val f = bounce() + bounce()
        assertEquals(listOf(132L,132L), StandardSkipDecoder(batchSessionConsensusEnabled = true)
            .finalizeBatch(f, outputs(f)).map { it.timestampMs })
        val split = bounce().mapIndexed { i, row -> if (i >= 4) row.copy(timestampMs = row.timestampMs + 2000) else row }
        assertTrue(StandardSkipDecoder(batchSessionConsensusEnabled = true).finalizeBatch(split, outputs(split)).isEmpty())
    }

    @Test fun hardNegativeMotionFlagsSuppressConsensusPeaks() {
        for (trip in listOf(false, true)) {
            val f = bounce()
            if (trip) f[4].isTripJerkFlag = true else f[4].isWalkingStepFlag = true
            assertTrue(StandardSkipDecoder(batchSessionConsensusEnabled = true)
                .finalizeBatch(f, outputs(f)).isEmpty())
        }
    }

    @Test fun reusableGateLoopsDoNotAllocatePerFrameOrPeak() {
        // Android compile stubs omit JDK management APIs; reflection keeps this JVM-only.
        val bean = Class.forName("java.lang.management.ManagementFactory")
            .getMethod("getThreadMXBean").invoke(null)
        val api = Class.forName("com.sun.management.ThreadMXBean")
        org.junit.Assume.assumeTrue(api.getMethod("isThreadAllocatedMemorySupported").invoke(bean) as Boolean)
        api.getMethod("setThreadAllocatedMemoryEnabled", java.lang.Boolean.TYPE).invoke(bean, true)
        val allocatedBytes = api.getMethod("getThreadAllocatedBytes", java.lang.Long.TYPE)
        val gate = SessionConsensusGate(60)
        val sessions = active(60)
        val peak = bounce()
        var accepted = 0
        repeat(20_000) {
            gate.splitSessions(sessions)
            if (gate.passesPeakConsensusGate(peak, .9)) accepted++
        }
        val thread = Thread.currentThread().id
        val before = allocatedBytes.invoke(bean, thread) as Long
        repeat(2_000) {
            gate.splitSessions(sessions)
            if (gate.passesPeakConsensusGate(peak, .9)) accepted++
        }
        val allocated = (allocatedBytes.invoke(bean, thread) as Long) - before
        assertEquals(22_000, accepted)
        // Permit only fixed JVM measurement overhead, not even one boxed primitive per call.
        assertTrue("Gate loops allocated $allocated bytes", allocated < 1024L)
    }


    @Test fun decodeOfflineSequenceZeroLiftDisablesFloorForPureFreestyle() {
        val n = 90
        val features = List(n) { i ->
            val ch = FloatArray(FeatureFrame.NUM_CHANNELS)
            ch[0] = 0.002f // ~1.75 mm vertical lift (below legacy 5.0 mm floor)
            ch[15] = 0.90f
            FeatureFrame(
                timestampMs = i * 33L,
                channels = ch,
                torsoScalePx = 100f,
                legScalePx = 100f,
                meanDistalConf = 0.90f,
                hasWorld3D = false,
                isFrontFacing = true
            )
        }
        val peakIndices = setOf(10, 22, 34, 46, 58, 70)
        val temporals = List(n) { i ->
            val pJump = when {
                i in peakIndices -> 0.90f
                (i - 1) in peakIndices || (i + 1) in peakIndices -> 0.40f
                else -> 0.05f
            }
            TemporalOutput(timestampMs = i * 33L, pJump = pJump, pLeftStep = 0f, pRightStep = 0f, pActive = 0.95f, pTrip = 0f, armLogits = FloatArray(4), legLogits = FloatArray(7), ropeMultLogits = FloatArray(3), isDegradedFallback = false)
        }
        val decoder = StandardSkipDecoder()
        val zeroLiftEvents = decoder.decodeOfflineSequence(
            features = features,
            temporals = temporals,
            scoreThreshold = 0.65f,
            activeWeight = 0.65f,
            minRefractoryMs = 100L,
            minKinematicLift = 0.0f,
            minHipLift = 0.0f,
            minDistalConf = 0.30f
        )
        assertEquals(6, zeroLiftEvents.count { !it.isTrip })

        val nonzeroLiftEvents = decoder.decodeOfflineSequence(
            features = features,
            temporals = temporals,
            scoreThreshold = 0.65f,
            activeWeight = 0.65f,
            minRefractoryMs = 100L,
            minKinematicLift = 0.012f,
            minHipLift = 0.012f,
            minDistalConf = 0.30f
        )
        assertEquals(0, nonzeroLiftEvents.count { !it.isTrip })
    }

    @Test fun decodeOfflineSequencePureFreestyleIgnoresHeuristicTripAndWalkFlags() {
        val n = 90
        val peakIndices = setOf(10, 22, 34, 46, 58, 70)
        val features = List(n) { i ->
            val ch = FloatArray(FeatureFrame.NUM_CHANNELS)
            ch[0] = 0.05f
            ch[15] = 0.90f
            FeatureFrame(
                timestampMs = i * 33L,
                channels = ch,
                torsoScalePx = 100f,
                legScalePx = 100f,
                meanDistalConf = 0.90f,
                hasWorld3D = false,
                isFrontFacing = true,
                isTripJerkFlag = (i == 22 || i == 46),
                isWalkingStepFlag = (i == 34 || i == 58)
            )
        }
        val temporals = List(n) { i ->
            val pJump = when {
                i in peakIndices -> 0.90f
                (i - 1) in peakIndices || (i + 1) in peakIndices -> 0.40f
                else -> 0.05f
            }
            TemporalOutput(timestampMs = i * 33L, pJump = pJump, pLeftStep = 0f, pRightStep = 0f, pActive = 0.95f, pTrip = 0f, armLogits = FloatArray(4), legLogits = FloatArray(7), ropeMultLogits = FloatArray(3), isDegradedFallback = false)
        }
        val decoder = StandardSkipDecoder()
        val freestyleEvents = decoder.decodeOfflineSequence(
            features = features,
            temporals = temporals,
            scoreThreshold = 0.65f,
            activeWeight = 0.65f,
            minRefractoryMs = 100L,
            minKinematicLift = 0.0f,
            minHipLift = 0.0f,
            minDistalConf = 0.30f
        )
        assertEquals(6, freestyleEvents.count { !it.isTrip })
        assertEquals(0, freestyleEvents.count { it.isTrip })

        val neuralTripTemporals = temporals.mapIndexed { i, t ->
            if (i == 46) t.copy(pTrip = 0.85f) else t
        }
        val withNeuralTrip = decoder.decodeOfflineSequence(
            features = features,
            temporals = neuralTripTemporals,
            scoreThreshold = 0.65f,
            activeWeight = 0.65f,
            minRefractoryMs = 100L,
            minKinematicLift = 0.0f,
            minHipLift = 0.0f,
            minDistalConf = 0.30f
        )
        assertEquals(5, withNeuralTrip.count { !it.isTrip })
        assertEquals(1, withNeuralTrip.count { it.isTrip })
    }

    @Test fun prominenceRejectsNanAndOverflowCapacityGuard() {
        val f = bounce()
        f[3].channels[0] = Float.NaN
        assertEquals(0.0, SessionConsensusGate.prominence(f, 0, f.size, 0), 1e-12)

        val buf = ByteBuffer.allocateDirect(5 * JumpvexNativeBridge.CONSENSUS_FEAT8_STRIDE * 4)
            .order(ByteOrder.LITTLE_ENDIAN)
        val vals = floatArrayOf(0f, 1f, Float.NaN, 0f, 0f)
        for (i in vals.indices) {
            buf.putFloat(i * JumpvexNativeBridge.CONSENSUS_FEAT8_STRIDE * 4, vals[i])
        }
        assertEquals(0.0, JumpvexNativeBridge.consensusProminenceDirect(buf, 0, 5, 0), 1e-12)
        // Guard against 32-bit Int overflow at end = 67_108_864 (67_108_864 * 8 * 4 wraps to -2147483648)
        assertEquals(0.0, JumpvexNativeBridge.consensusProminenceDirect(buf, 0, 67_108_864, 0), 1e-12)
    }

    @Test fun onlineProcessFrameDelegatesToSsoTAndResetsCleanly() {
        val decoder = StandardSkipDecoder()
        fun mkFrame(tsMs: Long, hipLift: Float, audioZ: Float = 0f, trip: Boolean = false): FeatureFrame {
            val ch = FloatArray(FeatureFrame.NUM_CHANNELS)
            ch[0] = hipLift
            ch[2] = hipLift
            ch[3] = hipLift
            ch[15] = 0.9f
            ch[17] = audioZ
            val f = FeatureFrame(tsMs, ch, 100f, 100f, 0.9f, false, true)
            f.isTripJerkFlag = trip
            return f
        }
        fun mkTemp(tsMs: Long, pJump: Float, pActive: Float = 0.95f, pTrip: Float = 0f): TemporalOutput =
            TemporalOutput(tsMs, pJump, 0f, 0f, pActive, pTrip, FloatArray(4), FloatArray(7), FloatArray(3))

        // Rising then falling peak with sufficient lift emits jump (isRightFoot=true)
        assertNull(decoder.processFrame(mkFrame(0L, 0.02f), mkTemp(0L, 0.20f)))
        assertNull(decoder.processFrame(mkFrame(33L, 0.12f, audioZ = 2.0f), mkTemp(33L, 0.90f)))
        val jumpEv = decoder.processFrame(mkFrame(66L, 0.02f, audioZ = 2.0f), mkTemp(66L, 0.25f))
        assertNotNull(jumpEv)
        assertFalse(jumpEv!!.isTrip)
        assertTrue(jumpEv.isRightFoot)
        assertEquals(StepSource.FUSED, jumpEv.source)

        // Reset clears 96B state so an identical sequence at ts=0 reproduces the exact jump
        decoder.reset()
        assertNull(decoder.processFrame(mkFrame(0L, 0.02f), mkTemp(0L, 0.20f)))
        assertNull(decoder.processFrame(mkFrame(33L, 0.12f, audioZ = 2.0f), mkTemp(33L, 0.90f)))
        val jumpEv2 = decoder.processFrame(mkFrame(66L, 0.02f, audioZ = 2.0f), mkTemp(66L, 0.25f))
        assertNotNull(jumpEv2)
        assertEquals(jumpEv.timestampMs, jumpEv2!!.timestampMs)

        // Trip flag emits trip event with isRightFoot=false
        val tripEv = decoder.processFrame(mkFrame(100L, 0.01f, trip = true), mkTemp(100L, 0.10f, pTrip = 0.90f))
        assertNotNull(tripEv)
        assertTrue(tripEv!!.isTrip)
        assertFalse(tripEv.isRightFoot)
    }
}
