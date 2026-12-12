package com.jumpropeai.ai

import com.jumpropeai.ai.decoder.DecodedEvent
import com.jumpropeai.ai.decoder.IjrcSprintDecoder
import com.jumpropeai.ai.decoder.IjrcSprintSummaryV18
import com.jumpropeai.ai.decoder.ModeDecoder
import com.jumpropeai.ai.decoder.SessionConsensusGate
import com.jumpropeai.ai.decoder.SessionMode
import com.jumpropeai.ai.decoder.StandardSkipDecoder
import com.jumpropeai.ai.pose.ExecutionTier
import com.jumpropeai.ai.signal.FeatureFrame
import com.jumpropeai.ai.signal.KinematicSignalExtractor
import com.jumpropeai.ai.signal.PhysicalScaleCalibrator
import com.jumpropeai.ai.temporal.TemporalCore
import com.jumpropeai.ai.temporal.TemporalOutput
import com.jumpropeai.ai.trick.TrickClassifier
import com.jumpropeai.ai.trick.TrickPrediction

data class SessionEvent(
    val decoded: DecodedEvent,
    val trick: TrickPrediction?,
    val temporal: TemporalOutput,
    val mode: SessionMode,
    val tier: ExecutionTier
)

/**
 * AI Engine v18 — Unified Pure-Kotlin Multi-Instance Orchestrator.
 *
 * Shared by Live Camera (`JumpRopeViewModel`), Video Studio (`VideoJumpAnalyzer`), and 2-Player
 * Battle (`SplitBattleArenaEngine`). Native runtime exclusivity is enforced separately in
 * `NativeRuntimeGuard`, so multiple `AiEngineSession` instances can run concurrently in memory.
 */
class AiEngineSession(
    val tier: ExecutionTier,
    val mode: SessionMode,
    private val temporalCore: TemporalCore,
    private val studioSessionConsensusEnabled: Boolean = false
) : AutoCloseable {

    val signalExtractor = KinematicSignalExtractor()
    val scaleCalibrator = PhysicalScaleCalibrator()
    val trickClassifier = TrickClassifier()
    private val liveFeature = FeatureFrame(0L, FloatArray(FeatureFrame.NUM_CHANNELS),
        0f, 0f, 0f, false, false)

    val decoder: ModeDecoder = when (mode) {
        SessionMode.IJRU_SPEED_30S -> IjrcSprintDecoder(targetDurationMs = 30_000L, scaleCalibrator = scaleCalibrator)
        SessionMode.IJRU_ENDURANCE_180S -> IjrcSprintDecoder(targetDurationMs = 180_000L, scaleCalibrator = scaleCalibrator)
        else -> StandardSkipDecoder(scaleCalibrator = scaleCalibrator, batchSessionConsensusEnabled = studioSessionConsensusEnabled)
    }

    var totalEvents: Int = 0
        private set
    private var aggregatedIjrcSummary: IjrcSprintSummaryV18? = null

    fun reset() {
        signalExtractor.reset()
        scaleCalibrator.reset()
        trickClassifier.reset()
        temporalCore.reset()
        decoder.reset()
        totalEvents = 0
        aggregatedIjrcSummary = null
    }

    fun updateAmbientSnr(snrDb: Float) {
        (decoder as? IjrcSprintDecoder)?.updateAmbientSnr(snrDb)
    }

    fun lockCompetitionBuzzer(startMs: Long) {
        (decoder as? IjrcSprintDecoder)?.lockBuzzerStart(startMs)
    }

    fun ijrcSummaryOrNull(): IjrcSprintSummaryV18? =
        aggregatedIjrcSummary ?: (decoder as? IjrcSprintDecoder)?.snapshotSummary()

    /**
     * Live streaming entry point (`ExecutionTier.LIVE_REALTIME`).
     */
    fun processLiveFrame(
        poseFrame: PoseFrame,
        audioHpssWhipFlux: Float = 0f,
        audioLocalMadZ: Float = 0f,
        opticalKneeAnkleEnergy: Float = 0f,
        opticalSubFootRopeEnergy: Float = 0f,
        audioBurstsInFlight: Int = 0,
        visualRopePassesInFlight: Int = 0
    ): SessionEvent? {
        val feature = signalExtractor.extract(
            frame = poseFrame,
            audioHpssWhipFlux = audioHpssWhipFlux,
            audioLocalMadZ = audioLocalMadZ,
            opticalKneeAnkleEnergy = opticalKneeAnkleEnergy,
            opticalSubFootRopeEnergy = opticalSubFootRopeEnergy,
            outputFrame = liveFeature
        )
        trickClassifier.observeFrame(poseFrame, feature)
        val temporal = temporalCore.step(feature) ?: return null
        val decoded = decoder.processFrame(feature, temporal) ?: return null
        if (!decoded.isTrip) totalEvents++

        val trick = if (!decoded.isTrip && decoder !is IjrcSprintDecoder) {
            trickClassifier.classifyJump(
                jumpTimestampMs = decoded.timestampMs,
                jumpAmplitude = decoded.jumpAmplitude,
                flightMs = decoded.flightMs,
                audioBurstsInFlight = audioBurstsInFlight,
                visualRopePassesInFlight = visualRopePassesInFlight,
                temporal = temporal,
                hasWorld3D = feature.hasWorld3D
            )
        } else null

        return SessionEvent(decoded, trick, temporal, mode, tier)
    }

    /**
     * Video Studio batch entry point (`ExecutionTier.STUDIO_MAX_ACCURACY`).
     * Caller MUST close `StudioPoseProvider` BEFORE invoking this with `StudioOnnxTemporalCore`.
     */
    fun analyzeStudioSequence(
        poses: List<PoseFrame>,
        features: List<FeatureFrame>
    ): List<SessionEvent> {
        reset()
        require(poses.size == features.size) { "Studio pose/feature count mismatch" }
        for (i in features.indices) {
            require(poses[i].timestampMs == features[i].timestampMs) {
                "Studio pose/feature timestamp mismatch at frame $i"
            }
        }
        if (studioSessionConsensusEnabled) {
            val gate = SessionConsensusGate(features.size)
            gate.splitSessions(features, maxGapMs = SessionConsensusGate.DEFAULT_SESSION_SPLIT_GAP_MS)
            val events = ArrayList<SessionEvent>()
            var sumRight = 0
            var sumSteps = 0
            var sumTrips = 0
            var lastIjrcSnap: IjrcSprintSummaryV18? = null
            for (range in 0 until gate.sessionCount) {
                val start = gate.sessionStart(range)
                val end = gate.sessionEnd(range)
                if (end - start < 3) continue
                if (decoder !is IjrcSprintDecoder) decoder.reset()
                temporalCore.reset()
                trickClassifier.reset()
                events.addAll(analyzeStudioRange(poses.subList(start, end), features.subList(start, end)))
                (decoder as? IjrcSprintDecoder)?.snapshotSummary()?.let { snap ->
                    sumRight += snap.rightFootJudgeScore
                    sumSteps += snap.totalAlternatingSteps
                    sumTrips += snap.tripCount
                    lastIjrcSnap = snap
                }
            }
            lastIjrcSnap?.let { snap ->
                aggregatedIjrcSummary = snap.copy(
                    rightFootJudgeScore = sumRight,
                    totalAlternatingSteps = sumSteps,
                    tripCount = sumTrips
                )
            }
            totalEvents = events.count { !it.decoded.isTrip }
            return events
        }
        return analyzeStudioRange(poses, features)
    }

    private fun analyzeStudioRange(
        poses: List<PoseFrame>,
        features: List<FeatureFrame>
    ): List<SessionEvent> {
        val n = features.size
        if (n == 0) return emptyList()

        for (i in 0 until n) {
            trickClassifier.observeFrame(poses[i], features[i])
        }
        val temporals = temporalCore.analyzeSequence(features.subList(0, n))
        val decodedEvents = decoder.finalizeBatch(features.subList(0, n), temporals)

        val out = ArrayList<SessionEvent>(decodedEvents.size)
        for (ev in decodedEvents) {
            if (!ev.isTrip) totalEvents++
            // Locate nearest temporal frame for trick primitive logits
            val nearestIdx = findNearestIndex(features, ev.timestampMs)
            val temporal = temporals[nearestIdx]
            var audioBursts = 0
            var visualPasses = 0
            val halfWinMs = (ev.flightMs * 0.6f).toLong().coerceIn(80L, 350L)
            val loTs = ev.timestampMs - halfWinMs
            val hiTs = ev.timestampMs + halfWinMs
            var prevAudioHigh = false
            var prevOptHigh = false
            var idx = nearestIdx
            while (idx > 0 && features[idx - 1].timestampMs >= loTs) idx--
            while (idx < n && features[idx].timestampMs <= hiTs) {
                val ch = features[idx].channels
                val audioHigh = ch.size > 16 && ch[16].isFinite() && ch[16] >= 0.6f
                val optHigh = ch.size > 19 && ch[19].isFinite() && ch[19] >= 0.6f
                if (audioHigh && !prevAudioHigh) audioBursts++
                if (optHigh && !prevOptHigh) visualPasses++
                prevAudioHigh = audioHigh
                prevOptHigh = optHigh
                idx++
            }
            val trick = if (!ev.isTrip && decoder !is IjrcSprintDecoder) {
                trickClassifier.classifyJump(
                    jumpTimestampMs = ev.timestampMs,
                    jumpAmplitude = ev.jumpAmplitude,
                    flightMs = ev.flightMs,
                    audioBurstsInFlight = audioBursts,
                    visualRopePassesInFlight = visualPasses,
                    temporal = temporal,
                    hasWorld3D = features[nearestIdx].hasWorld3D
                )
            } else null
            out.add(SessionEvent(ev, trick, temporal, mode, tier))
        }
        return out
    }

    private fun findNearestIndex(features: List<FeatureFrame>, tsMs: Long): Int {
        var lo = 0
        var hi = features.size - 1
        while (lo < hi) {
            val mid = (lo + hi) ushr 1
            if (features[mid].timestampMs < tsMs) lo = mid + 1 else hi = mid
        }
        return lo.coerceIn(0, features.size - 1)
    }

    override fun close() {
        temporalCore.close()
    }
}
