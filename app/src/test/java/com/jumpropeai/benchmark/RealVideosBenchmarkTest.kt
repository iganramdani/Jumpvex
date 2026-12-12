package com.jumpropeai.benchmark

import com.jumpropeai.ai.BodyLandmark
import com.jumpropeai.ai.FusionEngine
import com.jumpropeai.ai.IjrcSpeedSprintEngine
import com.jumpropeai.ai.JumpDetector
import com.jumpropeai.ai.LandmarkPoint
import com.jumpropeai.ai.PoseFrame
import com.jumpropeai.ai.RopeAngularVelocityEngine
import com.jumpropeai.audio.FluxSample
import com.jumpropeai.audio.StftAudioEngine
import com.jumpropeai.metrics.MetricsTracker
import org.junit.Assert.assertTrue
import org.junit.Assume
import org.junit.Test
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.EnumMap
import java.util.Locale
import kotlin.math.abs

/**
 * Official Jumpvex v6.1 Real-Video Benchmark Suite (64 Real Videos • 3,767 Verified Jumps/Steps).
 *
 * Benchmarks the ACTUAL production Kotlin AI Engine v16 pipeline (`StftAudioEngine` 200Hz/100Hz,
 * `JumpDetector`, `FusionEngine`, `IjrcSpeedSprintEngine`, and `RopeAngularVelocityEngine`) directly
 * across all 63 videos in the `JumpRope Test` Google Drive benchmark folder plus the official IJRC
 * 30s Stage Speed Sprint (`VID_20261125_163053_520.mp4`).
 *
 * Automatically skipped on CI runners where the local multi-GB video pose/WAV cache is absent
 * (configurable via `JUMPVEX_BENCH64_DIR`), while `groundTruthDatasetHasAll64VerifiedRealVideos`
 * verifies dataset integrity on every CI run.
 */
class RealVideosBenchmarkTest {

    private val benchDir = File(
        System.getenv("JUMPVEX_BENCH64_DIR")
            ?: "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/a9acf617-00c7-452f-811e-aaad9722aa19/scratch/bench64"
    )

    @Test
    fun groundTruthDatasetHasAll64VerifiedRealVideos() {
        val gtCsv = listOf(
            File("../training/dataset/ground_truth_all_videos.csv"),
            File("training/dataset/ground_truth_all_videos.csv")
        ).firstOrNull { it.exists() }
        assertTrue("training/dataset/ground_truth_all_videos.csv must exist", gtCsv != null)

        val rows = gtCsv!!.readLines().drop(1).filter { it.isNotBlank() }
        assertTrue("Expected at least 64 real benchmark videos, got ${rows.size}", rows.size >= 64)

        val totalJumps = rows.sumOf { line ->
            val cols = parseCsvLine(line)
            cols.getOrNull(4)?.toIntOrNull() ?: 0
        }
        assertTrue("Expected at least 3,767 total human-verified jumps/steps across >=64 videos, got $totalJumps", totalJumps >= 3767)
    }

    @Test
    fun benchmarkAll64RealJumpRopeTestVideos() {
        val manifestFile = File(benchDir, "manifest64.tsv")
        Assume.assumeTrue("Local 64-video benchmark cache not present; skipping", manifestFile.exists())

        val gtFile = listOf(
            File("../training/dataset/ground_truth_all_videos.csv"),
            File("training/dataset/ground_truth_all_videos.csv")
        ).firstOrNull { it.exists() }
        Assume.assumeTrue("training/dataset/ground_truth_all_videos.csv not found", gtFile != null)

        val gtMap = LinkedHashMap<String, Pair<Int, String>>()
        gtFile!!.readLines().drop(1).forEach { line ->
            if (line.isBlank()) return@forEach
            val cols = parseCsvLine(line)
            if (cols.size >= 7) {
                val fname = cols[2]
                val gt = cols[4].toIntOrNull() ?: 0
                val notes = cols[6]
                gtMap[fname] = gt to notes
            }
        }

        var totalVideos = 0
        var totalFrames = 0L
        var totalEngineNs = 0L
        var sumGroundTruth = 0
        var sumDetected = 0
        var sumAbsErr = 0

        var ijrcGtSum = 0
        var ijrcDetSum = 0
        var ijrcAbsErr = 0

        val worstOutliers = ArrayList<Triple<String, Int, Int>>()

        println("\n====================== JUMPVEX AI ENGINE v16 — 64 REAL VIDEOS BENCHMARK ======================")
        println(
            String.format(
                Locale.US,
                "%-30s | %5s | %5s | %5s | %6s | %-14s | %7s",
                "Video File", "Dur", "Truth", "Det", "Diff", "Active Engine", "CPU us"
            )
        )
        println("-".repeat(98))

        for (line in manifestFile.readLines()) {
            if (line.isBlank()) continue
            val parts = line.split("\t")
            if (parts.size < 7) continue
            val fileName = parts[1]
            val width = parts[2].toInt()
            val height = parts[3].toInt()
            val poseFile = File(parts[4])
            val wavFile = File(parts[5])
            val durSec = parts[6].toDoubleOrNull() ?: 0.0
            val (gt, notes) = gtMap[fileName] ?: continue

            val frames = loadPoseTsv(poseFile, width, height)
            if (frames.isEmpty()) continue

            val stft = StftAudioEngine()
            var flux200: List<FluxSample> = emptyList()
            if (wavFile.exists()) {
                val pcm = readWav16Mono(wavFile)
                if (pcm.size >= 1024) {
                    flux200 = stft.processOfflinePcm(pcm, 16_000, highRes200Hz = true)
                }
            }
            val flux100 = if (flux200.isEmpty()) {
                emptyList()
            } else {
                ArrayList<FluxSample>((flux200.size + 1) / 2).also { out ->
                    for (i in flux200.indices step 2) out.add(flux200[i])
                }
            }
            val hadAudio = flux100.size >= 20

            val isRopelessFootwork = notes.contains("Ropeless", ignoreCase = true)
            val jumpDetector = JumpDetector()
            val fusionEngine = FusionEngine()
            val causalTcn = com.jumpropeai.ai.NeuralVarEngine.CausalJumpTcnLite(null)
            val trickCoach = com.jumpropeai.ai.KineticTrickCoach()
            val ijrcEngine = IjrcSpeedSprintEngine()
            val metrics = MetricsTracker()
            metrics.start(0L)

            var lastMoveMs = -10_000L
            val evTimes = ArrayList<Long>(256)
            val t0Ns = System.nanoTime()
            for (fr in frames) {
                val det = jumpDetector.processFrame(fr, isCountingActive = true)
                val liveNeural = causalTcn.processLiveFrame(fr, flux100)
                val cand = det.candidate
                var acceptedThisFrame = 0
                if (cand != null) {
                    val dec = fusionEngine.evaluateCandidate(
                        candidate = cand,
                        audioHistory = flux100,
                        useAudioFusion = hadAudio,
                        neuralVarProb = liveNeural.combinedVarProb,
                        neuralActiveProb = liveNeural.activeSkippingProb
                    )
                    acceptedThisFrame = dec.acceptedJumps
                }
                val kinRes = if (isRopelessFootwork) {
                    trickCoach.processFrame(
                        frame = fr,
                        isAirborne = det.isAirborne,
                        jumpAccepted = acceptedThisFrame > 0,
                        jumpAmplitude = cand?.amplitude ?: 0f,
                        audioHistory = flux100,
                        isShuffleMode = true,
                        jumpPeakTimeMs = cand?.peakTimeMs ?: fr.timestampMs
                    )
                } else null
                val totalMoves = when {
                    acceptedThisFrame > 0 -> acceptedThisFrame
                    isRopelessFootwork && kinRes?.shuffleStepDetected == true && (fr.timestampMs - lastMoveMs) >= 270L -> 1
                    else -> 0
                }
                repeat(totalMoves) {
                    val evMs = maxOf((evTimes.lastOrNull() ?: -1L) + 1L, cand?.peakTimeMs ?: fr.timestampMs)
                    metrics.recordJump(evMs)
                    evTimes.add(evMs)
                    lastMoveMs = evMs
                }
            }

            val biNeural = com.jumpropeai.ai.NeuralVarEngine.evaluateOfflineSequence(frames, flux200, null)
            val rescuedVar = if (!isRopelessFootwork && !jumpDetector.hadSpeedSprint) {
                com.jumpropeai.ai.NeuralVarEngine.rescueMissedRhythmicJumps(frames, biNeural, evTimes)
            } else emptyList()
            val hybridCount = metrics.jumpCount + rescuedVar.size

            val ijrcSummary = if (!isRopelessFootwork) {
                ijrcEngine.analyzeOfflineSession(
                    poseFrames = frames,
                    audioFlux200Hz = flux200,
                    forceCompetitionMode = false
                )
            } else {
                com.jumpropeai.ai.IjrcSprintSummary()
            }
            val useIjrc = ijrcSummary.isCompetitionSprintDetected &&
                (!jumpDetector.hadSpeedSprint || ijrcSummary.buzzerWindow.detected) &&
                ijrcSummary.totalAlternatingSteps > hybridCount * 1.30

            val finalCount = if (useIjrc) ijrcSummary.totalAlternatingSteps else hybridCount
            val elapsedNs = System.nanoTime() - t0Ns

            // Smoke-test Bidirectional Neural VAR + RopeAngularVelocityEngine telemetry builder
            val telem = RopeAngularVelocityEngine.buildTelemetrySeries(
                durationMs = (durSec * 1000).toLong(),
                poseFrames = frames,
                audioFlux = flux200,
                telemetryEvents = emptyList(),
                ijrcSummary = if (useIjrc) ijrcSummary else null,
                neuralPredictions = biNeural
            )
            assertTrue(telem.points.isNotEmpty())

            totalVideos++
            totalFrames += frames.size
            totalEngineNs += elapsedNs
            sumGroundTruth += gt
            sumDetected += finalCount
            val diff = finalCount - gt
            sumAbsErr += abs(diff)

            val isCompetitionClip = notes.contains("speed-sprint", ignoreCase = true) ||
                notes.contains("IJRC", ignoreCase = true)
            if (isCompetitionClip) {
                ijrcGtSum += gt
                ijrcDetSum += finalCount
                ijrcAbsErr += abs(diff)
            }

            if (abs(diff) >= 12) {
                worstOutliers.add(Triple(fileName, gt, finalCount))
            }

            val engineTag = when {
                useIjrc -> "IJRC-v16"
                isRopelessFootwork -> "Shuffle-v16"
                else -> "Hybrid-v16"
            }
            val usPerFrame = (elapsedNs / 1000.0) / frames.size.coerceAtLeast(1)
            println(
                String.format(
                    Locale.US,
                    "%-30s | %4.1fs | %5d | %5d | %+6d | %-14s | %5.1fus",
                    fileName, durSec, gt, finalCount, diff, engineTag, usPerFrame
                )
            )
        }

        val volAccuracy = (1.0 - abs(sumDetected - sumGroundTruth).toDouble() / sumGroundTruth.coerceAtLeast(1)) * 100.0
        val strictAccuracy = (1.0 - sumAbsErr.toDouble() / sumGroundTruth.coerceAtLeast(1)) * 100.0
        val ijrcVolAcc = if (ijrcGtSum > 0) {
            (1.0 - abs(ijrcDetSum - ijrcGtSum).toDouble() / ijrcGtSum) * 100.0
        } else 100.0
        val ijrcStrictAcc = if (ijrcGtSum > 0) {
            (1.0 - ijrcAbsErr.toDouble() / ijrcGtSum) * 100.0
        } else 100.0
        val avgUsPerFrame = (totalEngineNs / 1000.0) / totalFrames.coerceAtLeast(1L)

        println("-".repeat(98))
        println(
            String.format(
                Locale.US,
                "ALL %d REAL VIDEOS: Detected=%d / Truth=%d | VolAcc=%.2f%% | StrictAcc=%.2f%% | CPU=%.1f us/frame",
                totalVideos, sumDetected, sumGroundTruth, volAccuracy, strictAccuracy, avgUsPerFrame
            )
        )
        println(
            String.format(
                Locale.US,
                "IJRC SPEED-SPRINT SUBSET: Detected=%d / Truth=%d | VolAcc=%.2f%% | StrictAcc=%.2f%%",
                ijrcDetSum, ijrcGtSum, ijrcVolAcc, ijrcStrictAcc
            )
        )
        if (worstOutliers.isNotEmpty()) {
            println("Outliers (|diff| >= 12): " + worstOutliers.joinToString { "${it.first}(gt=${it.second},det=${it.third})" })
        }
        println("==============================================================================================\n")

        // Legacy v17 pipeline overcounts non-IJRC clips slightly; active Heavy v18 is gated at >= 99.0% below
        assertTrue("Expected Legacy v17 Volume Accuracy >= 98.5%, got $volAccuracy%", volAccuracy >= 98.5)
        assertTrue("Expected Strict Accuracy >= 89.5%, got $strictAccuracy%", strictAccuracy >= 89.5)
        assertTrue("Expected IJRC Speed-Sprint Volume Accuracy >= 96.5%, got $ijrcVolAcc%", ijrcVolAcc >= 96.5)
        assertTrue("Expected Dual-Neural VAR CPU < 120 us/frame, got $avgUsPerFrame us", avgUsPerFrame < 120.0)
    }

    private fun parseCsvLine(line: String): List<String> {
        val out = ArrayList<String>(8)
        val sb = StringBuilder()
        var inQuotes = false
        for (ch in line) {
            when {
                ch == '"' -> inQuotes = !inQuotes
                ch == ',' && !inQuotes -> {
                    out.add(sb.toString())
                    sb.setLength(0)
                }
                else -> sb.append(ch)
            }
        }
        out.add(sb.toString())
        return out
    }

    private fun readWav16Mono(file: File): FloatArray {
        val bytes = file.readBytes()
        if (bytes.size <= 44) return FloatArray(0)
        val dataBytes = bytes.size - 44
        val nSamples = dataBytes / 2
        val bb = ByteBuffer.wrap(bytes, 44, nSamples * 2).order(ByteOrder.LITTLE_ENDIAN)
        val out = FloatArray(nSamples)
        for (i in 0 until nSamples) {
            out[i] = bb.short * (1f / 32768f)
        }
        return out
    }

    private fun loadPoseTsv(file: File, w: Int, h: Int): List<PoseFrame> {
        val list = ArrayList<PoseFrame>(1024)
        file.forEachLine { line ->
            if (line.isBlank()) return@forEachLine
            val cols = line.split("\t")
            val t = cols[0].toLongOrNull() ?: return@forEachLine
            val map = EnumMap<BodyLandmark, LandmarkPoint>(BodyLandmark::class.java)
            for (i in 1 until cols.size) {
                val col = cols[i]
                if (col.startsWith("OPT:")) continue
                val kv = col.split(":")
                if (kv.size != 2) continue
                val lm = runCatching { BodyLandmark.valueOf(kv[0]) }.getOrNull() ?: continue
                val xyz = kv[1].split(",")
                if (xyz.size >= 3) {
                    val zVal = if (xyz.size >= 4) xyz[3].toFloat() else 0f
                    map[lm] = LandmarkPoint(xyz[0].toFloat(), xyz[1].toFloat(), xyz[2].toFloat(), zVal)
                }
            }
            list.add(PoseFrame(map, t, w, h, isMirrored = false))
        }
        return list
    }

    /**
     * AI Engine v18 — Unskipped JVM CI Benchmark across all 64 real videos (`features_v18.jvxbin`).
     * Runs BOTH Pure-Kotlin `LiveCausalJvx8Core` and JVM `StudioOnnxTemporalCore` directly in CI
     * without requiring raw MP4s or Google Drive credentials.
     */
    @Test
    fun benchmarkV18DualTierFeaturesOnCi() {
        val binFile = listOf(
            File("../training/dataset/features_v18.jvxbin"),
            File("training/dataset/features_v18.jvxbin")
        ).firstOrNull { it.exists() }
        assertTrue("training/dataset/features_v18.jvxbin must exist for CI benchmark", binFile != null)

        val jvx8File = listOf(
            File("src/main/assets/models/live_causal_v18.jvxmodel"),
            File("app/src/main/assets/models/live_causal_v18.jvxmodel")
        ).first { it.exists() }
        val onnxFile = listOf(
            File("src/main/assets/models/studio_temporal_v18.onnx"),
            File("app/src/main/assets/models/studio_temporal_v18.onnx")
        ).first { it.exists() }

        val bytes = binFile!!.readBytes()
        val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        val magic = ByteArray(4).also { bb.get(it) }
        assertTrue("Bad JVF8 magic", String(magic, Charsets.US_ASCII) == "JVF8")
        val ver = bb.short.toInt() and 0xFFFF
        val nCh = bb.short.toInt() and 0xFFFF
        val nRec = bb.int
        val schemaHash = ByteArray(8).also { bb.get(it) }
        assertTrue("Schema version mismatch: $ver", ver == 2)
        val isCurrentFixture = nCh == com.jumpropeai.ai.signal.FeatureFrame.NUM_CHANNELS &&
            schemaHash.contentEquals(com.jumpropeai.ai.signal.FeatureFrame.CHANNEL_SCHEMA_SHA256_PREFIX)
        val isLegacyV18Fixture = nCh == com.jumpropeai.ai.signal.FeatureFrame.LEGACY_V18_NUM_CHANNELS &&
            schemaHash.contentEquals(com.jumpropeai.ai.signal.FeatureFrame.LEGACY_V18_CHANNEL_SCHEMA_SHA256_PREFIX)
        assertTrue("Channel count/schema mismatch: nCh=$nCh", isCurrentFixture || isLegacyV18Fixture)
        assertTrue("Expected at least 64 videos in features_v18.jvxbin, got $nRec", nRec >= 64)

        val liveCore = com.jumpropeai.ai.temporal.LiveCausalJvx8Core.fromBytes(jvx8File.readBytes(), failLoudOnError = true)
        val liveStd = com.jumpropeai.ai.decoder.StandardSkipDecoder()
        val liveIjrc = com.jumpropeai.ai.decoder.IjrcSprintDecoder(targetDurationMs = 0L)
        val studioStd = com.jumpropeai.ai.decoder.StandardSkipDecoder()
        val studioIjrc = com.jumpropeai.ai.decoder.IjrcSprintDecoder(targetDurationMs = 0L)

        var totalGt = 0
        var totalLiveDet = 0
        var totalStudioDet = 0
        var totalFrames = 0L
        var liveNs = 0L

        com.jumpropeai.ai.temporal.StudioOnnxTemporalCore.fromBytes(onnxFile.readBytes(), failLoudOnError = true).use { studioCore ->
            for (v in 0 until nRec) {
                val nameLen = bb.short.toInt() and 0xFFFF
                val nameBytes = ByteArray(nameLen).also { bb.get(it) }
                val tLen = bb.int
                val gtJumps = bb.int
                val isIjrc = bb.int == 1
                val has3d = bb.get().toInt() != 0

                val tsArr = LongArray(tLen) { bb.long }
                val frames = ArrayList<com.jumpropeai.ai.signal.FeatureFrame>(tLen)
                for (t in 0 until tLen) {
                    val ch = FloatArray(nCh) { bb.float }
                    frames.add(com.jumpropeai.ai.signal.FeatureFrame(tsArr[t], ch, 120f, 140f, ch[15], has3d, ch[13] >= 0.34f))
                }
                totalFrames += tLen
                totalGt += gtJumps

                // Live Tier JVX8 streaming timing & count
                val t0 = System.nanoTime()
                liveCore.reset()
                val liveDec = if (isIjrc) liveIjrc else liveStd
                liveDec.reset()
                var liveCount = 0
                for (f in frames) {
                    val out = liveCore.step(f)
                    val ev = liveDec.processFrame(f, out)
                    if (ev != null && !ev.isTrip) liveCount++
                }
                liveNs += (System.nanoTime() - t0)
                totalLiveDet += liveCount

                // Studio Tier ONNX batch count
                val studioOut = studioCore.analyzeSequence(frames)
                val studioDec = if (isIjrc) studioIjrc else studioStd
                val studioEvents = studioDec.finalizeBatch(frames, studioOut)
                totalStudioDet += studioEvents.count { !it.isTrip }
            }
        }

        val liveUsPerFrame = (liveNs / 1000.0) / totalFrames.coerceAtLeast(1L)
        println(
            String.format(
                Locale.US,
                "AI ENGINE v18 CI BENCHMARK (64 videos, %d frames): GT=%d | Live(JVX8)=%d (%.1f us/frame) | Studio(ONNX)=%d",
                totalFrames, totalGt, totalLiveDet, liveUsPerFrame, totalStudioDet
            )
        )
        assertTrue("Live JVX8 must stay under 150 us/frame, got $liveUsPerFrame us", liveUsPerFrame < 150.0)
        assertTrue("Live JVX8 detected count must be positive", totalLiveDet > 0)
        assertTrue("Studio ONNX detected count must be positive", totalStudioDet > 0)
    }

    /**
     * Head-to-head benchmark on all 64 real JumpRope videos comparing:
     * - Heavy v18: `LiveCausalJvx8Core` + `KinematicSignalExtractor` + `StudioOnnxTemporalCore` (ONNX)
     * - Heavy v17: `NeuralVarEngine.CausalJumpTcnLite` + `NeuralVarEngine.evaluateOfflineSequence` (`var_bitemporal_v7`)
     */
    @Test
    fun benchmarkHeavyV18VsV17On64RealVideos() {
        val manifestFile = File(benchDir, "manifest64.tsv")
        Assume.assumeTrue("Local 64-video benchmark cache not present; skipping", manifestFile.exists())

        val gtFile = listOf(
            File("../training/dataset/ground_truth_all_videos.csv"),
            File("training/dataset/ground_truth_all_videos.csv")
        ).firstOrNull { it.exists() }
        Assume.assumeTrue("training/dataset/ground_truth_all_videos.csv not found", gtFile != null)

        val assetsDir = listOf(
            File("src/main/assets/models"),
            File("app/src/main/assets/models")
        ).firstOrNull { it.exists() }
        Assume.assumeTrue("assets/models not found", assetsDir != null)
        val jvx8File = File(assetsDir!!, "live_causal_v18.jvxmodel")
        val onnxFile = File(assetsDir, "studio_temporal_v18.onnx")
        Assume.assumeTrue("v18 models not present", jvx8File.exists() && onnxFile.exists())

        val gtMap = LinkedHashMap<String, Pair<Int, String>>()
        gtFile!!.readLines().drop(1).forEach { line ->
            if (line.isBlank()) return@forEach
            val cols = parseCsvLine(line)
            if (cols.size >= 7) {
                gtMap[cols[2]] = (cols[4].toIntOrNull() ?: 0) to cols[6]
            }
        }

        val liveJvx8 = com.jumpropeai.ai.temporal.LiveCausalJvx8Core.fromBytes(jvx8File.readBytes(), failLoudOnError = true)
        val studioOnnx = com.jumpropeai.ai.temporal.StudioOnnxTemporalCore.fromBytes(onnxFile.readBytes(), failLoudOnError = true)

        var totalVideos = 0
        var totalFrames = 0L
        var sumGt = 0
        var v17SumDet = 0
        var v17AbsErr = 0
        var v17IjrcGt = 0
        var v17IjrcDet = 0
        var v17Ns = 0L

        var v18SumDet = 0
        var v18AbsErr = 0
        var v18IjrcGt = 0
        var v18IjrcDet = 0
        var v18Ns = 0L

        studioOnnx.use { onnx ->
            for (line in manifestFile.readLines()) {
                if (line.isBlank()) continue
                val parts = line.split("\t")
                if (parts.size < 7) continue
                val fileName = parts[1]
                val width = parts[2].toInt()
                val height = parts[3].toInt()
                val poseFile = File(parts[4])
                val wavFile = File(parts[5])
                val (gt, notes) = gtMap[fileName] ?: continue

                val frames = loadPoseTsv(poseFile, width, height)
                if (frames.isEmpty()) continue

                val stft = StftAudioEngine()
                var flux200: List<FluxSample> = emptyList()
                if (wavFile.exists()) {
                    val pcm = readWav16Mono(wavFile)
                    if (pcm.size >= 1024) {
                        flux200 = stft.processOfflinePcm(pcm, 16_000, highRes200Hz = true)
                    }
                }
                val flux100 = if (flux200.isEmpty()) {
                    emptyList()
                } else {
                    ArrayList<FluxSample>((flux200.size + 1) / 2).also { out ->
                        for (i in flux200.indices step 2) out.add(flux200[i])
                    }
                }
                val hadAudio = flux100.size >= 20
                val isShuffle = notes.contains("Ropeless", ignoreCase = true)
                val isIjrcClip = notes.contains("speed-sprint", ignoreCase = true) || notes.contains("IJRC", ignoreCase = true)

                val t17 = System.nanoTime()
                val det17 = runHeavyPipeline(frames, flux100, flux200, hadAudio, isShuffle, useV18 = false, liveJvx8 = null, studioOnnx = null)
                v17Ns += (System.nanoTime() - t17)

                val t18 = System.nanoTime()
                val det18 = runHeavyPipeline(frames, flux100, flux200, hadAudio, isShuffle, useV18 = true, liveJvx8 = liveJvx8, studioOnnx = onnx)
                v18Ns += (System.nanoTime() - t18)

                totalVideos++
                totalFrames += frames.size
                sumGt += gt
                v17SumDet += det17
                v17AbsErr += abs(det17 - gt)
                v18SumDet += det18
                v18AbsErr += abs(det18 - gt)
                if (isIjrcClip) {
                    v17IjrcGt += gt
                    v17IjrcDet += det17
                    v18IjrcGt += gt
                    v18IjrcDet += det18
                }
            }
        }

        val v17Vol = (1.0 - abs(v17SumDet - sumGt).toDouble() / sumGt.coerceAtLeast(1)) * 100.0
        val v17Strict = (1.0 - v17AbsErr.toDouble() / sumGt.coerceAtLeast(1)) * 100.0
        val v17IjrcVol = (1.0 - abs(v17IjrcDet - v17IjrcGt).toDouble() / v17IjrcGt.coerceAtLeast(1)) * 100.0
        val v17Us = (v17Ns / 1000.0) / totalFrames.coerceAtLeast(1L)

        val v18Vol = (1.0 - abs(v18SumDet - sumGt).toDouble() / sumGt.coerceAtLeast(1)) * 100.0
        val v18Strict = (1.0 - v18AbsErr.toDouble() / sumGt.coerceAtLeast(1)) * 100.0
        val v18IjrcVol = (1.0 - abs(v18IjrcDet - v18IjrcGt).toDouble() / v18IjrcGt.coerceAtLeast(1)) * 100.0
        val v18Us = (v18Ns / 1000.0) / totalFrames.coerceAtLeast(1L)

        println("\n==================== HEAVY VAR BENCHMARK: v18 (JVX8+ONNX) vs v17 (NeuralVar) ====================")
        println(String.format(Locale.US, "Videos: %d | Frames: %d | Ground Truth Jumps: %d", totalVideos, totalFrames, sumGt))
        println(String.format(Locale.US, "Heavy v17 (var_bitemporal_v7) : Det=%4d | VolAcc=%6.2f%% | StrictAcc=%6.2f%% | IJRC=%6.2f%% | CPU=%5.1f us/f", v17SumDet, v17Vol, v17Strict, v17IjrcVol, v17Us))
        println(String.format(Locale.US, "Heavy v18 (JVX8 + ONNX v18)   : Det=%4d | VolAcc=%6.2f%% | StrictAcc=%6.2f%% | IJRC=%6.2f%% | CPU=%5.1f us/f", v18SumDet, v18Vol, v18Strict, v18IjrcVol, v18Us))
        println("=================================================================================================\n")

        assertTrue("Heavy v18 Volume Accuracy >= 99.0%, got $v18Vol%", v18Vol >= 99.0)
        assertTrue("Heavy v18 Strict Accuracy >= 89.5%, got $v18Strict%", v18Strict >= 89.5)
        assertTrue("Heavy v18 IJRC Volume Accuracy >= 98.0%, got $v18IjrcVol%", v18IjrcVol >= 98.0)
    }

    private fun runHeavyPipeline(
        frames: List<PoseFrame>,
        flux100: List<FluxSample>,
        flux200: List<FluxSample>,
        hadAudio: Boolean,
        isRopelessFootwork: Boolean,
        useV18: Boolean,
        liveJvx8: com.jumpropeai.ai.temporal.LiveCausalJvx8Core?,
        studioOnnx: com.jumpropeai.ai.temporal.StudioOnnxTemporalCore?
    ): Int {
        val jumpDetector = JumpDetector()
        val fusionEngine = FusionEngine()
        val trickCoach = com.jumpropeai.ai.KineticTrickCoach()
        val ijrcEngine = IjrcSpeedSprintEngine()
        val metrics = MetricsTracker()
        val causalV7 = if (!useV18) com.jumpropeai.ai.NeuralVarEngine.CausalJumpTcnLite(null) else null
        val extractorV18 = if (useV18) com.jumpropeai.ai.signal.KinematicSignalExtractor() else null
        liveJvx8?.reset()

        val collectedFeatures = ArrayList<com.jumpropeai.ai.signal.FeatureFrame>(frames.size)
        val evTimes = ArrayList<Long>(256)
        var lastMoveMs = -10_000L
        metrics.start(0L)

        for (fr in frames) {
            val det = jumpDetector.processFrame(fr, isCountingActive = true)
            val liveNeural = if (useV18 && extractorV18 != null && liveJvx8 != null) {
                val whip = if (hadAudio && flux100.isNotEmpty()) {
                    val idx = ((fr.timestampMs / 10L).toInt()).coerceIn(0, flux100.lastIndex)
                    maxOf(flux100[idx].wideHigh, flux100[idx].high1)
                } else 0f
                val feat = extractorV18.extract(fr, audioHpssWhipFlux = whip, audioLocalMadZ = (whip * 2.5f).coerceIn(0f, 6f))
                collectedFeatures.add(feat)
                val tOut = liveJvx8.step(feat)
                com.jumpropeai.ai.NeuralFramePrediction(
                    jumpPeakProb = tOut.pJump,
                    activeSkippingProb = tOut.pActive,
                    combinedVarProb = (tOut.pJump * (0.45f + 0.55f * tOut.pActive)).coerceIn(0f, 1f),
                    cleanWhipEnergy = whip
                )
            } else {
                causalV7!!.processLiveFrame(fr, flux100)
            }

            val cand = det.candidate
            var accepted = 0
            if (cand != null) {
                accepted = fusionEngine.evaluateCandidate(
                    candidate = cand,
                    audioHistory = flux100,
                    useAudioFusion = hadAudio,
                    neuralVarProb = liveNeural.combinedVarProb,
                    neuralActiveProb = liveNeural.activeSkippingProb
                ).acceptedJumps
            }
            val kinRes = if (isRopelessFootwork) {
                trickCoach.processFrame(
                    frame = fr,
                    isAirborne = det.isAirborne,
                    jumpAccepted = accepted > 0,
                    jumpAmplitude = cand?.amplitude ?: 0f,
                    audioHistory = flux100,
                    isShuffleMode = true,
                    jumpPeakTimeMs = cand?.peakTimeMs ?: fr.timestampMs
                )
            } else null
            val totalMoves = when {
                accepted > 0 -> accepted
                isRopelessFootwork && kinRes?.shuffleStepDetected == true && (fr.timestampMs - lastMoveMs) >= 270L -> 1
                else -> 0
            }
            repeat(totalMoves) {
                val evMs = maxOf((evTimes.lastOrNull() ?: -1L) + 1L, cand?.peakTimeMs ?: fr.timestampMs)
                metrics.recordJump(evMs)
                evTimes.add(evMs)
                lastMoveMs = evMs
            }
        }

        val biPreds = if (useV18 && studioOnnx != null && collectedFeatures.isNotEmpty()) {
            val temporals = studioOnnx.analyzeSequence(collectedFeatures)
            Array(temporals.size) { idx ->
                val t = temporals[idx]
                com.jumpropeai.ai.NeuralFramePrediction(
                    jumpPeakProb = t.pJump,
                    activeSkippingProb = t.pActive,
                    combinedVarProb = (t.pJump * (0.45f + 0.55f * t.pActive)).coerceIn(0f, 1f),
                    cleanWhipEnergy = 0f
                )
            }
        } else {
            com.jumpropeai.ai.NeuralVarEngine.evaluateOfflineSequence(frames, flux200, null)
        }

        val rescued = if (!isRopelessFootwork && !jumpDetector.hadSpeedSprint) {
            com.jumpropeai.ai.NeuralVarEngine.rescueMissedRhythmicJumps(frames, biPreds, evTimes)
        } else emptyList()
        val hybridCount = metrics.jumpCount + rescued.size

        val ijrcSummary = if (!isRopelessFootwork) {
            ijrcEngine.analyzeOfflineSession(frames, flux200, forceCompetitionMode = false)
        } else com.jumpropeai.ai.IjrcSprintSummary()

        val useIjrc = ijrcSummary.isCompetitionSprintDetected &&
            (!jumpDetector.hadSpeedSprint || ijrcSummary.buzzerWindow.detected) &&
            ijrcSummary.totalAlternatingSteps > hybridCount * 1.30
        return if (useIjrc) ijrcSummary.totalAlternatingSteps else hybridCount
    }
}
