package com.jumpropeai.audio

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.AudioTimestamp
import android.media.MediaRecorder
import android.os.Build
import android.os.Process
import android.os.SystemClock
import com.jumpropeai.nativebridge.JumpvexNativeBridge
import com.jumpropeai.sync.MonotonicClockSync
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Arrays
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.ln1p
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

enum class AcousticBand(val label: String, val lowHz: Int, val highHz: Int) {
    BASS("60-250 Hz", 60, 250),
    MID("0.8-2.5 kHz", 800, 2500),
    HIGH_1("2.5-4.5 kHz", 2500, 4500),
    HIGH_2("4.5-7.0 kHz", 4500, 7000),
    WIDE_HIGH("2.5-6.5 kHz", 2500, 6500)
}

data class FluxSample(
    var timestampMs: Long,
    var mid: Float,
    var high1: Float,
    var high2: Float,
    var wideHigh: Float,
    var bass: Float = 0f,
    var tonalBuzzer: Float = 0f,
    var whooshHigh: Float = 0f,
    var coincidentJumpEnergy: Float = 0f
) {
    fun valueFor(band: AcousticBand): Float = when (band) {
        AcousticBand.BASS -> bass
        AcousticBand.MID -> mid
        AcousticBand.HIGH_1 -> high1
        AcousticBand.HIGH_2 -> high2
        AcousticBand.WIDE_HIGH -> wideHigh
    }
}

/**
 * Lightweight pure-Kotlin 256-point Radix-2 STFT Spectral Flux engine (16 kHz, 10ms/5ms hop = 100/200 Hz).
 *
 * v16 / [SIG-12] Upgrades:
 * - Zero-GC 15-tap Blackman-windowed sinc FIR anti-aliasing resampler eliminating >8 kHz cymbal aliasing.
 * - Dual-Path SuperFlux + Spectral Flatness (SFM) sub-band detection: preserves coincident impact+whoosh
 *   while recovering decoupled airborne rope whips (DU/TU) and soft-mat jumps without accepting tonal shouts.
 * - Supports High-Resolution `200 Hz` (`5ms` hop = 80 samples) offline mode for high-speed rope whips.
 * - Extracts `tonalBuzzer` (`800-1450 Hz` narrowband tone excess) for narrowband tone prominence monitoring.
 * - Integrates Zero-GC `DoubleClapDetector` in live capture for hands-free Start/Pause from 5+ meters.
 */
class StftAudioEngine(
    private val sampleRate: Int = 16_000,
    private val maxHistoryFrames: Int = 600 // 6 seconds at 100 Hz
) {
    private val fftSize = 256 // 16ms window at 16 kHz
    private val hopSize = 160 // 10ms hop at 16 kHz
    private val hannWindow = FloatArray(fftSize) { i ->
        (0.5 * (1.0 - cos(2.0 * PI * i / (fftSize - 1)))).toFloat()
    }

    // Pre-allocated FFT & SuperFlux buffers (Zero-GC at 100/200 Hz)
    private val fftRe = FloatArray(fftSize)
    private val fftIm = FloatArray(fftSize)
    private val prevLogMag = FloatArray(fftSize / 2 + 1)
    private val curLogMag = FloatArray(fftSize / 2 + 1)
    private var hasPrevSpectrum = false
    private val doubleClapDetector = DoubleClapDetector()
    private val subBandStateBuf: ByteBuffer =
        ByteBuffer.allocateDirect(JumpvexNativeBridge.SUBBAND_STATE_BYTES).order(ByteOrder.LITTLE_ENDIAN)
    private val windHpfStateBuf: ByteBuffer =
        ByteBuffer.allocateDirect(JumpvexNativeBridge.WIND_HPF_STATE_BYTES).order(ByteOrder.LITTLE_ENDIAN)
    private val windPcmDirectBuf: ByteBuffer =
        ByteBuffer.allocateDirect(fftSize * 4).order(ByteOrder.LITTLE_ENDIAN)
    private val offlineRing = FloatArray(fftSize)

    @Volatile
    var latestCoincidentJumpEnergy: Float = 0f
        private set

    @Volatile
    var latestWhooshSpectralFlatness: Float = 0f
        private set

    @Volatile
    var adaptiveNoiseFloorThreshold: Float = 0f
        private set

    private var noiseFloorCalibFrames = 200
    private var noiseFloorSamplesSeen = 0
    private var noiseFloorMean = 0f
    private var noiseFloorDevEma = 0f

    private val lock = Any()
    private val liveRingCapacity = maxHistoryFrames.coerceAtLeast(1)
    private val liveRing = Array(liveRingCapacity) { FluxSample(0L, 0f, 0f, 0f, 0f) }
    private var liveRingHead = 0
    private var liveRingCount = 0
    private val echoMuteUntilMs = AtomicLong(0L)

    private val isRecording = AtomicBoolean(false)
    private var recordThread: Thread? = null
    private var drainingThread: Thread? = null
    private var activeRecorder: AudioRecord? = null
    @Volatile
    private var liveOnAudioOnlyJump: ((Long) -> Unit)? = null
    @Volatile
    private var liveOnDoubleClap: (() -> Unit)? = null
    @Volatile
    private var liveOnCaptureError: ((Int) -> Unit)? = null

    private fun liveRingAtLocked(logicalIdx: Int): FluxSample {
        return liveRing[(liveRingHead + logicalIdx) % liveRingCapacity]
    }

    private fun acquireNextLiveSlotLocked(): FluxSample {
        val idx = if (liveRingCount < liveRingCapacity) {
            (liveRingHead + liveRingCount++) % liveRingCapacity
        } else {
            val oldest = liveRingHead
            liveRingHead = (liveRingHead + 1) % liveRingCapacity
            oldest
        }
        return liveRing[idx]
    }
    private val captureGeneration = CaptureGeneration()
    private val captureWorkerLock = Any()

    // Audio-Only v14 Zero-GC state & scratch arrays
    private var audioOnlyLastJumpMs: Long = -10_000L
    private var audioOnlyPendingFirstMs: Long = Long.MIN_VALUE
    private val audioOnlyIntervals = LongArray(6)
    private var audioOnlyIntervalHead = 0
    private var audioOnlyIntervalCount = 0
    private val audioIntervalSortScratch = LongArray(6)
    private val audioFluxScratch = FloatArray(160)
    private var audioOnlyPrevFlux = 0f
    private var audioOnlyPrev2Flux = 0f

    fun reset() {
        synchronized(lock) {
            liveRingHead = 0
            liveRingCount = 0
            prevLogMag.fill(0f)
            curLogMag.fill(0f)
            offlineRing.fill(0f)
            hasPrevSpectrum = false
            for (i in 0 until JumpvexNativeBridge.SUBBAND_STATE_FLOATS) {
                subBandStateBuf.putFloat(i * 4, 0f)
            }
            windHpfStateBuf.putFloat(0, 0f)
            windHpfStateBuf.putFloat(4, 0f)
            latestCoincidentJumpEnergy = 0f
            latestWhooshSpectralFlatness = 0f
            adaptiveNoiseFloorThreshold = 0f
            noiseFloorCalibFrames = 200
            noiseFloorSamplesSeen = 0
            noiseFloorMean = 0f
            noiseFloorDevEma = 0f
            doubleClapDetector.reset()
            audioOnlyLastJumpMs = -10_000L
            audioOnlyPendingFirstMs = Long.MIN_VALUE
            audioOnlyIntervalHead = 0
            audioOnlyIntervalCount = 0
            audioOnlyPrevFlux = 0f
            audioOnlyPrev2Flux = 0f
        }
    }

    private fun applyWindHpf(
        src: FloatArray,
        srcOffset: Int,
        count: Int,
        dst: FloatArray,
        dstOffset: Int
    ) {
        var remaining = count
        var sOff = srcOffset
        var dOff = dstOffset
        while (remaining > 0) {
            val chunk = min(remaining, fftSize)
            for (i in 0 until chunk) {
                windPcmDirectBuf.putFloat(i * 4, src[sOff + i])
            }
            JumpvexNativeBridge.highPassWindFilterDirect(
                pcmDirect = windPcmDirectBuf,
                stateDirect = windHpfStateBuf,
                count = chunk,
                sampleRate = sampleRate.toFloat(),
                cutoffHz = JumpvexNativeBridge.WIND_HPF_DEFAULT_CUTOFF_HZ
            )
            for (i in 0 until chunk) {
                dst[dOff + i] = windPcmDirectBuf.getFloat(i * 4)
            }
            sOff += chunk
            dOff += chunk
            remaining -= chunk
        }
    }

    /**
     * Temporarily gates microphone frames while the app's own TTS / beep plays to prevent self-triggering.
     */
    fun notifySpeakerOutput(durationMs: Long = 200L) {
        val safeDuration = durationMs.coerceAtLeast(0L)
        val newUntil = SystemClock.elapsedRealtime() + safeDuration
        while (true) {
            val cur = echoMuteUntilMs.get()
            val next = maxOf(cur, newUntil)
            if (next == cur) return
            if (echoMuteUntilMs.compareAndSet(cur, next)) return
        }
    }

    fun updateLiveCallbacks(
        onAudioOnlyJump: ((Long) -> Unit)? = null,
        onDoubleClap: (() -> Unit)? = null
    ) {
        liveOnAudioOnlyJump = onAudioOnlyJump
        liveOnDoubleClap = onDoubleClap
    }

    @SuppressLint("MissingPermission")
    fun startLiveCapture(
        onAudioOnlyJump: ((Long) -> Unit)? = null,
        onDoubleClap: (() -> Unit)? = null,
        onCaptureError: ((Int) -> Unit)? = null
    ) {
        liveOnAudioOnlyJump = onAudioOnlyJump
        liveOnDoubleClap = onDoubleClap
        liveOnCaptureError = onCaptureError
        val prevThread: Thread?
        synchronized(this) {
            // [SIG-09] No-teardown callback swap if AudioRecord is already capturing
            if (!isRecording.compareAndSet(false, true)) return
            prevThread = drainingThread
        }
        // Wait for any previous capture worker to finish releasing AudioRecord on single-client Audio HALs
        // without holding `this`, avoiding AB-BA deadlock with the worker finally block.
        if (prevThread != null && prevThread.isAlive && prevThread !== Thread.currentThread()) {
            prevThread.interrupt()
            runCatching { prevThread.join(500L) }
        }
        synchronized(this) {
            if (!isRecording.get()) return
            if (drainingThread === prevThread && prevThread?.isAlive == false) {
                drainingThread = null
            }

            val minBuf = AudioRecord.getMinBufferSize(
                sampleRate,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT
            ).coerceAtLeast(fftSize * 4)

            // [SIG-09] Prefer UNPROCESSED (API 24+) to bypass MIUI NS/AGC rope-whip suppression
            val sources = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.N) {
                intArrayOf(
                    MediaRecorder.AudioSource.UNPROCESSED,
                    MediaRecorder.AudioSource.CAMCORDER,
                    MediaRecorder.AudioSource.VOICE_RECOGNITION
                )
            } else {
                intArrayOf(
                    MediaRecorder.AudioSource.CAMCORDER,
                    MediaRecorder.AudioSource.VOICE_RECOGNITION
                )
            }
            var recorder: AudioRecord? = null
            for (src in sources) {
                val cand = runCatching {
                    AudioRecord(
                        src,
                        sampleRate,
                        AudioFormat.CHANNEL_IN_MONO,
                        AudioFormat.ENCODING_PCM_16BIT,
                        minBuf
                    )
                }.getOrNull()
                if (cand != null && cand.state == AudioRecord.STATE_INITIALIZED) {
                    recorder = cand
                    break
                }
                runCatching { cand?.release() }
            }

            if (recorder == null || recorder.state != AudioRecord.STATE_INITIALIZED) {
                isRecording.set(false)
                runCatching { recorder?.release() }
                return
            }

            val generation = captureGeneration.start()
            activeRecorder = recorder
            recordThread = Thread({
                runCatching { Process.setThreadPriority(Process.THREAD_PRIORITY_AUDIO) }
                var errorCodeToReport = 0
                try {
                    synchronized(captureWorkerLock) {
                        if (!captureGeneration.isCurrent(generation)) {
                            runCatching { recorder.release() }
                            return@synchronized
                        }
                        val readBuf = ShortArray(hopSize)
                        val frameRing = FloatArray(fftSize)
                        val audioTimestamp = AudioTimestamp()
                        val clockSync = MonotonicClockSync()
                        var totalFramesRead = 0L
                        var filled = 0
                        var wasMuted = false
                        var consecutiveZeroReads = 0
                        var terminalErrorCode = 0
                        try {
                            recorder.startRecording()
                            while (captureGeneration.isCurrent(generation)) {
                                val read = recorder.read(readBuf, 0, hopSize)
                                if (!captureGeneration.isCurrent(generation)) break
                                if (CaptureGeneration.isTerminalRead(read)) {
                                    terminalErrorCode = read
                                    break
                                }
                                if (read == 0) {
                                    consecutiveZeroReads++
                                    if (consecutiveZeroReads >= 100) {
                                        terminalErrorCode = AudioRecord.ERROR_INVALID_OPERATION
                                        break
                                    }
                                    continue
                                }
                                consecutiveZeroReads = 0
                                totalFramesRead += read.toLong()
                                val fallbackElapsedNs = SystemClock.elapsedRealtimeNanos()
                                val hwValid = Build.VERSION.SDK_INT >= Build.VERSION_CODES.N &&
                                    recorder.getTimestamp(audioTimestamp, AudioTimestamp.TIMEBASE_BOOTTIME) == AudioRecord.SUCCESS
                                val nowMs = clockSync.resolveAudioTimestampMs(
                                    totalFramesRead = totalFramesRead,
                                    sampleRate = sampleRate,
                                    hwFramePosition = audioTimestamp.framePosition,
                                    hwNanoTime = audioTimestamp.nanoTime,
                                    hwValid = hwValid,
                                    fallbackElapsedNs = fallbackElapsedNs
                                )
                                val muted = nowMs < echoMuteUntilMs.get()

                                if (read < fftSize) {
                                    System.arraycopy(frameRing, read, frameRing, 0, fftSize - read)
                                }
                                val startDst = max(0, fftSize - read)
                                val copyLen = min(read, fftSize)

                                var jumpTimeMs = Long.MIN_VALUE
                                var clapTriggered = false
                                val cbAudioJump = liveOnAudioOnlyJump
                                val cbDoubleClap = liveOnDoubleClap

                                // [SIG-09] Guard JNI windHpfStateBuf + subBandStateBuf + FFT state under lock
                                synchronized(lock) {
                                    if (wasMuted && !muted) {
                                        hasPrevSpectrum = false
                                    }
                                    wasMuted = muted
                                    for (i in 0 until copyLen) {
                                        val sVal = if (muted) 0f else readBuf[i] * (1f / 32768f)
                                        windPcmDirectBuf.putFloat(i * 4, sVal)
                                    }
                                    JumpvexNativeBridge.highPassWindFilterDirect(
                                        pcmDirect = windPcmDirectBuf,
                                        stateDirect = windHpfStateBuf,
                                        count = copyLen,
                                        sampleRate = sampleRate.toFloat(),
                                        cutoffHz = JumpvexNativeBridge.WIND_HPF_DEFAULT_CUTOFF_HZ
                                    )
                                    for (i in 0 until copyLen) {
                                        frameRing[startDst + i] = windPcmDirectBuf.getFloat(i * 4)
                                    }
                                    filled = min(fftSize, filled + read)
                                    if (filled >= fftSize) {
                                        val sample = acquireNextLiveSlotLocked()
                                        processFftFrameInto(frameRing, nowMs, skipNoiseFloorUpdate = muted, out = sample)
                                        if (!muted && cbAudioJump != null) {
                                            jumpTimeMs = evaluateAudioOnlyStepMsLocked(sample)
                                        }
                                        if (!muted && cbDoubleClap != null && doubleClapDetector.processFlux(sample)) {
                                            clapTriggered = true
                                        }
                                    }
                                }
                                if (jumpTimeMs != Long.MIN_VALUE && cbAudioJump != null) {
                                    cbAudioJump(jumpTimeMs)
                                }
                                if (clapTriggered && cbDoubleClap != null) {
                                    cbDoubleClap()
                                }
                            }
                        } catch (_: Exception) {
                            if (terminalErrorCode == 0 && captureGeneration.isCurrent(generation)) {
                                terminalErrorCode = AudioRecord.ERROR
                            }
                        } finally {
                            runCatching { recorder.stop() }
                            runCatching { recorder.release() }
                        }
                        if (terminalErrorCode != 0 && captureGeneration.isCurrent(generation)) {
                            errorCodeToReport = terminalErrorCode
                        }
                    }
                } finally {
                    val shouldReport = synchronized(this@StftAudioEngine) {
                        val isCurrent = captureGeneration.isCurrent(generation)
                        if (isCurrent) {
                            captureGeneration.stop()
                            isRecording.set(false)
                            activeRecorder = null
                            if (recordThread === Thread.currentThread()) {
                                recordThread = null
                            }
                        }
                        if (drainingThread === Thread.currentThread()) {
                            drainingThread = null
                        }
                        isCurrent && errorCodeToReport != 0
                    }
                    if (shouldReport) {
                        runCatching { liveOnCaptureError?.invoke(errorCodeToReport) }
                    }
                }
            }, "JumpRopeAudioSTFT").apply {
                priority = Thread.NORM_PRIORITY
                start()
            }
        }
    }

    fun stopLiveCapture() {
        val threadToJoin: Thread?
        synchronized(this) {
            captureGeneration.stop()
            isRecording.set(false)
            runCatching { activeRecorder?.stop() }
            activeRecorder = null
            threadToJoin = recordThread
            recordThread = null
            if (threadToJoin != null) {
                drainingThread = threadToJoin
            }
        }
        if (threadToJoin != null && threadToJoin !== Thread.currentThread()) {
            threadToJoin.interrupt()
            runCatching { threadToJoin.join(500L) }
            synchronized(this) {
                if (drainingThread === threadToJoin && !threadToJoin.isAlive) {
                    drainingThread = null
                }
            }
        }
    }

    /**
     * Offline batch processor for decoded mono PCM (supports 100 Hz standard or 200 Hz high-res 5ms hop).
     */
    fun processOfflinePcm(
        pcm: FloatArray,
        pcmSampleRate: Int = 16_000,
        highRes200Hz: Boolean = false
    ): List<FluxSample> = synchronized(lock) {
        reset()
        noiseFloorCalibFrames = if (highRes200Hz) 400 else 200
        val resampled = if (pcmSampleRate == sampleRate) {
            pcm
        } else {
            resampleAntiAliased(pcm, pcmSampleRate, sampleRate)
        }
        val stepHop = if (highRes200Hz) hopSize / 2 else hopSize // 80 samples (5ms) vs 160 samples (10ms)
        val dtMs = if (highRes200Hz) 5L else 10L
        val results = ArrayList<FluxSample>(max(1, resampled.size / stepHop))
        if (resampled.size < fftSize) return results

        applyWindHpf(resampled, 0, fftSize, offlineRing, 0)
        results.add(processFftFrame(offlineRing, 0L))
        var offset = stepHop
        var frameIdx = 1L
        while (offset + fftSize <= resampled.size) {
            System.arraycopy(offlineRing, stepHop, offlineRing, 0, fftSize - stepHop)
            val tailStart = offset + fftSize - stepHop
            applyWindHpf(resampled, tailStart, stepHop, offlineRing, fftSize - stepHop)
            val tsMs = frameIdx * dtMs
            results.add(processFftFrame(offlineRing, tsMs))
            offset += stepHop
            frameIdx++
        }
        results
    }

    /**
     * O(1)-memory streaming offline PCM -> 100 Hz / 200 Hz STFT consumer for long videos.
     * [SIG-12] Uses pre-computed 15-tap Blackman-windowed sinc FIR anti-aliasing (Zero-GC).
     */
    inner class StreamingOfflineSession(
        inputSampleRate: Int,
        highRes200Hz: Boolean = false,
        private val startOffsetMs: Long = 0L
    ) {
        private val inSr = inputSampleRate.coerceAtLeast(8_000)
        private val step = inSr.toDouble() / sampleRate.toDouble()
        private val firKernel = buildBlackmanSincKernel(inSr, sampleRate)
        private val firHistory = FloatArray(FIR_TAPS - 1)
        private var firHistoryLen = 0
        private val effHop = if (highRes200Hz) hopSize / 2 else hopSize
        private val dtMs = if (highRes200Hz) 5L else 10L
        private var srcPos = 0.0
        private val ring16k = FloatArray(fftSize)
        private val linearFrame = FloatArray(fftSize)
        private var ringHead = 0
        private val streamBuf = FloatArray(fftSize)
        private var streamBufLen = 0
        private var ringCount = 0
        private var hopAccum = 0
        private var frameIdx = 0L
        private val outFlux = ArrayList<FluxSample>(8192)

        init {
            synchronized(lock) {
                reset()
                noiseFloorCalibFrames = if (highRes200Hz) 400 else 200
            }
        }

        private fun appendStreamSample(s: Float) {
            streamBuf[streamBufLen++] = s
            if (streamBufLen >= fftSize) {
                flushStreamBuf()
            }
        }

        private fun flushStreamBuf() = synchronized(lock) {
            if (streamBufLen <= 0) return
            applyWindHpf(streamBuf, 0, streamBufLen, streamBuf, 0)
            for (i in 0 until streamBufLen) {
                push16kSample(streamBuf[i])
            }
            streamBufLen = 0
        }

        fun feedMonoChunk(chunk: FloatArray, length: Int) {
            val safeLen = min(length, chunk.size)
            if (safeLen <= 0) return
            if (inSr == sampleRate) {
                for (i in 0 until safeLen) {
                    appendStreamSample(finiteOrZero(chunk[i]))
                }
                return
            }
            if (step <= 1.05) {
                while (srcPos < safeLen) {
                    val idx = srcPos.toInt().coerceIn(0, safeLen - 1)
                    val nextIdx = (idx + 1).coerceAtMost(safeLen - 1)
                    val frac = (srcPos - idx).toFloat()
                    appendStreamSample(finiteOrZero(chunk[idx]) * (1f - frac) + finiteOrZero(chunk[nextIdx]) * frac)
                    srcPos += step
                }
                srcPos -= safeLen.toDouble()
                if (srcPos < 0.0) srcPos = 0.0
                return
            }

            // [SIG-12] Zero-GC 15-tap Blackman-windowed sinc FIR decimation with chunk overlap history
            val firstClean = finiteOrZero(chunk[0])
            val lastClean = finiteOrZero(chunk[safeLen - 1])
            while (srcPos < safeLen) {
                val center = srcPos.toInt().coerceIn(0, safeLen - 1)
                var acc = 0f
                var wSum = 0f
                for (tap in 0 until FIR_TAPS) {
                    val k = center + tap - FIR_HALF
                    val sampleVal = when {
                        k >= 0 && k < safeLen -> finiteOrZero(chunk[k])
                        k < 0 -> {
                            val histIdx = firHistoryLen + k
                            if (histIdx in 0 until firHistoryLen) firHistory[histIdx] else firstClean
                        }
                        else -> lastClean
                    }
                    val w = firKernel[tap]
                    acc += sampleVal * w
                    wSum += w
                }
                val filtered = if (wSum > 0f && acc.isFinite()) acc / wSum else finiteOrZero(chunk[center])
                appendStreamSample(filtered)
                srcPos += step
            }
            srcPos -= safeLen.toDouble()
            if (srcPos < 0.0) srcPos = 0.0

            // Maintain trailing (FIR_TAPS - 1) sanitized samples for seamless next-chunk convolution
            val keep = FIR_TAPS - 1
            if (safeLen >= keep) {
                val base = safeLen - keep
                for (i in 0 until keep) {
                    firHistory[i] = finiteOrZero(chunk[base + i])
                }
                firHistoryLen = keep
            } else {
                val shift = min(firHistoryLen, keep - safeLen)
                if (shift > 0) {
                    System.arraycopy(firHistory, firHistoryLen - shift, firHistory, 0, shift)
                }
                for (i in 0 until safeLen) {
                    firHistory[shift + i] = finiteOrZero(chunk[i])
                }
                firHistoryLen = shift + safeLen
            }
        }

        private fun push16kSample(s: Float) {
            if (ringCount < fftSize) {
                ring16k[ringCount++] = s
                if (ringCount == fftSize) {
                    ringHead = 0
                    outFlux.add(processFftFrame(ring16k, startOffsetMs + frameIdx * dtMs))
                    frameIdx++
                    hopAccum = 0
                }
            } else {
                ring16k[ringHead] = s
                ringHead = (ringHead + 1) % fftSize
                hopAccum++
                if (hopAccum >= effHop) {
                    hopAccum = 0
                    val tailLen = fftSize - ringHead
                    System.arraycopy(ring16k, ringHead, linearFrame, 0, tailLen)
                    if (ringHead > 0) {
                        System.arraycopy(ring16k, 0, linearFrame, tailLen, ringHead)
                    }
                    outFlux.add(processFftFrame(linearFrame, startOffsetMs + frameIdx * dtMs))
                    frameIdx++
                }
            }
        }

        fun finish(): List<FluxSample> {
            flushStreamBuf()
            return outFlux
        }
    }

    fun snapshotHistory(): List<FluxSample> = synchronized(lock) {
        List(liveRingCount) { i -> liveRingAtLocked(i).copy() }
    }

    /**
     * [AI-10] Zero-GC windowed audio feature reader matching `extract_poses.py` (`ch16` & `ch17`).
     * Writes `[maxCoincidentWhip, madZScore]` into `outWhipAndMadZ` (`size >= 2`) over
     * `[centerTsMs - halfWindowMs, centerTsMs + halfWindowMs]` without copying `ringBuffer`.
     */
    fun sampleWindowFeatures(
        centerTsMs: Long,
        halfWindowMs: Long = 15L,
        outWhipAndMadZ: FloatArray
    ): Boolean {
        if (outWhipAndMadZ.size < 2) return false
        synchronized(lock) {
            val totalSize = liveRingCount
            if (totalSize == 0) {
                outWhipAndMadZ[0] = 0f
                outWhipAndMadZ[1] = 0f
                return false
            }
            val loTs = centerTsMs - halfWindowMs
            val hiTs = centerTsMs + halfWindowMs
            var maxWhip = 0f
            var found = false
            var idx = totalSize - 1
            while (idx >= 0) {
                val s = liveRingAtLocked(idx)
                if (s.timestampMs < loTs) break
                if (s.timestampMs <= hiTs) {
                    val v = s.coincidentJumpEnergy
                    if (v.isFinite() && v > maxWhip) maxWhip = v
                    found = true
                }
                idx--
            }
            if (!found) {
                val lastSample = liveRingAtLocked(totalSize - 1)
                val last = lastSample.coincidentJumpEnergy
                maxWhip = if (abs(centerTsMs - lastSample.timestampMs) <= 250L && last.isFinite() && last > 0f) {
                    last
                } else {
                    0f
                }
            }
            val count = min(150, totalSize)
            val startIdx = totalSize - count
            var rawMadZ = 0f
            var madZ = 0f
            if (count >= 10) {
                for (i in 0 until count) {
                    audioFluxScratch[i] = liveRingAtLocked(startIdx + i).coincidentJumpEnergy
                }
                Arrays.sort(audioFluxScratch, 0, count)
                val midIdx = count / 2
                val rawMed = if (count % 2 == 0) {
                    (audioFluxScratch[midIdx - 1] + audioFluxScratch[midIdx]) * 0.5f
                } else {
                    audioFluxScratch[midIdx]
                }
                val med = rawMed + 1e-5f
                for (i in 0 until count) {
                    audioFluxScratch[i] = abs(liveRingAtLocked(startIdx + i).coincidentJumpEnergy - med)
                }
                Arrays.sort(audioFluxScratch, 0, count)
                val rawMad = if (count % 2 == 0) {
                    (audioFluxScratch[midIdx - 1] + audioFluxScratch[midIdx]) * 0.5f
                } else {
                    audioFluxScratch[midIdx]
                }
                val mad = rawMad + 1e-4f
                rawMadZ = (maxWhip - med) / mad
                madZ = rawMadZ.coerceIn(-2f, 6f)
            }
            // Match Studio/Python ch16 MAD-normalized [0..2] scale (`((v - med) / mad).coerceIn(0, 12) / 6`)
            val normWhip = if (maxWhip <= 0f) {
                0f
            } else if (count >= 10 && rawMadZ.isFinite()) {
                (rawMadZ.coerceIn(0f, 12f) / 6f)
            } else {
                maxWhip.coerceIn(0f, 2f)
            }
            outWhipAndMadZ[0] = normWhip
            outWhipAndMadZ[1] = if (madZ.isFinite()) madZ else 0f
            return true
        }
    }

    /**
     * Pure Kotlin 256-point Radix-2 FFT computing positive log-magnitude spectral flux across 5 bands,
     * 3-bin SuperFlux vibrato-immune onset flux, Spectral Flatness (SFM) in 2.5-7.5 kHz,
     * and Dual-Path airborne/coincident jump energy (Zero-GC).
     */
    internal fun processFftFrame(samples: FloatArray, timestampMs: Long, skipNoiseFloorUpdate: Boolean = false): FluxSample {
        val out = FluxSample(0L, 0f, 0f, 0f, 0f)
        return processFftFrameInto(samples, timestampMs, skipNoiseFloorUpdate, out)
    }

    private fun processFftFrameInto(
        samples: FloatArray,
        timestampMs: Long,
        skipNoiseFloorUpdate: Boolean = false,
        out: FluxSample
    ): FluxSample {
        for (i in 0 until fftSize) {
            fftRe[i] = finiteOrZero(samples[i]) * hannWindow[i]
            fftIm[i] = 0f
        }
        fftRadix2(fftRe, fftIm)

        val binHz = sampleRate.toFloat() / fftSize.toFloat() // 62.5 Hz per bin
        var sumBass = 0f; var cntBass = 0
        var sumMid = 0f; var cntMid = 0
        var sumHi1 = 0f; var cntHi1 = 0
        var sumHi2 = 0f; var cntHi2 = 0
        var sumWide = 0f; var cntWide = 0
        var sumWhoosh = 0f; var cntWhoosh = 0
        var sumLogWhooshMag = 0.0
        var sumLinWhooshMag = 0.0
        var cntSfmBins = 0
        var peakToneLinear = 0f
        var sumBroadLinear = 0f; var cntBroadLinear = 0

        val hadPrev = hasPrevSpectrum
        val half = fftSize / 2
        for (k in 1..half) {
            val mag = sqrt(fftRe[k] * fftRe[k] + fftIm[k] * fftIm[k]) / fftSize
            val logMag = ln1p(100.0 * mag).toFloat()
            curLogMag[k] = logMag

            val diff = if (hadPrev) max(0f, logMag - prevLogMag[k]) else 0f
            // [SIG-12] 3-bin frequency max-filtered SuperFlux suppresses music vibrato/pitch-modulation
            val superDiff = if (hadPrev) {
                val pPrev = prevLogMag[max(1, k - 1)]
                val pCur = prevLogMag[k]
                val pNext = prevLogMag[min(half, k + 1)]
                val prevMax = max(pCur, max(pPrev, pNext))
                max(0f, logMag - prevMax)
            } else 0f

            val freq = k * binHz
            if (freq in 60f..255f) { sumBass += diff; cntBass++ }
            if (freq in 800f..2500f) { sumMid += diff; cntMid++ }
            if (freq in 2500f..4500f) { sumHi1 += diff; cntHi1++ }
            if (freq in 4500f..7000f) { sumHi2 += diff; cntHi2++ }
            if (freq in 2500f..6500f) { sumWide += diff; cntWide++ }
            if (freq in 2500f..8000f) { sumWhoosh += superDiff; cntWhoosh++ }
            if (freq in 2500f..7500f) {
                sumLogWhooshMag += ln((mag + 1e-7f).toDouble())
                sumLinWhooshMag += mag.toDouble()
                cntSfmBins++
            }
            if (freq in 750f..1500f && mag > peakToneLinear) { peakToneLinear = mag }
            if (freq in 250f..5000f) { sumBroadLinear += mag; cntBroadLinear++ }
        }
        System.arraycopy(curLogMag, 1, prevLogMag, 1, half)
        hasPrevSpectrum = true

        val bassVal = if (cntBass > 0) sumBass / cntBass else 0f
        val whooshVal = if (cntWhoosh > 0) sumWhoosh / cntWhoosh else 0f
        val meanWhooshLin = if (cntSfmBins > 0) (sumLinWhooshMag / cntSfmBins.toDouble()).toFloat() else 0f
        val sfmWhoosh = if (cntSfmBins > 0 && sumLinWhooshMag > 1e-7) {
            val geoMean = exp(sumLogWhooshMag / cntSfmBins.toDouble())
            val ariMean = sumLinWhooshMag / cntSfmBins.toDouble()
            (geoMean / (ariMean + 1e-9)).toFloat().coerceIn(0f, 1f)
        } else 0f
        latestWhooshSpectralFlatness = sfmWhoosh

        // Path A: Coincident Impact (<250 Hz) + Whoosh (2.5-7.5 kHz) HPSS gate
        var rawCoincident = 0f
        var impPerc = 0f
        var whoPerc = 0f
        if (hadPrev && JumpvexNativeBridge.hpssSubBandStepDirect(
                stateDirect = subBandStateBuf,
                impactFlux = bassVal,
                whooshFlux = whooshVal,
                hpssWindow = JumpvexNativeBridge.HPSS_MAX_WINDOW,
                coincidenceWindow = JumpvexNativeBridge.COINCIDENCE_MAX_WINDOW,
                minImpactPerc = 0.015f,
                minWhooshPerc = 0.003f
            )
        ) {
            impPerc = subBandStateBuf.getFloat(JumpvexNativeBridge.SUBBAND_STATE_OUT_IMPACT_OFFSET)
            whoPerc = subBandStateBuf.getFloat(JumpvexNativeBridge.SUBBAND_STATE_OUT_WHOOSH_OFFSET)
            rawCoincident = subBandStateBuf.getFloat(JumpvexNativeBridge.SUBBAND_STATE_OUT_GATED_OFFSET)
        }

        // [SIG-12] Path B: Decoupled Broadband Airborne Whoosh (SFM-gated) for DU/TU whips & soft-mat jumps.
        // Narrowband tonal shouts/whistles have SFM < 0.15 and are strictly rejected; low-level wind is
        // rejected by both meanWhooshLin and whoPerc floors plus the adaptive noise floor.
        val decoupledWhoosh = if (
            hadPrev &&
            sfmWhoosh >= SFM_BROADBAND_THRESHOLD &&
            whoPerc >= DECOUPLED_WHOOSH_MIN_PERC &&
            meanWhooshLin >= DECOUPLED_WHOOSH_MIN_LIN_MAG
        ) {
            val sfmGain = ((sfmWhoosh - SFM_BROADBAND_THRESHOLD) / (1f - SFM_BROADBAND_THRESHOLD)).coerceIn(0f, 1f)
            whoPerc * (0.55f + 0.45f * sfmGain)
        } else {
            0f
        }
        val rawDualPath = max(rawCoincident, decoupledWhoosh)

        // [SIG-03] 2-second adaptive noise floor estimation & wind gust suppression
        val rawFloorSignal = if (hadPrev) max(rawDualPath, 0.35f * (impPerc + whoPerc)) else 0f
        val floorSignal = if (rawFloorSignal.isFinite()) rawFloorSignal else 0f
        val curThresh = if (noiseFloorSamplesSeen == 0) 0f else (noiseFloorMean + 3.0f * noiseFloorDevEma).coerceAtLeast(0f)
        val isTransientSpike = noiseFloorSamplesSeen >= 25 && floorSignal > (curThresh * 2.5f + 0.05f)
        if (hadPrev && !isTransientSpike && !skipNoiseFloorUpdate && floorSignal.isFinite()) {
            if (noiseFloorSamplesSeen < noiseFloorCalibFrames) {
                val nSeen = (noiseFloorSamplesSeen + 1).toFloat()
                val delta = floorSignal - noiseFloorMean
                noiseFloorMean += delta / nSeen
                val dev = abs(floorSignal - noiseFloorMean)
                noiseFloorDevEma += (dev - noiseFloorDevEma) / nSeen
                noiseFloorSamplesSeen++
            } else if (floorSignal <= curThresh * 1.5f + 0.01f) {
                noiseFloorMean += 0.02f * (floorSignal - noiseFloorMean)
                val dev = abs(floorSignal - noiseFloorMean)
                noiseFloorDevEma += 0.02f * (dev - noiseFloorDevEma)
            }
            // Flush IEEE-754 subnormals to zero to avoid denormal stalls on mobile CPUs.
            if (abs(noiseFloorMean) < 1e-12f) noiseFloorMean = 0f
            if (abs(noiseFloorDevEma) < 1e-12f) noiseFloorDevEma = 0f
        }
        val activeFloor = if (noiseFloorSamplesSeen == 0) 0f else (noiseFloorMean + 3.0f * noiseFloorDevEma).coerceAtLeast(0f)
        adaptiveNoiseFloorThreshold = if (abs(activeFloor) < 1e-12f) 0f else activeFloor
        val coincidentEnergy = (rawDualPath - adaptiveNoiseFloorThreshold).coerceAtLeast(0f)
        latestCoincidentJumpEnergy = coincidentEnergy

        val broadFloor = if (cntBroadLinear > 0) sumBroadLinear / cntBroadLinear else 0f
        val buzzerScore = if (peakToneLinear > 0.0012f) peakToneLinear / (broadFloor + 1e-4f) else 0f

        out.timestampMs = timestampMs
        out.mid = if (cntMid > 0) sumMid / cntMid else 0f
        out.high1 = if (cntHi1 > 0) sumHi1 / cntHi1 else 0f
        out.high2 = if (cntHi2 > 0) sumHi2 / cntHi2 else 0f
        out.wideHigh = if (cntWide > 0) sumWide / cntWide else 0f
        out.bass = bassVal
        out.tonalBuzzer = buzzerScore
        out.whooshHigh = whooshVal
        out.coincidentJumpEnergy = coincidentEnergy
        return out
    }

    internal fun pushAndEvaluateAudioOnlyForTest(sample: FluxSample): Long? = synchronized(lock) {
        val slot = acquireNextLiveSlotLocked()
        slot.timestampMs = sample.timestampMs
        slot.mid = sample.mid
        slot.high1 = sample.high1
        slot.high2 = sample.high2
        slot.wideHigh = sample.wideHigh
        slot.bass = sample.bass
        slot.tonalBuzzer = sample.tonalBuzzer
        slot.whooshHigh = sample.whooshHigh
        slot.coincidentJumpEnergy = sample.coincidentJumpEnergy
        evaluateAudioOnlyStepLocked(slot)
    }

    /**
     * Zero-GC Audio-Only v14 online onset detector (must be called while holding [lock]).
     * Gated strictly on Dual-Path SuperFlux + HPSS jump energy ([AI-06], [SIG-12]).
     */
    internal fun evaluateAudioOnlyStepLocked(sample: FluxSample): Long? {
        val jumpMs = evaluateAudioOnlyStepMsLocked(sample)
        return if (jumpMs == Long.MIN_VALUE) null else jumpMs
    }

    private fun evaluateAudioOnlyStepMsLocked(sample: FluxSample): Long {
        val curCoincident = sample.coincidentJumpEnergy
        val smoothed = 0.2f * audioOnlyPrev2Flux + 0.6f * audioOnlyPrevFlux + 0.2f * curCoincident
        val prev = audioOnlyPrevFlux
        val prev2 = audioOnlyPrev2Flux
        audioOnlyPrev2Flux = audioOnlyPrevFlux
        audioOnlyPrevFlux = curCoincident

        val totalSize = liveRingCount
        if (totalSize < 25) return Long.MIN_VALUE

        val count = min(150, totalSize)
        val startIdx = totalSize - count
        for (i in 0 until count) {
            audioFluxScratch[i] = liveRingAtLocked(startIdx + i).coincidentJumpEnergy
        }
        Arrays.sort(audioFluxScratch, 0, count)
        val midIdx = count / 2
        val rawMed = if (count % 2 == 0) {
            (audioFluxScratch[midIdx - 1] + audioFluxScratch[midIdx]) * 0.5f
        } else {
            audioFluxScratch[midIdx]
        }
        val med = rawMed + 1e-5f

        for (i in 0 until count) {
            audioFluxScratch[i] = abs(liveRingAtLocked(startIdx + i).coincidentJumpEnergy - med)
        }
        Arrays.sort(audioFluxScratch, 0, count)
        val rawMad = if (count % 2 == 0) {
            (audioFluxScratch[midIdx - 1] + audioFluxScratch[midIdx]) * 0.5f
        } else {
            audioFluxScratch[midIdx]
        }
        val mad = rawMad + 1e-5f

        val nowMs = sample.timestampMs
        if (nowMs < audioOnlyLastJumpMs) {
            audioOnlyLastJumpMs = -10_000L
            audioOnlyPendingFirstMs = Long.MIN_VALUE
            audioOnlyIntervalHead = 0
            audioOnlyIntervalCount = 0
        }
        val dt = nowMs - audioOnlyLastJumpMs
        val inBeat: Boolean
        val refractory: Long
        if (audioOnlyIntervalCount >= 3 && dt < 1500L) {
            for (i in 0 until audioOnlyIntervalCount) {
                audioIntervalSortScratch[i] = audioOnlyIntervals[i]
            }
            Arrays.sort(audioIntervalSortScratch, 0, audioOnlyIntervalCount)
            val tempo = audioIntervalSortScratch[audioOnlyIntervalCount / 2]
            refractory = max(270L, (tempo * 0.68).toLong())
            inBeat = dt in (tempo * 0.72).toLong()..(tempo * 1.28).toLong()
        } else {
            refractory = 300L
            inBeat = false
        }

        val zThresh = if (inBeat) 5.5f else 8.5f
        val minAbs = if (inBeat) 0.015f else 0.025f
        val isLocalPeak = prev >= prev2 && prev > smoothed

        if (isLocalPeak && prev > max(minAbs, med + zThresh * mad) && (prev / med) >= 2.2f) {
            if (dt >= refractory) {
                val pending = audioOnlyPendingFirstMs
                return if (pending != Long.MIN_VALUE && (nowMs - pending) in 260L..850L) {
                    recordAudioInterval(nowMs - pending)
                    audioOnlyPendingFirstMs = Long.MIN_VALUE
                    audioOnlyLastJumpMs = nowMs
                    nowMs
                } else if (audioOnlyLastJumpMs > 0L && dt <= 1100L) {
                    if (dt in 260L..900L) recordAudioInterval(dt)
                    audioOnlyLastJumpMs = nowMs
                    nowMs
                } else {
                    audioOnlyPendingFirstMs = nowMs
                    audioOnlyLastJumpMs = nowMs
                    Long.MIN_VALUE
                }
            }
        }
        return Long.MIN_VALUE
    }

    private fun recordAudioInterval(dt: Long) {
        audioOnlyIntervals[audioOnlyIntervalHead] = dt
        audioOnlyIntervalHead = (audioOnlyIntervalHead + 1) % audioOnlyIntervals.size
        if (audioOnlyIntervalCount < audioOnlyIntervals.size) audioOnlyIntervalCount++
    }

    companion object {
        internal const val FIR_TAPS = 15
        internal const val FIR_HALF = FIR_TAPS / 2
        internal const val SFM_BROADBAND_THRESHOLD = 0.42f
        internal const val DECOUPLED_WHOOSH_MIN_PERC = 0.040f
        internal const val DECOUPLED_WHOOSH_MIN_LIN_MAG = 0.0020f

        internal fun finiteOrZero(v: Float): Float = if (v.isFinite()) v else 0f

        /**
         * Pre-computes a normalized 15-tap Blackman-windowed sinc FIR low-pass kernel
         * for anti-aliased decimation from [fromSr] to [toSr].
         */
        internal fun buildBlackmanSincKernel(fromSr: Int, toSr: Int): FloatArray {
            val kernel = FloatArray(FIR_TAPS)
            val safeFrom = max(1, fromSr).toDouble()
            val safeTo = max(1, toSr).toDouble()
            val fc = min(0.45 * safeTo / safeFrom, 0.45)
            var sum = 0.0
            for (n in 0 until FIR_TAPS) {
                val x = n - FIR_HALF
                val sinc = if (x == 0) {
                    2.0 * fc
                } else {
                    sin(2.0 * PI * fc * x) / (PI * x)
                }
                val w = 0.42 -
                    0.5 * cos(2.0 * PI * n / (FIR_TAPS - 1)) +
                    0.08 * cos(4.0 * PI * n / (FIR_TAPS - 1))
                val v = sinc * w
                kernel[n] = v.toFloat()
                sum += v
            }
            if (sum > 1e-9) {
                val inv = (1.0 / sum).toFloat()
                for (n in 0 until FIR_TAPS) {
                    kernel[n] *= inv
                }
            } else {
                kernel[FIR_HALF] = 1f
            }
            return kernel
        }

        internal fun fftRadix2(re: FloatArray, im: FloatArray) {
            JumpvexNativeBridge.fftRadix2InPlace(re, im)
        }

        /**
         * [SIG-12] Anti-aliased 15-tap Blackman-windowed sinc FIR decimation resampler preventing
         * >8 kHz cymbals/hi-hats from folding into the 2.5-7.0 kHz rope-whoosh spectrum when
         * downsampling 44.1/48 kHz video audio to 16 kHz.
         */
        internal fun resampleAntiAliased(input: FloatArray, fromSr: Int, toSr: Int): FloatArray {
            if (input.isEmpty() || fromSr <= 0 || toSr <= 0) return FloatArray(0)
            val ratio = fromSr.toDouble() / toSr.toDouble()
            val outLen = (input.size / ratio).toInt().coerceAtLeast(1)
            val out = FloatArray(outLen)
            if (ratio <= 1.05) {
                for (i in 0 until outLen) {
                    val srcPos = i * ratio
                    val idx = srcPos.toInt().coerceIn(0, input.lastIndex)
                    val nextIdx = (idx + 1).coerceAtMost(input.lastIndex)
                    val frac = (srcPos - idx).toFloat()
                    out[i] = finiteOrZero(input[idx]) * (1f - frac) + finiteOrZero(input[nextIdx]) * frac
                }
                return out
            }

            val kernel = buildBlackmanSincKernel(fromSr, toSr)
            val lastIdx = input.lastIndex
            for (i in 0 until outLen) {
                val center = (i * ratio).toInt().coerceIn(0, lastIdx)
                var sum = 0f
                var wSum = 0f
                for (tap in 0 until FIR_TAPS) {
                    val k = (center + tap - FIR_HALF).coerceIn(0, lastIdx)
                    val w = kernel[tap]
                    sum += finiteOrZero(input[k]) * w
                    wSum += w
                }
                out[i] = if (wSum > 0f && sum.isFinite()) sum / wSum else finiteOrZero(input[center])
            }
            return out
        }

        fun median(values: List<Float>): Float {
            if (values.isEmpty()) return 0f
            val arr = FloatArray(values.size)
            for (i in values.indices) arr[i] = values[i]
            Arrays.sort(arr)
            val mid = arr.size / 2
            return if (arr.size % 2 == 0) (arr[mid - 1] + arr[mid]) * 0.5f else arr[mid]
        }

        fun percentile(values: List<Float>, p: Float): Float {
            if (values.isEmpty()) return 0f
            val arr = FloatArray(values.size)
            for (i in values.indices) arr[i] = values[i]
            Arrays.sort(arr)
            val idx = ((p / 100f) * arr.lastIndex).toInt().coerceIn(0, arr.lastIndex)
            return arr[idx]
        }

        fun medianLong(values: List<Long>): Long {
            if (values.isEmpty()) return 0L
            val arr = LongArray(values.size)
            for (i in values.indices) arr[i] = values[i]
            Arrays.sort(arr)
            return arr[arr.size / 2]
        }
    }
}
