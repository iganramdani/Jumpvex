package com.jumpropeai.audio

import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.tan

enum class PacemakerMode(val label: String) {
    OFF("Off"),
    CADENCE_LOCK("Cadence Lock"),
    SPEED_LADDER("Speed Ladder (+15/30s)"),
    DOUBLE_UNDER_DRILL("DU Drill 1-2-3-4-WHIP")
}

/**
 * Jumpvex v6.1 / v19 / [SIG-12] - Sample-Accurate Procedural PCM Audio Pacemaker (+/-0.05 ms precision, 0 KB assets).
 *
 * Eliminates coroutine delay() jitter by writing exact silent PCM sample spans directly into the
 * hardware AudioTrack ring stream, supporting 30 up to 300 RPM freestyle cadence training
 * with optional Bluetooth TWS audio latency compensation (-300..0 ms, default -150 ms).
 *
 * [SIG-12] Acoustic Separation:
 * - Synthesizes crisp low-pass-shaped woodblock clicks strictly below 2.0 kHz (1150 Hz normal,
 *   1520 Hz accent, 2-pole Butterworth LPF at 1850 Hz) so click harmonics do not leak into the
 *   2.5-7.5 kHz airborne rope whoosh detection band.
 * - Narrows the mic echo-mute window to 35 ms (down from 140 ms) so 200-300 RPM cadence training
 *   never blinds the acoustic rope detector.
 */
class PacemakerSynthesizer(
    private val onTickPlayed: (Long) -> Unit = {},
    private val onVisualBeat: (beatIndex: Int, isAccent: Boolean, effectiveRpm: Int) -> Unit = { _, _, _ -> }
) {
    companion object {
        private const val SAMPLE_RATE = 22_050
        private const val CLICK_SAMPLES = 396 // ~18 ms crisp low-pass-shaped woodblock
        private const val CHUNK_SILENCE_MAX = 2048
        private const val VISUAL_QUEUE_CAPACITY = 8

        const val NORMAL_CLICK_FREQ_HZ = 1150.0
        const val ACCENT_CLICK_FREQ_HZ = 1520.0
        const val CLICK_LPF_CUTOFF_HZ = 1850.0
        const val CLICK_ECHO_MUTE_MS = 35L

        const val DEFAULT_BLUETOOTH_OFFSET_MS = -150
        const val MIN_BLUETOOTH_OFFSET_MS = -300
        const val MAX_BLUETOOTH_OFFSET_MS = 0

        fun clampBluetoothOffsetMs(offsetMs: Int): Int =
            offsetMs.coerceIn(MIN_BLUETOOTH_OFFSET_MS, MAX_BLUETOOTH_OFFSET_MS)

        fun computeVisualBeatDelayMs(bluetoothOffsetMs: Int): Long =
            (-clampBluetoothOffsetMs(bluetoothOffsetMs)).toLong()

        fun computeAlignedVisualTimestampMs(audioDispatchMs: Long, bluetoothOffsetMs: Int): Long =
            audioDispatchMs + computeVisualBeatDelayMs(bluetoothOffsetMs)

        fun computePeriodSamples(effectiveRpm: Int): Int {
            val safeRpm = effectiveRpm.coerceIn(30, 300)
            return max(CLICK_SAMPLES + 64, (SAMPLE_RATE * 60.0 / safeRpm).roundToInt())
        }
    }

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private var loopJob: Job? = null
    private val sessionToken = AtomicLong(0L)
    @Volatile
    private var activeTrack: AudioTrack? = null
    private val normalClickPcm: ShortArray = synthesizeClick(freqHz = NORMAL_CLICK_FREQ_HZ, decay = 9.0)
    private val accentClickPcm: ShortArray = synthesizeClick(freqHz = ACCENT_CLICK_FREQ_HZ, decay = 7.5)
    private val zeroPcm = ShortArray(CHUNK_SILENCE_MAX)

    // Bounded Zero-GC visual-beat delay queue serviced by a single reusable coroutine
    private val visualLock = Any()
    private val visualDueNs = LongArray(VISUAL_QUEUE_CAPACITY)
    private val visualBeatIndex = IntArray(VISUAL_QUEUE_CAPACITY)
    private val visualIsAccent = BooleanArray(VISUAL_QUEUE_CAPACITY)
    private val visualEffectiveRpm = IntArray(VISUAL_QUEUE_CAPACITY)
    private var visualHead = 0
    private var visualCount = 0
    private var visualBeatJob: Job? = null

    @Volatile
    var mode: PacemakerMode = PacemakerMode.OFF
        private set

    @Volatile
    var targetRpm: Int = 0
        private set

    @Volatile
    var bluetoothOffsetMs: Int = 0
        private set

    fun setBluetoothOffsetMs(offsetMs: Int) {
        bluetoothOffsetMs = clampBluetoothOffsetMs(offsetMs)
    }

    @Synchronized
    fun configure(newMode: PacemakerMode, newRpm: Int) {
        if (newMode == PacemakerMode.OFF || newRpm <= 0) {
            mode = PacemakerMode.OFF
            targetRpm = 0
            stop()
            return
        }
        mode = newMode
        targetRpm = newRpm.coerceIn(30, 300)
    }

    @Synchronized
    fun start() {
        stop()
        if (mode == PacemakerMode.OFF || targetRpm <= 0) return
        val myToken = sessionToken.incrementAndGet()
        loopJob = scope.launch(Dispatchers.IO) {
            var beatIndex = 0
            var totalFramesWritten = 0L
            if (!isActive || sessionToken.get() != myToken) return@launch
            val track = buildAudioTrack() ?: return@launch
            if (!isActive || !attachActiveTrack(myToken, track)) {
                runCatching { track.release() }
                return@launch
            }
            val streamBufferLatencyMs = ((track.bufferSizeInFrames.toLong() * 1000L) / SAMPLE_RATE.toLong())
                .coerceIn(0L, 215L)
            val alignedEchoMuteMs = (streamBufferLatencyMs + CLICK_ECHO_MUTE_MS).coerceAtMost(250L)
            try {
                track.play()
                while (isActive && sessionToken.get() == myToken && mode != PacemakerMode.OFF && targetRpm > 0) {
                    val elapsedSec = totalFramesWritten / SAMPLE_RATE.toLong()
                    val effectiveRpm = when (mode) {
                        PacemakerMode.SPEED_LADDER ->
                            (targetRpm + (elapsedSec / 30L).toInt() * 15).coerceIn(30, 300)
                        else -> targetRpm.coerceIn(30, 300)
                    }
                    if (effectiveRpm <= 0) break
                    val periodSamples = computePeriodSamples(effectiveRpm)
                    val isAccent = when (mode) {
                        PacemakerMode.DOUBLE_UNDER_DRILL -> (beatIndex % 5 == 4)
                        else -> (beatIndex % 8 == 0)
                    }
                    val pcm = if (isAccent) accentClickPcm else normalClickPcm
                    val visualDelayMs = computeVisualBeatDelayMs(bluetoothOffsetMs)
                    val currentBeat = beatIndex
                    if (visualDelayMs > 0L) {
                        enqueueVisualBeat(currentBeat, isAccent, effectiveRpm, visualDelayMs, myToken)
                    } else if (sessionToken.get() == myToken) {
                        onVisualBeat(currentBeat, isAccent, effectiveRpm)
                    }

                    val clickWritten = track.write(pcm, 0, pcm.size)
                    if (clickWritten <= 0) break
                    // [P1-15] Align echo-mute window to MODE_STREAM output buffer latency + 35 ms click decay
                    onTickPlayed(alignedEchoMuteMs)

                    var remSilence = (periodSamples - clickWritten).coerceAtLeast(0)
                    var writeFailed = false
                    while (remSilence > 0 && isActive && sessionToken.get() == myToken && mode != PacemakerMode.OFF && targetRpm > 0) {
                        val n = min(remSilence, CHUNK_SILENCE_MAX)
                        val written = track.write(zeroPcm, 0, n)
                        if (written <= 0) {
                            writeFailed = true
                            break
                        }
                        remSilence -= written
                    }
                    if (writeFailed) break

                    totalFramesWritten += periodSamples
                    beatIndex++
                }
            } catch (_: Exception) {
            } finally {
                if (sessionToken.get() == myToken) {
                    cancelVisualBeatTimer()
                }
                detachActiveTrack(track)
                runCatching { track.pause() }
                runCatching { track.flush() }
                runCatching { track.stop() }
                runCatching { track.release() }
            }
        }
    }

    @Synchronized
    private fun attachActiveTrack(token: Long, track: AudioTrack): Boolean {
        if (sessionToken.get() != token) return false
        activeTrack = track
        return true
    }

    @Synchronized
    private fun detachActiveTrack(track: AudioTrack) {
        if (activeTrack === track) {
            activeTrack = null
        }
    }

    @Synchronized
    fun stop() {
        sessionToken.incrementAndGet()
        loopJob?.cancel()
        loopJob = null
        cancelVisualBeatTimer()
        val track = activeTrack
        activeTrack = null
        if (track != null) {
            runCatching { track.stop() }
        }
    }

    @Synchronized
    fun release() {
        stop()
        scope.cancel()
    }

    private fun enqueueVisualBeat(
        beatIndex: Int,
        isAccent: Boolean,
        effectiveRpm: Int,
        delayMs: Long,
        token: Long
    ) {
        val dueNs = System.nanoTime() + delayMs * 1_000_000L
        synchronized(visualLock) {
            if (sessionToken.get() != token) return
            val tail = (visualHead + visualCount) % VISUAL_QUEUE_CAPACITY
            if (visualCount == VISUAL_QUEUE_CAPACITY) {
                visualHead = (visualHead + 1) % VISUAL_QUEUE_CAPACITY
            } else {
                visualCount++
            }
            visualDueNs[tail] = dueNs
            visualBeatIndex[tail] = beatIndex
            visualIsAccent[tail] = isAccent
            visualEffectiveRpm[tail] = effectiveRpm

            if (visualBeatJob == null) {
                visualBeatJob = scope.launch(Dispatchers.Default) {
                    runVisualBeatLoop(token)
                }
            }
        }
    }

    private suspend fun CoroutineScope.runVisualBeatLoop(token: Long) {
        try {
            while (isActive && sessionToken.get() == token && mode != PacemakerMode.OFF && targetRpm > 0) {
                var waitMs = 0L
                var hasReady = false
                var beatIdx = 0
                var accent = false
                var rpm = 0

                synchronized(visualLock) {
                    if (visualCount == 0) {
                        visualBeatJob = null
                        return
                    }
                    val nowNs = System.nanoTime()
                    val dueNs = visualDueNs[visualHead]
                    val remainingNs = dueNs - nowNs
                    if (remainingNs <= 0L) {
                        beatIdx = visualBeatIndex[visualHead]
                        accent = visualIsAccent[visualHead]
                        rpm = visualEffectiveRpm[visualHead]
                        visualHead = (visualHead + 1) % VISUAL_QUEUE_CAPACITY
                        visualCount--
                        hasReady = true
                    } else {
                        waitMs = ((remainingNs + 999_999L) / 1_000_000L).coerceIn(1L, 300L)
                    }
                }

                if (hasReady) {
                    if (isActive && sessionToken.get() == token && mode != PacemakerMode.OFF && targetRpm > 0) {
                        onVisualBeat(beatIdx, accent, rpm)
                    }
                } else {
                    delay(waitMs)
                }
            }
        } finally {
            synchronized(visualLock) {
                if (visualBeatJob === coroutineContext[Job]) {
                    visualHead = 0
                    visualCount = 0
                    visualBeatJob = null
                }
            }
        }
    }

    private fun cancelVisualBeatTimer() {
        synchronized(visualLock) {
            visualBeatJob?.cancel()
            visualBeatJob = null
            visualHead = 0
            visualCount = 0
        }
    }

    private fun buildAudioTrack(): AudioTrack? = runCatching {
        val minBuf = AudioTrack.getMinBufferSize(
            SAMPLE_RATE,
            AudioFormat.CHANNEL_OUT_MONO,
            AudioFormat.ENCODING_PCM_16BIT
        ).coerceAtLeast(SAMPLE_RATE / 4)
        AudioTrack.Builder()
            .setAudioAttributes(
                AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_ASSISTANCE_SONIFICATION)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SONIFICATION)
                    .build()
            )
            .setAudioFormat(
                AudioFormat.Builder()
                    .setSampleRate(SAMPLE_RATE)
                    .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                    .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                    .build()
            )
            .setBufferSizeInBytes(minBuf)
            .setTransferMode(AudioTrack.MODE_STREAM)
            .build()
    }.getOrNull()

    /**
     * Synthesizes a band-limited woodblock click strictly below 2.0 kHz:
     * - Fundamental (1150 Hz normal / 1520 Hz accent) + sub-body (0.5x) + warm upper body (1.2x, <= 1824 Hz)
     * - Raised-cosine 1.5 ms attack ramp to prevent broadband step transients above 2.5 kHz
     * - 2-pole Butterworth low-pass filter at 1850 Hz to attenuate upper harmonics out of the rope whoosh band
     */
    private fun synthesizeClick(freqHz: Double, decay: Double): ShortArray {
        val out = ShortArray(CLICK_SAMPLES)
        val attackSamples = max(1, (SAMPLE_RATE * 0.0015).roundToInt())
        val k = tan(PI * CLICK_LPF_CUTOFF_HZ / SAMPLE_RATE.toDouble())
        val norm = 1.0 / (1.0 + sqrt(2.0) * k + k * k)
        val b0 = k * k * norm
        val b1 = 2.0 * b0
        val b2 = b0
        val a1 = 2.0 * (k * k - 1.0) * norm
        val a2 = (1.0 - sqrt(2.0) * k + k * k) * norm
        var z1 = 0.0
        var z2 = 0.0

        for (i in 0 until CLICK_SAMPLES) {
            val t = i.toDouble() / SAMPLE_RATE.toDouble()
            val attack = if (i < attackSamples) {
                0.5 * (1.0 - cos(PI * i.toDouble() / attackSamples.toDouble()))
            } else {
                1.0
            }
            val env = attack * exp(-decay * i.toDouble() / CLICK_SAMPLES.toDouble())
            val wave = sin(2.0 * PI * freqHz * t) * 0.72 +
                sin(2.0 * PI * (freqHz * 0.5) * t) * 0.16 +
                sin(2.0 * PI * (freqHz * 1.2) * t) * 0.12
            val x = wave * env
            val y = b0 * x + z1
            z1 = b1 * x - a1 * y + z2
            z2 = b2 * x - a2 * y
            out[i] = (y * 23_500.0).roundToInt().coerceIn(-32767, 32767).toShort()
        }
        return out
    }
}
