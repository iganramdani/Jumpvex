package com.jumpropeai.audio

import android.content.Context
import android.media.AudioAttributes
import android.media.AudioFocusRequest
import android.media.AudioManager
import android.media.ToneGenerator
import android.os.Build
import android.os.SystemClock
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong

enum class VoiceCuePriority(val level: Int) {
    FORM_CUE(1),
    COMBO_MILESTONE(2),
    TRIP_AUTOPSY(3),
    SESSION_CRITICAL(4)
}

sealed interface AudioCue {
    data object JumpTick : AudioCue
    data object SessionStart : AudioCue
    data class GestureTriggered(val starting: Boolean) : AudioCue
    data class Milestone(val count: Int) : AudioCue
    data class HiitWorkStart(val round: Int) : AudioCue
    data object HiitRestStart : AudioCue
    data object CountdownTick : AudioCue
    data class WorkoutCompleted(val totalJumps: Int) : AudioCue
    data class TrackingLost(val message: String) : AudioCue
    data class TripAutopsy(val causeHint: String, val comboBeforeTrip: Int = 0) : AudioCue
    data class ComboMilestone(val trickName: String, val comboCount: Int) : AudioCue
    data class FormCue(val message: String) : AudioCue
}

/**
 * Provides real-time audio cues (jump tick beeps, touchless gesture confirmation, HIIT phase tones,
 * and Priority-Gated Live Freestyle Voice Coach with transient music ducking).
 *
 * Thread-safe and Zero-GC on the hot coaching path: reuses pre-built [AudioFocusRequest],
 * [AudioAttributes], and a lock-guarded single-slot priority queue with cooldown gating.
 */
class AudioFeedbackManager(context: Context) {

    private val appContext = context.applicationContext
    private val released = AtomicBoolean(false)
    private val hasAudioFocus = AtomicBoolean(false)
    private val utteranceSeq = AtomicLong(0L)
    private val coachLock = Any()

    @Volatile
    private var tts: TextToSpeech? = null

    @Volatile
    private var isTtsReady = false

    @Volatile
    private var isSpeaking = false

    @Volatile
    private var activeSpeechPriority = 0

    @Volatile
    private var activeUtteranceId: String? = null

    // Lock-guarded cooldown timestamps and single-slot pending priority queue (Zero-GC)
    private var lastFormCueMs = 0L
    private var lastComboCueMs = 0L
    private var lastTripCueMs = 0L
    private var speechStartedMs = 0L
    private var pendingText: String? = null
    private var pendingPriority = 0
    private var pendingEnqueuedMs = 0L

    private val audioManager: AudioManager? = runCatching {
        appContext.getSystemService(Context.AUDIO_SERVICE) as? AudioManager
    }.getOrNull()

    private val focusChangeListener = AudioManager.OnAudioFocusChangeListener { focusChange ->
        when (focusChange) {
            AudioManager.AUDIOFOCUS_LOSS,
            AudioManager.AUDIOFOCUS_LOSS_TRANSIENT,
            AudioManager.AUDIOFOCUS_LOSS_TRANSIENT_CAN_DUCK -> {
                synchronized(coachLock) {
                    hasAudioFocus.set(false)
                }
            }
        }
    }

    private val speechAudioAttributes: AudioAttributes = AudioAttributes.Builder()
        .setUsage(AudioAttributes.USAGE_ASSISTANT)
        .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
        .build()

    private val duckFocusRequest: AudioFocusRequest? = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
        AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT_MAY_DUCK)
            .setAudioAttributes(speechAudioAttributes)
            .setAcceptsDelayedFocusGain(false)
            .setWillPauseWhenDucked(false)
            .setOnAudioFocusChangeListener(focusChangeListener)
            .build()
    } else {
        null
    }

    private val toneGenerator: ToneGenerator? = runCatching {
        ToneGenerator(AudioManager.STREAM_MUSIC, 65)
    }.getOrNull()

    private val utteranceListener = object : UtteranceProgressListener() {
        override fun onStart(utteranceId: String?) {
            synchronized(coachLock) {
                if (!released.get() && utteranceId != null && utteranceId == activeUtteranceId) {
                    isSpeaking = true
                }
            }
        }

        override fun onDone(utteranceId: String?) {
            onUtteranceFinished(utteranceId)
        }

        @Deprecated("Deprecated in Java")
        override fun onError(utteranceId: String?) {
            onUtteranceFinished(utteranceId)
        }

        override fun onError(utteranceId: String?, errorCode: Int) {
            onUtteranceFinished(utteranceId)
        }

        override fun onStop(utteranceId: String?, interrupted: Boolean) {
            // Safe even when interrupted=true because activeUtteranceId is updated atomically
            // under coachLock before QUEUE_FLUSH, so preempted utterances will not match.
            onUtteranceFinished(utteranceId)
        }
    }

    init {
        tts = TextToSpeech(appContext) { status ->
            if (status != TextToSpeech.SUCCESS) return@TextToSpeech
            synchronized(coachLock) {
                if (released.get()) return@synchronized
                val engine = tts ?: return@synchronized
                val ok = runCatching {
                    val result = engine.setLanguage(Locale.US)
                    if (result == TextToSpeech.LANG_MISSING_DATA || result == TextToSpeech.LANG_NOT_SUPPORTED) {
                        engine.setLanguage(Locale.getDefault())
                    }
                    engine.setSpeechRate(1.08f)
                    engine.setAudioAttributes(speechAudioAttributes)
                    engine.setOnUtteranceProgressListener(utteranceListener)
                }.isSuccess
                if (ok && !released.get()) {
                    isTtsReady = true
                }
            }
        }
    }

    fun play(cue: AudioCue, enabled: Boolean) {
        if (!enabled || released.get()) return
        when (cue) {
            AudioCue.JumpTick -> {
                playTone(ToneGenerator.TONE_PROP_BEEP, 35)
            }

            AudioCue.SessionStart -> {
                playTone(ToneGenerator.TONE_PROP_ACK, 120)
                speakWithPriority("Go!", VoiceCuePriority.SESSION_CRITICAL)
            }

            is AudioCue.GestureTriggered -> {
                playTone(ToneGenerator.TONE_PROP_ACK, 150)
                speakWithPriority(
                    if (cue.starting) "Ready!" else "Paused",
                    VoiceCuePriority.SESSION_CRITICAL
                )
            }

            is AudioCue.Milestone -> {
                playTone(ToneGenerator.TONE_PROP_BEEP2, 120)
                speakWithPriority("${cue.count} jumps!", VoiceCuePriority.COMBO_MILESTONE)
            }

            is AudioCue.HiitWorkStart -> {
                playTone(ToneGenerator.TONE_PROP_ACK, 180)
                speakWithPriority("Round ${cue.round}, jump!", VoiceCuePriority.SESSION_CRITICAL)
            }

            AudioCue.HiitRestStart -> {
                playTone(ToneGenerator.TONE_PROP_NACK, 200)
                speakWithPriority("Rest", VoiceCuePriority.SESSION_CRITICAL)
            }

            AudioCue.CountdownTick -> {
                playTone(ToneGenerator.TONE_CDMA_PIP, 75)
            }

            is AudioCue.WorkoutCompleted -> {
                playTone(ToneGenerator.TONE_PROP_BEEP2, 260)
                speakWithPriority(
                    "Workout complete! ${cue.totalJumps} jumps. Great job!",
                    VoiceCuePriority.SESSION_CRITICAL
                )
            }

            is AudioCue.TrackingLost -> {
                playTone(ToneGenerator.TONE_PROP_NACK, 120)
                speakWithPriority(cue.message, VoiceCuePriority.SESSION_CRITICAL)
            }

            is AudioCue.TripAutopsy -> {
                playTone(ToneGenerator.TONE_PROP_NACK, 90)
                val hint = cue.causeHint.trim()
                val spoken = when {
                    hint.isNotEmpty() && cue.comboBeforeTrip >= 10 ->
                        "Trip after ${cue.comboBeforeTrip}. $hint"
                    hint.isNotEmpty() ->
                        "Trip. $hint"
                    cue.comboBeforeTrip >= 10 ->
                        "Trip after ${cue.comboBeforeTrip}. Reset rhythm."
                    else ->
                        "Trip. Reset rhythm."
                }
                speakWithPriority(spoken, VoiceCuePriority.TRIP_AUTOPSY)
            }

            is AudioCue.ComboMilestone -> {
                playTone(ToneGenerator.TONE_PROP_BEEP2, 110)
                val cleanTrick = cue.trickName.trim()
                val spoken = if (cleanTrick.isNotEmpty()) {
                    "${cue.comboCount} $cleanTrick combo!"
                } else {
                    "${cue.comboCount} combo streak!"
                }
                speakWithPriority(spoken, VoiceCuePriority.COMBO_MILESTONE)
            }

            is AudioCue.FormCue -> {
                val cleanCue = cue.message.trim()
                if (cleanCue.isNotEmpty()) {
                    speakWithPriority(cleanCue, VoiceCuePriority.FORM_CUE)
                }
            }
        }
    }

    /**
     * Direct priority-gated entry point for Live Freestyle Voice Coach cues.
     */
    fun speakFreestyleCoachCue(text: String, priority: VoiceCuePriority, enabled: Boolean) {
        if (!enabled || released.get()) return
        val clean = text.trim()
        if (clean.isEmpty()) return
        speakWithPriority(clean, priority)
    }

    private fun playTone(toneType: Int, durationMs: Int) {
        if (released.get()) return
        runCatching { toneGenerator?.startTone(toneType, durationMs) }
    }

    private fun speakWithPriority(text: String, priority: VoiceCuePriority) {
        if (!isTtsReady || released.get()) return
        val nowMs = SystemClock.elapsedRealtime()
        var shouldAbandonFocus = false
        var dispatchEngine: TextToSpeech? = null
        var dispatchUtteranceId: String? = null

        synchronized(coachLock) {
            if (!isTtsReady || released.get()) return
            // Watchdog self-recovery if OEM TTS drops onDone/onError callbacks
            if (isSpeaking && speechStartedMs > 0L && (nowMs < speechStartedMs || (nowMs - speechStartedMs) >= SPEECH_WATCHDOG_MS)) {
                isSpeaking = false
                activeSpeechPriority = 0
                activeUtteranceId = null
                speechStartedMs = 0L
                shouldAbandonFocus = true
            }
            if (!passesCooldownLocked(priority, nowMs)) return

            if (!isSpeaking || priority.level > activeSpeechPriority) {
                val engine = tts
                if (engine != null && isTtsReady && !released.get()) {
                    recordCooldownLocked(priority, nowMs)
                    val id = "jumpvex_p${priority.level}_${utteranceSeq.incrementAndGet()}"
                    isSpeaking = true
                    activeSpeechPriority = priority.level
                    activeUtteranceId = id
                    speechStartedMs = nowMs
                    shouldAbandonFocus = false
                    if (priority == VoiceCuePriority.SESSION_CRITICAL) {
                        clearPendingLocked()
                    }
                    dispatchEngine = engine
                    dispatchUtteranceId = id
                } else {
                    shouldAbandonFocus = true
                }
            } else if (priority.level >= pendingPriority) {
                pendingText = text
                pendingPriority = priority.level
                pendingEnqueuedMs = nowMs
            }
        }

        val targetEngine = dispatchEngine
        val targetId = dispatchUtteranceId
        if (targetEngine != null && targetId != null) {
            if (!dispatchSpeakUnlocked(targetEngine, text, targetId)) {
                shouldAbandonFocus = true
            }
        }

        if (shouldAbandonFocus) {
            abandonTransientDuckFocus()
        }
    }

    private fun passesCooldownLocked(priority: VoiceCuePriority, nowMs: Long): Boolean {
        return when (priority) {
            VoiceCuePriority.SESSION_CRITICAL -> true
            VoiceCuePriority.TRIP_AUTOPSY -> lastTripCueMs == 0L || (nowMs - lastTripCueMs) >= TRIP_COOLDOWN_MS
            VoiceCuePriority.COMBO_MILESTONE -> lastComboCueMs == 0L || (nowMs - lastComboCueMs) >= COMBO_COOLDOWN_MS
            VoiceCuePriority.FORM_CUE -> lastFormCueMs == 0L || (nowMs - lastFormCueMs) >= FORM_COOLDOWN_MS
        }
    }

    private fun recordCooldownLocked(priority: VoiceCuePriority, nowMs: Long) {
        when (priority) {
            VoiceCuePriority.TRIP_AUTOPSY -> lastTripCueMs = nowMs
            VoiceCuePriority.COMBO_MILESTONE -> lastComboCueMs = nowMs
            VoiceCuePriority.FORM_CUE -> lastFormCueMs = nowMs
            VoiceCuePriority.SESSION_CRITICAL -> Unit
        }
    }

    private fun clearPendingLocked() {
        pendingText = null
        pendingPriority = 0
        pendingEnqueuedMs = 0L
    }

    private fun onUtteranceFinished(finishedUtteranceId: String?) {
        if (released.get()) {
            abandonTransientDuckFocus()
            return
        }
        val nowMs = SystemClock.elapsedRealtime()
        var shouldAbandonFocus = false
        var dispatchEngine: TextToSpeech? = null
        var dispatchText: String? = null
        var dispatchUtteranceId: String? = null

        synchronized(coachLock) {
            val currentActiveId = activeUtteranceId
            if (finishedUtteranceId == null || currentActiveId == null || finishedUtteranceId != currentActiveId) {
                return
            }
            val queued = pendingText
            val queuedPriority = pendingPriority
            val queuedAt = pendingEnqueuedMs
            clearPendingLocked()

            if (!released.get() && queued != null && (nowMs - queuedAt) <= PENDING_CUE_TTL_MS) {
                val resolved = priorityFromLevel(queuedPriority)
                val engine = tts
                if (engine != null && isTtsReady && passesCooldownLocked(resolved, nowMs)) {
                    recordCooldownLocked(resolved, nowMs)
                    val newId = "jumpvex_p${queuedPriority}_${utteranceSeq.incrementAndGet()}"
                    isSpeaking = true
                    activeSpeechPriority = queuedPriority
                    activeUtteranceId = newId
                    speechStartedMs = nowMs
                    dispatchEngine = engine
                    dispatchText = queued
                    dispatchUtteranceId = newId
                } else {
                    isSpeaking = false
                    activeSpeechPriority = 0
                    activeUtteranceId = null
                    shouldAbandonFocus = true
                }
            } else {
                isSpeaking = false
                activeSpeechPriority = 0
                activeUtteranceId = null
                shouldAbandonFocus = true
            }
        }

        val targetEngine = dispatchEngine
        val targetText = dispatchText
        val targetId = dispatchUtteranceId
        if (targetEngine != null && targetText != null && targetId != null) {
            if (!dispatchSpeakUnlocked(targetEngine, targetText, targetId)) {
                shouldAbandonFocus = true
            }
        }

        if (shouldAbandonFocus) {
            abandonTransientDuckFocus()
        }
    }

    private fun clearSpeechStateLocked(utteranceId: String) {
        if (activeUtteranceId == utteranceId) {
            isSpeaking = false
            activeSpeechPriority = 0
            activeUtteranceId = null
            speechStartedMs = 0L
        }
    }

    private fun dispatchSpeakUnlocked(engine: TextToSpeech, text: String, utteranceId: String): Boolean {
        if (!isTtsReady || released.get()) {
            val shouldAbandon = synchronized(coachLock) {
                clearSpeechStateLocked(utteranceId)
                shouldAbandonFocusAfterFailedDispatch(released.get(), isSpeaking)
            }
            return !shouldAbandon
        }
        requestTransientDuckFocus()
        val (stillCurrent, shouldAbandonIfStale) = synchronized(coachLock) {
            val current = !released.get() && isTtsReady && activeUtteranceId == utteranceId
            current to shouldAbandonFocusAfterFailedDispatch(released.get(), isSpeaking)
        }
        if (!stillCurrent) return !shouldAbandonIfStale
        val result = runCatching {
            engine.speak(text, TextToSpeech.QUEUE_FLUSH, null, utteranceId)
        }.getOrDefault(TextToSpeech.ERROR)
        if (result != TextToSpeech.SUCCESS) {
            val shouldAbandon = synchronized(coachLock) {
                clearSpeechStateLocked(utteranceId)
                shouldAbandonFocusAfterFailedDispatch(released.get(), isSpeaking)
            }
            return !shouldAbandon
        }
        return true
    }

    private fun requestTransientDuckFocus() {
        val am = audioManager ?: return
        if (released.get()) return
        if (hasAudioFocus.get()) return
        val granted = runCatching {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                val req = duckFocusRequest ?: return@runCatching AudioManager.AUDIOFOCUS_REQUEST_FAILED
                am.requestAudioFocus(req)
            } else {
                @Suppress("DEPRECATION")
                am.requestAudioFocus(
                    focusChangeListener,
                    AudioManager.STREAM_MUSIC,
                    AudioManager.AUDIOFOCUS_GAIN_TRANSIENT_MAY_DUCK
                )
            }
        }.getOrDefault(AudioManager.AUDIOFOCUS_REQUEST_FAILED)
        if (granted == AudioManager.AUDIOFOCUS_REQUEST_GRANTED) {
            hasAudioFocus.set(true)
        }
    }

    private fun abandonTransientDuckFocus() {
        if (!hasAudioFocus.compareAndSet(true, false)) return
        val am = audioManager ?: return
        runCatching {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                duckFocusRequest?.let { am.abandonAudioFocusRequest(it) }
            } else {
                @Suppress("DEPRECATION")
                am.abandonAudioFocus(focusChangeListener)
            }
        }
    }

    private fun priorityFromLevel(level: Int): VoiceCuePriority = when (level) {
        VoiceCuePriority.SESSION_CRITICAL.level -> VoiceCuePriority.SESSION_CRITICAL
        VoiceCuePriority.TRIP_AUTOPSY.level -> VoiceCuePriority.TRIP_AUTOPSY
        VoiceCuePriority.COMBO_MILESTONE.level -> VoiceCuePriority.COMBO_MILESTONE
        else -> VoiceCuePriority.FORM_CUE
    }

    fun release() {
        if (!released.compareAndSet(false, true)) return
        isTtsReady = false
        val engine: TextToSpeech?
        synchronized(coachLock) {
            isSpeaking = false
            activeSpeechPriority = 0
            activeUtteranceId = null
            speechStartedMs = 0L
            clearPendingLocked()
            engine = tts
            tts = null
        }
        runCatching { engine?.setOnUtteranceProgressListener(null) }
        runCatching { engine?.stop() }
        runCatching { engine?.shutdown() }
        abandonTransientDuckFocus()
        runCatching { toneGenerator?.release() }
    }

    companion object {
        private const val FORM_COOLDOWN_MS = 8_000L
        private const val COMBO_COOLDOWN_MS = 4_000L
        private const val TRIP_COOLDOWN_MS = 3_500L
        private const val PENDING_CUE_TTL_MS = 2_500L
        private const val SPEECH_WATCHDOG_MS = 12_000L

        internal fun shouldAbandonFocusAfterFailedDispatch(
            isReleased: Boolean,
            isSpeakingNow: Boolean
        ): Boolean = isReleased || !isSpeakingNow
    }
}
