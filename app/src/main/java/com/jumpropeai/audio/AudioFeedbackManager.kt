package com.jumpropeai.audio

import android.content.Context
import android.media.AudioManager
import android.media.ToneGenerator
import android.speech.tts.TextToSpeech
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean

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
}

/**
 * Provides real-time audio cues (jump tick beeps, touchless gesture confirmation, HIIT phase tones,
 * and International English Text-to-Speech voice coaching).
 */
class AudioFeedbackManager(context: Context) {

    private val released = AtomicBoolean(false)

    @Volatile
    private var tts: TextToSpeech? = null

    @Volatile
    private var isTtsReady = false

    private val toneGenerator: ToneGenerator? = runCatching {
        ToneGenerator(AudioManager.STREAM_MUSIC, 65)
    }.getOrNull()

    init {
        tts = TextToSpeech(context.applicationContext) { status ->
            if (released.get()) return@TextToSpeech
            if (status == TextToSpeech.SUCCESS) {
                val engine = tts ?: return@TextToSpeech
                val result = engine.setLanguage(Locale.US)
                if (result == TextToSpeech.LANG_MISSING_DATA || result == TextToSpeech.LANG_NOT_SUPPORTED) {
                    engine.setLanguage(Locale.getDefault())
                }
                engine.setSpeechRate(1.08f)
                if (!released.get()) {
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
                speak("Go!")
            }

            is AudioCue.GestureTriggered -> {
                playTone(ToneGenerator.TONE_PROP_ACK, 150)
                speak(if (cue.starting) "Ready!" else "Paused")
            }

            is AudioCue.Milestone -> {
                playTone(ToneGenerator.TONE_PROP_BEEP2, 120)
                speak("${cue.count} jumps!")
            }

            is AudioCue.HiitWorkStart -> {
                playTone(ToneGenerator.TONE_PROP_ACK, 180)
                speak("Round ${cue.round}, jump!")
            }

            AudioCue.HiitRestStart -> {
                playTone(ToneGenerator.TONE_PROP_NACK, 200)
                speak("Rest")
            }

            AudioCue.CountdownTick -> {
                playTone(ToneGenerator.TONE_CDMA_PIP, 75)
            }

            is AudioCue.WorkoutCompleted -> {
                playTone(ToneGenerator.TONE_PROP_BEEP2, 260)
                speak("Workout complete! ${cue.totalJumps} jumps. Great job!")
            }

            is AudioCue.TrackingLost -> {
                playTone(ToneGenerator.TONE_PROP_NACK, 120)
                speak(cue.message)
            }
        }
    }

    private fun playTone(toneType: Int, durationMs: Int) {
        if (released.get()) return
        runCatching { toneGenerator?.startTone(toneType, durationMs) }
    }

    private fun speak(text: String) {
        if (!isTtsReady || released.get()) return
        val engine = tts ?: return
        runCatching {
            engine.speak(text, TextToSpeech.QUEUE_FLUSH, null, "jumpvex_${System.currentTimeMillis()}")
        }
    }

    fun release() {
        if (!released.compareAndSet(false, true)) return
        isTtsReady = false
        val engine = tts
        tts = null
        runCatching { engine?.stop() }
        runCatching { engine?.shutdown() }
        runCatching { toneGenerator?.release() }
    }
}
