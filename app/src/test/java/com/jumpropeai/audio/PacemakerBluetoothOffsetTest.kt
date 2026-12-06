package com.jumpropeai.audio

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class PacemakerBluetoothOffsetTest {

    @Test
    fun defaultBluetoothOffsetCompensates150MsTwsLagToZeroVisualError() {
        val synth = PacemakerSynthesizer()
        assertEquals(0, synth.bluetoothOffsetMs)
        assertEquals(-150, PacemakerSynthesizer.DEFAULT_BLUETOOTH_OFFSET_MS)

        synth.setBluetoothOffsetMs(PacemakerSynthesizer.DEFAULT_BLUETOOTH_OFFSET_MS)
        assertEquals(-150, synth.bluetoothOffsetMs)

        val delayMs = PacemakerSynthesizer.computeVisualBeatDelayMs(synth.bluetoothOffsetMs)
        assertEquals(150L, delayMs)

        val audioDispatchMs = 1_000L
        val perceivedEarArrivalMs = audioDispatchMs + 150L
        val alignedVisualMs = PacemakerSynthesizer.computeAlignedVisualTimestampMs(
            audioDispatchMs = audioDispatchMs,
            bluetoothOffsetMs = synth.bluetoothOffsetMs
        )
        assertEquals(
            "Aligned visual beat timestamp must match 150 ms TWS ear arrival with 0 ms error",
            perceivedEarArrivalMs,
            alignedVisualMs
        )
    }

    @Test
    fun clampsBluetoothOffsetStrictlyWithinMinus300To0Ms() {
        val synth = PacemakerSynthesizer()
        synth.setBluetoothOffsetMs(-999)
        assertEquals(PacemakerSynthesizer.MIN_BLUETOOTH_OFFSET_MS, synth.bluetoothOffsetMs)
        assertEquals(-300, synth.bluetoothOffsetMs)
        assertEquals(300L, PacemakerSynthesizer.computeVisualBeatDelayMs(-999))

        synth.setBluetoothOffsetMs(+120)
        assertEquals(PacemakerSynthesizer.MAX_BLUETOOTH_OFFSET_MS, synth.bluetoothOffsetMs)
        assertEquals(0, synth.bluetoothOffsetMs)
        assertEquals(0L, PacemakerSynthesizer.computeVisualBeatDelayMs(+120))
    }

    @Test
    fun maintainsSampleAccuratePeriodAcross100To500SpmIjrcTempos() {
        // 500 SPM = 0.120s = 2646 samples @ 22,050 Hz
        val samples500 = PacemakerSynthesizer.computePeriodSamples(500)
        assertEquals(2646, samples500)

        // 420 SPM = 60/420 * 22050 = 3150 samples @ 22,050 Hz
        val samples420 = PacemakerSynthesizer.computePeriodSamples(420)
        assertEquals(3150, samples420)

        // 100 SPM = 0.600s = 13230 samples @ 22,050 Hz
        val samples100 = PacemakerSynthesizer.computePeriodSamples(100)
        assertEquals(13230, samples100)

        val synth = PacemakerSynthesizer()
        synth.configure(PacemakerMode.IJRC_SPRINT, 420)
        assertEquals(420, synth.targetRpm)
        assertTrue(samples500 < samples420 && samples420 < samples100)
    }
}
