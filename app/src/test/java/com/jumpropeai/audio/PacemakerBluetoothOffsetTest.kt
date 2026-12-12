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
    fun maintainsSampleAccuratePeriodAcross100To300RpmTempos() {
        // 300 RPM = 0.200s = 4410 samples @ 22,050 Hz
        val samples300 = PacemakerSynthesizer.computePeriodSamples(300)
        assertEquals(4410, samples300)

        // 200 RPM = 0.300s = 6615 samples @ 22,050 Hz
        val samples200 = PacemakerSynthesizer.computePeriodSamples(200)
        assertEquals(6615, samples200)

        // 100 RPM = 0.600s = 13230 samples @ 22,050 Hz
        val samples100 = PacemakerSynthesizer.computePeriodSamples(100)
        assertEquals(13230, samples100)

        val synth = PacemakerSynthesizer()
        synth.configure(PacemakerMode.CADENCE_LOCK, 200)
        assertEquals(200, synth.targetRpm)
        assertTrue(samples300 < samples200 && samples200 < samples100)
    }
}
