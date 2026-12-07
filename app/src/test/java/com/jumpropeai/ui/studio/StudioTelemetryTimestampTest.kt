package com.jumpropeai.ui.studio

import com.jumpropeai.ai.TelemetryChartPoint
import org.junit.Assert.*
import org.junit.Test

class StudioTelemetryTimestampTest {
    private fun point(time: Long) = TelemetryChartPoint(time, 0f, 0f, 0f, 0f, false)

    @Test fun irregularTimestampsMapToActualTime() {
        val points = listOf(point(0), point(100), point(900), point(1000))
        assertEquals(10f, telemetryX(points[1].timeMs, 1000, 100f), .001f)
        assertEquals(90f, telemetryX(points[2].timeMs, 1000, 100f), .001f)
        assertEquals(1, nearestTelemetryIndex(points, 130))
        assertEquals(2, nearestTelemetryIndex(points, 870))
        assertEquals(0f, telemetryX(-10, 1000, 100f), 0f)
    }
}
