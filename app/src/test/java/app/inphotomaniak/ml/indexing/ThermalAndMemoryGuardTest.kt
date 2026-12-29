package app.inphotomaniak.ml.indexing

import app.inphotomaniak.ml.host.PauseReason
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ThermalAndMemoryGuardTest {

    private val okMem = 512L * 1024L * 1024L
    private val okStorage = 512L * 1024L * 1024L
    private val lowBytes = 250L * 1024L * 1024L - 1L
    private val exactThreshold = 250L * 1024L * 1024L

    @Test
    fun api29ThermalModerateOrHigherPauses() {
        assertFalse(ThermalAndMemoryGuardEvaluator.evaluateApi29PlusThermal(0)) // NONE
        assertFalse(ThermalAndMemoryGuardEvaluator.evaluateApi29PlusThermal(1)) // LIGHT
        assertTrue(ThermalAndMemoryGuardEvaluator.evaluateApi29PlusThermal(2))  // MODERATE
        assertTrue(ThermalAndMemoryGuardEvaluator.evaluateApi29PlusThermal(3))  // SEVERE
        assertTrue(ThermalAndMemoryGuardEvaluator.evaluateApi29PlusThermal(4))  // CRITICAL
    }

    @Test
    fun api26HysteresisTripsAt400HoldsMidBandClearsAt360() {
        val (tripPause, tripLatch) = ThermalAndMemoryGuardEvaluator.evaluateApi26ThermalHysteresis(
            batteryTempTenthsC = 400,
            wasPaused = false,
        )
        assertTrue(tripPause)
        assertTrue(tripLatch)

        val (midPauseWhenLatched, midLatchWhenLatched) = ThermalAndMemoryGuardEvaluator.evaluateApi26ThermalHysteresis(
            batteryTempTenthsC = 380,
            wasPaused = true,
        )
        assertTrue(midPauseWhenLatched)
        assertTrue(midLatchWhenLatched)

        val (midPauseWhenClear, midLatchWhenClear) = ThermalAndMemoryGuardEvaluator.evaluateApi26ThermalHysteresis(
            batteryTempTenthsC = 380,
            wasPaused = false,
        )
        assertFalse(midPauseWhenClear)
        assertFalse(midLatchWhenClear)

        val (clearPause, clearLatch) = ThermalAndMemoryGuardEvaluator.evaluateApi26ThermalHysteresis(
            batteryTempTenthsC = 360,
            wasPaused = true,
        )
        assertFalse(clearPause)
        assertFalse(clearLatch)
    }

    @Test
    fun api26NullStickyIntentAllowsContinuing() {
        val (pauseWhenClear, _) = ThermalAndMemoryGuardEvaluator.evaluateApi26ThermalHysteresis(
            batteryTempTenthsC = null,
            wasPaused = false,
        )
        assertFalse(pauseWhenClear)

        val (pauseWhenLatched, latchAfterNull) = ThermalAndMemoryGuardEvaluator.evaluateApi26ThermalHysteresis(
            batteryTempTenthsC = null,
            wasPaused = true,
        )
        assertFalse(pauseWhenLatched)
        assertTrue(latchAfterNull)
    }

    @Test
    fun thermalTakesPrecedenceOverMemoryAndStorage() {
        val res = ThermalAndMemoryGuardEvaluator.evaluate(
            thermalPaused = true,
            lowMemoryFlag = true,
            availMemBytes = lowBytes,
            usableStorageBytes = lowBytes,
        )
        assertFalse(res.allowed)
        assertEquals(PauseReason.THERMAL, res.pauseReason)
    }

    @Test
    fun lowMemoryFlagOrBelow250MiBPausesWithLowMemory() {
        val flagRes = ThermalAndMemoryGuardEvaluator.evaluate(
            thermalPaused = false,
            lowMemoryFlag = true,
            availMemBytes = okMem,
            usableStorageBytes = okStorage,
        )
        assertFalse(flagRes.allowed)
        assertEquals(PauseReason.LOW_MEMORY, flagRes.pauseReason)

        val bytesRes = ThermalAndMemoryGuardEvaluator.evaluate(
            thermalPaused = false,
            lowMemoryFlag = false,
            availMemBytes = lowBytes,
            usableStorageBytes = okStorage,
        )
        assertFalse(bytesRes.allowed)
        assertEquals(PauseReason.LOW_MEMORY, bytesRes.pauseReason)

        val boundaryOk = ThermalAndMemoryGuardEvaluator.evaluate(
            thermalPaused = false,
            lowMemoryFlag = false,
            availMemBytes = exactThreshold,
            usableStorageBytes = exactThreshold,
        )
        assertTrue(boundaryOk.allowed)
        assertNull(boundaryOk.pauseReason)
    }

    @Test
    fun lowStorageBelow250MiBPausesWithStorageLow() {
        val res = ThermalAndMemoryGuardEvaluator.evaluate(
            thermalPaused = false,
            lowMemoryFlag = false,
            availMemBytes = okMem,
            usableStorageBytes = lowBytes,
        )
        assertFalse(res.allowed)
        assertEquals(PauseReason.STORAGE_LOW, res.pauseReason)
    }
}
