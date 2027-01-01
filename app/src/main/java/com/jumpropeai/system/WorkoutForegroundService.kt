package com.jumpropeai.system

import android.Manifest
import android.annotation.SuppressLint
import android.app.ActivityManager
import android.app.ForegroundServiceStartNotAllowedException
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import android.util.Log
import androidx.core.app.NotificationCompat
import androidx.core.content.ContextCompat
import com.jumpropeai.ui.SensorMode

/**
 * [UI-11] Minimal Foreground Service protecting active Jumpvex live sessions
 * (Audio-Only / Pocket IMU / Screen-Off Eco) from MIUI/HyperOS and Android 14+ background kills.
 */
class WorkoutForegroundService : Service() {

    companion object {
        private const val TAG = "WorkoutForegroundSvc"
        private const val CHANNEL_ID = "jumpvex_active_workout"
        private const val NOTIFICATION_ID = 4109
        private const val WAKE_LOCK_TAG = "Jumpvex:WorkoutWakeLock"
        private const val WAKE_LOCK_TIMEOUT_MS = 2L * 60L * 60L * 1000L
        const val EXTRA_SENSOR_MODE = "com.jumpropeai.extra.SENSOR_MODE"

        /**
         * Resolves the minimal Foreground Service type bitmask strictly required by [sensorMode]
         * and currently granted permissions.
         *
         * - `AUDIO_ONLY` never declares `CAMERA`, even if `CAMERA` permission is granted.
         * - `CAMERA_ONLY` never declares `MICROPHONE`.
         * - `POCKET_IMU` uses `FOREGROUND_SERVICE_TYPE_HEALTH` on API 34+ (backed by manifest
         *   `HIGH_SAMPLING_RATE_SENSORS`) and untyped `0` on API 30-33, without requiring
         *   `CAMERA` or `RECORD_AUDIO`.
         */
        @SuppressLint("InlinedApi")
        fun resolveServiceType(
            sensorMode: SensorMode,
            hasCameraPermission: Boolean,
            hasAudioPermission: Boolean,
            sdkInt: Int = Build.VERSION.SDK_INT
        ): Int {
            if (sdkInt < Build.VERSION_CODES.R) return 0
            var serviceType = 0
            when (sensorMode) {
                SensorMode.FUSION -> {
                    if (hasCameraPermission) {
                        serviceType = serviceType or ServiceInfo.FOREGROUND_SERVICE_TYPE_CAMERA
                    }
                    if (hasAudioPermission) {
                        serviceType = serviceType or ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE
                    }
                }
                SensorMode.CAMERA_ONLY -> {
                    if (hasCameraPermission) {
                        serviceType = serviceType or ServiceInfo.FOREGROUND_SERVICE_TYPE_CAMERA
                    }
                }
                SensorMode.AUDIO_ONLY -> {
                    if (hasAudioPermission) {
                        serviceType = serviceType or ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE
                    }
                }
                SensorMode.POCKET_IMU -> {
                    if (sdkInt >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
                        serviceType = ServiceInfo.FOREGROUND_SERVICE_TYPE_HEALTH
                    }
                }
            }
            if (serviceType == 0 && sdkInt >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
                serviceType = ServiceInfo.FOREGROUND_SERVICE_TYPE_HEALTH
            }
            return serviceType
        }

        internal fun resolveServiceType(context: Context, sensorMode: SensorMode): Int {
            val hasCamera = ContextCompat.checkSelfPermission(
                context,
                Manifest.permission.CAMERA
            ) == PackageManager.PERMISSION_GRANTED
            val hasAudio = ContextCompat.checkSelfPermission(
                context,
                Manifest.permission.RECORD_AUDIO
            ) == PackageManager.PERMISSION_GRANTED
            return resolveServiceType(
                sensorMode = sensorMode,
                hasCameraPermission = hasCamera,
                hasAudioPermission = hasAudio,
                sdkInt = Build.VERSION.SDK_INT
            )
        }

        internal fun isForegroundStartEligible(
            serviceType: Int,
            isAppInForeground: Boolean,
            sdkInt: Int = Build.VERSION.SDK_INT
        ): Boolean {
            if (sdkInt >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE && serviceType == 0) {
                return false
            }
            if (sdkInt >= Build.VERSION_CODES.S && !isAppInForeground) {
                return false
            }
            return true
        }

        private fun isAppInForeground(): Boolean {
            return runCatching {
                val info = ActivityManager.RunningAppProcessInfo()
                ActivityManager.getMyMemoryState(info)
                info.importance <= ActivityManager.RunningAppProcessInfo.IMPORTANCE_FOREGROUND
            }.getOrDefault(true)
        }

        fun start(context: Context, sensorMode: SensorMode = SensorMode.FUSION) {
            val appContext = context.applicationContext
            val serviceType = resolveServiceType(appContext, sensorMode)
            if (!isForegroundStartEligible(serviceType, isAppInForeground(), Build.VERSION.SDK_INT)) {
                Log.w(
                    TAG,
                    "Skipping WorkoutForegroundService start: ineligible state " +
                        "(mode=$sensorMode, type=$serviceType, sdk=${Build.VERSION.SDK_INT})"
                )
                return
            }
            try {
                val intent = Intent(appContext, WorkoutForegroundService::class.java).apply {
                    putExtra(EXTRA_SENSOR_MODE, sensorMode.name)
                }
                ContextCompat.startForegroundService(appContext, intent)
            } catch (e: IllegalStateException) {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S &&
                    e is ForegroundServiceStartNotAllowedException
                ) {
                    Log.w(TAG, "ForegroundServiceStartNotAllowedException for mode=$sensorMode", e)
                } else {
                    Log.w(TAG, "Failed to start WorkoutForegroundService for mode=$sensorMode", e)
                }
            } catch (t: Throwable) {
                Log.w(TAG, "Unexpected error starting WorkoutForegroundService for mode=$sensorMode", t)
            }
        }

        fun stop(context: Context) {
            runCatching {
                val intent = Intent(context.applicationContext, WorkoutForegroundService::class.java)
                context.applicationContext.stopService(intent)
            }
        }

        private fun parseSensorMode(intent: Intent?): SensorMode {
            val raw = intent?.getStringExtra(EXTRA_SENSOR_MODE) ?: return SensorMode.POCKET_IMU
            return runCatching { SensorMode.valueOf(raw) }.getOrDefault(SensorMode.POCKET_IMU)
        }
    }

    private var wakeLock: PowerManager.WakeLock? = null

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        ensureNotificationChannel()
        val notification = buildNotification()
        val sensorMode = parseSensorMode(intent)
        val serviceType = resolveServiceType(this, sensorMode)

        val started = runCatching {
            startForegroundWithType(notification, serviceType)
        }.isSuccess

        if (!started) {
            // Satisfy Android 12+ startForeground() timeout contract with a minimal valid type
            // before calling stopSelf() to prevent ForegroundServiceDidNotStartInTimeException.
            val fallbackStarted = runCatching {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
                    if (serviceType != ServiceInfo.FOREGROUND_SERVICE_TYPE_HEALTH) {
                        startForeground(
                            NOTIFICATION_ID,
                            notification,
                            ServiceInfo.FOREGROUND_SERVICE_TYPE_HEALTH
                        )
                    } else {
                        throw IllegalStateException("Health foreground service type already failed")
                    }
                } else {
                    startForeground(NOTIFICATION_ID, notification)
                }
            }.isSuccess
            Log.w(
                TAG,
                "Primary startForeground failed (mode=$sensorMode, type=$serviceType); " +
                    "fallbackStarted=$fallbackStarted"
            )
            releaseWakeLock()
            stopSelf()
            return START_NOT_STICKY
        }

        acquireWakeLock()
        return START_NOT_STICKY
    }

    private fun startForegroundWithType(notification: Notification, serviceType: Int) {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R && serviceType != 0) {
            startForeground(NOTIFICATION_ID, notification, serviceType)
        } else {
            startForeground(NOTIFICATION_ID, notification)
        }
    }

    override fun onDestroy() {
        releaseWakeLock()
        super.onDestroy()
    }

    private fun acquireWakeLock() {
        runCatching {
            val existing = wakeLock
            if (existing != null && existing.isHeld) return
            val powerManager = getSystemService(PowerManager::class.java) ?: return
            val wl = existing ?: powerManager.newWakeLock(
                PowerManager.PARTIAL_WAKE_LOCK,
                WAKE_LOCK_TAG
            ).apply {
                setReferenceCounted(false)
                wakeLock = this
            }
            wl.acquire(WAKE_LOCK_TIMEOUT_MS)
        }
    }

    private fun releaseWakeLock() {
        runCatching {
            val wl = wakeLock
            if (wl != null && wl.isHeld) {
                wl.release()
            }
        }
        wakeLock = null
    }

    private fun ensureNotificationChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val manager = getSystemService(NotificationManager::class.java) ?: return
            if (manager.getNotificationChannel(CHANNEL_ID) == null) {
                val channel = NotificationChannel(
                    CHANNEL_ID,
                    "Active Jumpvex Workout",
                    NotificationManager.IMPORTANCE_LOW
                ).apply {
                    description = "Keeps live jump counting active while the screen is dimmed or locked."
                }
                manager.createNotificationChannel(channel)
            }
        }
    }

    private fun buildNotification(): Notification =
        NotificationCompat.Builder(this, CHANNEL_ID)
            .setContentTitle("Jumpvex Workout Active")
            .setContentText("Live jump counting & telemetry running")
            .setSmallIcon(android.R.drawable.ic_media_play)
            .setOngoing(true)
            .setSilent(true)
            .build()
}
