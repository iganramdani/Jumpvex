package com.jumpropeai.system

import android.Manifest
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
import androidx.core.app.NotificationCompat
import androidx.core.content.ContextCompat

/**
 * [UI-11] Minimal Foreground Service protecting active Jumpvex live sessions
 * (Audio-Only / Pocket IMU / Screen-Off Eco) from MIUI/HyperOS and Android 14+ background kills.
 */
class WorkoutForegroundService : Service() {

    companion object {
        private const val CHANNEL_ID = "jumpvex_active_workout"
        private const val NOTIFICATION_ID = 4109
        private const val WAKE_LOCK_TAG = "Jumpvex:WorkoutWakeLock"
        private const val WAKE_LOCK_TIMEOUT_MS = 2L * 60L * 60L * 1000L

        private fun resolveServiceType(context: Context): Int {
            if (Build.VERSION.SDK_INT < Build.VERSION_CODES.R) return 0
            var serviceType = 0
            if (ContextCompat.checkSelfPermission(context, Manifest.permission.RECORD_AUDIO) ==
                PackageManager.PERMISSION_GRANTED
            ) {
                serviceType = serviceType or ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE
            }
            if (ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) ==
                PackageManager.PERMISSION_GRANTED
            ) {
                serviceType = serviceType or ServiceInfo.FOREGROUND_SERVICE_TYPE_CAMERA
            }
            return serviceType
        }

        fun start(context: Context) {
            val appContext = context.applicationContext
            // On Android 14+ (API 34+), camera|microphone foreground services require at least one
            // matching runtime permission before calling startForegroundService(), otherwise calling
            // stopSelf() without startForeground() triggers ForegroundServiceDidNotStartInTimeException.
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE &&
                resolveServiceType(appContext) == 0
            ) {
                return
            }
            runCatching {
                val intent = Intent(appContext, WorkoutForegroundService::class.java)
                ContextCompat.startForegroundService(appContext, intent)
            }
        }

        fun stop(context: Context) {
            runCatching {
                val intent = Intent(context.applicationContext, WorkoutForegroundService::class.java)
                context.applicationContext.stopService(intent)
            }
        }
    }

    private var wakeLock: PowerManager.WakeLock? = null

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        ensureNotificationChannel()
        val notification = buildNotification()
        val started = runCatching {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                val serviceType = resolveServiceType(this)
                if (serviceType != 0) {
                    startForeground(NOTIFICATION_ID, notification, serviceType)
                } else {
                    startForeground(NOTIFICATION_ID, notification)
                }
            } else {
                startForeground(NOTIFICATION_ID, notification)
            }
        }.isSuccess

        if (!started) {
            releaseWakeLock()
            stopSelf()
            return START_NOT_STICKY
        }

        acquireWakeLock()
        return START_NOT_STICKY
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
