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
import androidx.core.app.NotificationCompat
import androidx.core.content.ContextCompat

/**
 * [UI-11] Minimal Foreground Service protecting active Jumpvex live sessions
 * (Audio-Only / Pocket IMU / Screen-Off Eco) from MIUI/HyperOS & Android 14+ background kills.
 */
class WorkoutForegroundService : Service() {

    companion object {
        private const val CHANNEL_ID = "jumpvex_active_workout"
        private const val NOTIFICATION_ID = 4109

        fun start(context: Context) {
            runCatching {
                val intent = Intent(context.applicationContext, WorkoutForegroundService::class.java)
                ContextCompat.startForegroundService(context.applicationContext, intent)
            }
        }

        fun stop(context: Context) {
            runCatching {
                val intent = Intent(context.applicationContext, WorkoutForegroundService::class.java)
                context.applicationContext.stopService(intent)
            }
        }
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        ensureNotificationChannel()
        val notification = buildNotification()
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            var serviceType = 0
            if (ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) ==
                PackageManager.PERMISSION_GRANTED
            ) {
                serviceType = serviceType or ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE
            }
            if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) ==
                PackageManager.PERMISSION_GRANTED
            ) {
                serviceType = serviceType or ServiceInfo.FOREGROUND_SERVICE_TYPE_CAMERA
            }
            if (serviceType == 0 && Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
                stopSelf()
                return START_NOT_STICKY
            }
            runCatching {
                if (serviceType != 0) {
                    startForeground(NOTIFICATION_ID, notification, serviceType)
                } else {
                    startForeground(NOTIFICATION_ID, notification)
                }
            }.onFailure {
                stopSelf()
                return START_NOT_STICKY
            }
        } else {
            runCatching {
                startForeground(NOTIFICATION_ID, notification)
            }.onFailure {
                stopSelf()
                return START_NOT_STICKY
            }
        }
        return START_NOT_STICKY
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
