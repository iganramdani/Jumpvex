package com.jumpropeai

import android.graphics.Color
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.viewModels
import com.jumpropeai.debug.DevBlackBox
import com.jumpropeai.ui.JumpRopeScreen
import com.jumpropeai.ui.JumpRopeViewModel
import com.jumpropeai.ui.theme.JumpRopeAITheme

class MainActivity : ComponentActivity() {

    private val viewModel: JumpRopeViewModel by viewModels()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        DevBlackBox.init(applicationContext)
        enableEdgeToEdge(
            statusBarStyle = SystemBarStyle.dark(Color.TRANSPARENT),
            navigationBarStyle = SystemBarStyle.dark(Color.TRANSPARENT)
        )

        setContent {
            JumpRopeAITheme {
                JumpRopeScreen(viewModel = viewModel)
            }
        }
    }

    override fun onStart() {
        super.onStart()
        DevBlackBox.logQuick("SYS", "lifecycle", "state", "onStart")
        viewModel.onAppForegrounded()
    }

    override fun onStop() {
        super.onStop()
        DevBlackBox.logQuick("SYS", "lifecycle", "state", "onStop", "configChange", isChangingConfigurations, urgentFlush = true)
        if (!isChangingConfigurations) {
            // Auto-save active workout and release non-FGS background sensors cleanly
            viewModel.onAppBackgrounded()
        }
    }

    @Deprecated("Overrides Android ComponentCallbacks2 memory pressure hook for dev telemetry")
    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        if (DevBlackBox.isEnabled) {
            DevBlackBox.logMemoryTrim(level)
        }
    }
}
