package com.jumpropeai

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.viewModels
import com.jumpropeai.ui.JumpRopeScreen
import com.jumpropeai.ui.JumpRopeViewModel
import com.jumpropeai.ui.theme.JumpRopeAITheme

class MainActivity : ComponentActivity() {

    private val viewModel: JumpRopeViewModel by viewModels()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()

        setContent {
            JumpRopeAITheme {
                JumpRopeScreen(viewModel = viewModel)
            }
        }
    }

    override fun onStart() {
        super.onStart()
        viewModel.onAppForegrounded()
    }

    override fun onStop() {
        super.onStop()
        if (!isChangingConfigurations) {
            // Auto-save active workout and release non-FGS background sensors cleanly
            viewModel.onAppBackgrounded()
        }
    }
}
