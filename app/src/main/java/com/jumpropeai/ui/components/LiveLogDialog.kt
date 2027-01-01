package com.jumpropeai.ui.components

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.defaultMinSize
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.ContentCopy
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material.icons.rounded.Share
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.platform.LocalContext
import com.jumpropeai.debug.DevBlackBox
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import com.jumpropeai.ui.theme.DeepMidnight
import com.jumpropeai.ui.theme.IceMint
import com.jumpropeai.ui.theme.IceMintSoft
import com.jumpropeai.ui.theme.MidnightBorder
import com.jumpropeai.ui.theme.MidnightSurface
import com.jumpropeai.ui.theme.TextPrimary
import com.jumpropeai.ui.theme.TextSecondary
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * Jumpvex v8.2 — Virtualized Full Live Diagnostic Log Dialog.
 *
 * Reads the capped tail (up to 5,000 lines / <= 1 MB) on Dispatchers.IO via [loadTailLines]
 * and renders inside a LazyColumn with stable keys so mid-tier devices stay jank-free.
 */
@Composable
fun LiveLogDialog(
    isSessionRunning: Boolean,
    loggedRowCount: Int,
    loadTailLines: suspend () -> List<String>,
    onShareLogFile: () -> Unit,
    onDismiss: () -> Unit
) {
    val clipboard = LocalClipboardManager.current
    val listState = rememberLazyListState()
    val coroutineScope = rememberCoroutineScope()
    var lines by remember { mutableStateOf<List<String>>(emptyList()) }
    var autoScroll by remember { mutableStateOf(true) }
    var refreshNonce by remember { mutableIntStateOf(0) }
    var copiedBanner by remember { mutableStateOf(false) }
    var blackBoxStatus by remember { mutableStateOf<String?>(null) }
    var isBlackBoxBusy by remember { mutableStateOf(false) }
    val dialogContext = LocalContext.current

    LaunchedEffect(refreshNonce, isSessionRunning) {
        suspend fun pollOnce() {
            try {
                lines = loadTailLines()
                if (autoScroll && lines.isNotEmpty()) {
                    listState.scrollToItem(lines.lastIndex)
                }
            } catch (ce: CancellationException) {
                throw ce
            } catch (_: Throwable) {
                // Keep polling alive across transient file rotation/read errors
            }
        }
        pollOnce()
        while (isSessionRunning) {
            delay(1_000L)
            pollOnce()
        }
    }

    Dialog(
        onDismissRequest = onDismiss,
        properties = DialogProperties(usePlatformDefaultWidth = false)
    ) {
        Surface(
            shape = RoundedCornerShape(22.dp),
            color = MidnightSurface,
            border = BorderStroke(1.dp, MidnightBorder),
            modifier = Modifier
                .fillMaxWidth(0.94f)
                .padding(vertical = 20.dp)
        ) {
            Column(modifier = Modifier.padding(16.dp)) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = "Live Diagnostic Log",
                            color = TextPrimary,
                            fontSize = 17.sp,
                            fontWeight = FontWeight.Bold
                        )
                        Text(
                            text = "${lines.size} lines shown • $loggedRowCount total rows",
                            color = TextSecondary,
                            fontSize = 11.5.sp,
                            style = androidx.compose.ui.text.TextStyle(fontFeatureSettings = "tnum")
                        )
                    }
                    Surface(
                        onClick = { autoScroll = !autoScroll },
                        shape = RoundedCornerShape(10.dp),
                        color = if (autoScroll) IceMintSoft else DeepMidnight,
                        border = BorderStroke(1.dp, if (autoScroll) IceMint else MidnightBorder),
                        modifier = Modifier.defaultMinSize(minHeight = 48.dp)
                    ) {
                        Box(
                            contentAlignment = Alignment.Center,
                            modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp)
                        ) {
                            Text(
                                text = if (autoScroll) "Auto-Scroll ON" else "Auto-Scroll OFF",
                                color = if (autoScroll) IceMint else TextSecondary,
                                fontSize = 11.sp,
                                fontWeight = FontWeight.SemiBold
                            )
                        }
                    }
                    IconButton(onClick = { refreshNonce++ }) {
                        Icon(Icons.Rounded.Refresh, contentDescription = "Refresh", tint = IceMint, modifier = Modifier.size(18.dp))
                    }
                    IconButton(onClick = onDismiss) {
                        Icon(Icons.Rounded.Close, contentDescription = "Close", tint = TextSecondary)
                    }
                }

                Spacer(Modifier.height(10.dp))

                Surface(
                    shape = RoundedCornerShape(14.dp),
                    color = DeepMidnight,
                    border = BorderStroke(1.dp, MidnightBorder),
                    modifier = Modifier
                        .fillMaxWidth()
                        .heightIn(min = 240.dp, max = 420.dp)
                ) {
                    if (lines.isEmpty()) {
                        Column(
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(24.dp),
                            horizontalAlignment = Alignment.CenterHorizontally,
                            verticalArrangement = Arrangement.Center
                        ) {
                            Text(
                                text = "No telemetry rows recorded yet.",
                                color = TextSecondary,
                                fontSize = 12.5.sp
                            )
                            Spacer(Modifier.height(4.dp))
                            Text(
                                text = "Start a Live Workout to stream frame-by-frame diagnostics.",
                                color = TextSecondary,
                                fontSize = 11.sp
                            )
                        }
                    } else {
                        LazyColumn(
                            state = listState,
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(10.dp),
                            verticalArrangement = Arrangement.spacedBy(3.dp)
                        ) {
                            itemsIndexed(
                                items = lines
                            ) { _, line ->
                                Text(
                                    text = line,
                                    color = if (line.startsWith("#")) IceMint else TextPrimary.copy(alpha = 0.9f),
                                    fontFamily = FontFamily.Monospace,
                                    fontSize = 10.sp,
                                    lineHeight = 13.sp
                                )
                            }
                        }
                    }
                }

                Spacer(Modifier.height(12.dp))

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    OutlinedButton(
                        onClick = {
                            val safeTail = lines.takeLast(600).joinToString("\n").takeLast(64_000)
                            copiedBanner = runCatching {
                                clipboard.setText(AnnotatedString(safeTail))
                            }.isSuccess
                        },
                        enabled = lines.isNotEmpty(),
                        shape = RoundedCornerShape(12.dp),
                        modifier = Modifier.weight(1f)
                    ) {
                        Icon(Icons.Rounded.ContentCopy, contentDescription = null, modifier = Modifier.size(16.dp))
                        Spacer(Modifier.width(6.dp))
                        Text(if (copiedBanner) "Copied!" else "Copy Tail", fontSize = 12.sp)
                    }
                    Button(
                        onClick = onShareLogFile,
                        enabled = lines.isNotEmpty(),
                        shape = RoundedCornerShape(12.dp),
                        colors = ButtonDefaults.buttonColors(
                            containerColor = IceMint,
                            contentColor = DeepMidnight
                        ),
                        modifier = Modifier.weight(1f)
                    ) {
                        Icon(Icons.Rounded.Share, contentDescription = null, modifier = Modifier.size(16.dp))
                        Spacer(Modifier.width(6.dp))
                        Text("Share CSV", fontWeight = FontWeight.Bold, fontSize = 12.sp)
                    }
                }

                if (DevBlackBox.isEnabled) {
                    Spacer(Modifier.height(8.dp))
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        OutlinedButton(
                            onClick = {
                                val text = DevBlackBox.copyLastEventsText(100)
                                val ok = text.isNotEmpty() && runCatching {
                                    clipboard.setText(AnnotatedString(text))
                                }.isSuccess
                                blackBoxStatus = if (ok) "Copied last 100 JSONL events" else "No Black-Box events yet"
                            },
                            shape = RoundedCornerShape(12.dp),
                            modifier = Modifier.weight(1f)
                        ) {
                            Text("Copy 100", fontSize = 11.sp)
                        }
                        OutlinedButton(
                            enabled = !isBlackBoxBusy,
                            onClick = {
                                isBlackBoxBusy = true
                                blackBoxStatus = "Saving Black-Box log..."
                                val appCtx = dialogContext.applicationContext
                                coroutineScope.launch(Dispatchers.IO) {
                                    val saved = runCatching { DevBlackBox.saveToDocuments(appCtx) }.getOrNull()
                                    withContext(Dispatchers.Main) {
                                        isBlackBoxBusy = false
                                        blackBoxStatus = if (saved != null) "Saved: $saved" else "Save failed"
                                    }
                                }
                            },
                            shape = RoundedCornerShape(12.dp),
                            modifier = Modifier.weight(1f)
                        ) {
                            Text("Save JSONL", fontSize = 11.sp)
                        }
                        Button(
                            enabled = !isBlackBoxBusy,
                            onClick = {
                                isBlackBoxBusy = true
                                blackBoxStatus = "Preparing share file..."
                                val appCtx = dialogContext.applicationContext
                                coroutineScope.launch(Dispatchers.IO) {
                                    val intent = runCatching { DevBlackBox.createShareIntent(appCtx) }.getOrNull()
                                    withContext(Dispatchers.Main) {
                                        isBlackBoxBusy = false
                                        if (intent != null) {
                                            blackBoxStatus = null
                                            runCatching {
                                                dialogContext.startActivity(
                                                    android.content.Intent.createChooser(intent, "Share Dev Black-Box")
                                                )
                                            }
                                        } else {
                                            blackBoxStatus = "No Black-Box file ready"
                                        }
                                    }
                                }
                            },
                            shape = RoundedCornerShape(12.dp),
                            colors = ButtonDefaults.buttonColors(
                                containerColor = IceMintSoft,
                                contentColor = IceMint
                            ),
                            modifier = Modifier.weight(1f)
                        ) {
                            Text("Share JSONL", fontWeight = FontWeight.Bold, fontSize = 11.sp)
                        }
                    }
                    blackBoxStatus?.let { msg ->
                        Spacer(Modifier.height(4.dp))
                        Text(
                            text = msg,
                            color = IceMint,
                            fontSize = 10.5.sp
                        )
                    }
                }
            }
        }
    }
}
