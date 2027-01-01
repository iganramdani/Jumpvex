package com.jumpropeai.ui.components

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.widget.Toast
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.defaultMinSize
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.AddPhotoAlternate
import androidx.compose.material.icons.rounded.AutoAwesome
import androidx.compose.material.icons.rounded.CheckCircle
import androidx.compose.material.icons.rounded.Download
import androidx.compose.material.icons.rounded.PhotoCamera
import androidx.compose.material.icons.rounded.Share
import androidx.compose.material.icons.rounded.VideoCall
import androidx.compose.material.icons.rounded.Videocam
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.FilterChip
import androidx.compose.material3.FilterChipDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.produceState
import androidx.compose.runtime.rememberCoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.window.Dialog
import com.jumpropeai.ai.PoseFrame
import com.jumpropeai.data.WorkoutSession
import com.jumpropeai.share.CardTheme
import com.jumpropeai.share.ExportModalTab
import com.jumpropeai.share.ExportResolutionPreset
import com.jumpropeai.share.ExportVisualMode
import com.jumpropeai.share.HudPositionPreset
import com.jumpropeai.share.SkeletonBackdrop
import com.jumpropeai.share.VideoExportConfig
import com.jumpropeai.share.VideoExportPolicy
import com.jumpropeai.share.VideoWatermarkExporter
import com.jumpropeai.share.WatermarkTemplate
import com.jumpropeai.share.WatermarkVisibilityMode
import com.jumpropeai.share.WorkoutCardRenderer
import com.jumpropeai.ui.shared.SignatureGender
import com.jumpropeai.ui.shared.SkeletonStyle
import com.jumpropeai.ui.theme.DangerSoft
import com.jumpropeai.ui.theme.DeepMidnight
import com.jumpropeai.ui.theme.IceMint
import com.jumpropeai.ui.theme.IceMintSoft
import com.jumpropeai.ui.theme.MidnightBorder
import com.jumpropeai.ui.theme.MidnightElevated
import com.jumpropeai.ui.theme.MidnightSurface
import com.jumpropeai.ui.theme.TextPrimary
import com.jumpropeai.ui.theme.TextSecondary
import com.jumpropeai.video.VideoTelemetryEvent
import java.io.File

/**
 * Jumpvex Share Card & Media3 Safe-Zone Video Studio Exporter Dialog ([UI-09]).
 * Separates [Photo] (PNG Poster / PNG Sticker) vs [Video] (HUD Presets, 1-Frame Preview,
 * 720p Fast Share / 1080p HQ + ETA, and Intro & Milestone Safe-Zone Watermark).
 */
@Composable
fun ShareCardDialog(
    session: WorkoutSession,
    backdropBitmap: Bitmap? = null,
    styleLabel: String? = null,
    sourceVideoUri: Uri? = null,
    telemetryEvents: List<VideoTelemetryEvent> = emptyList(),
    poseFrames: List<PoseFrame> = emptyList(),
    initialSkeletonStyle: SkeletonStyle = SkeletonStyle.PRO_WIREFRAME,
    initialSignatureGender: SignatureGender = SignatureGender.AUTO,
    onDismiss: () -> Unit
) {
    val context = LocalContext.current
    var activeTab by remember(sourceVideoUri) {
        mutableStateOf(VideoExportPolicy.defaultModalTab(sourceVideoUri != null))
    }
    var activeVideoUri by remember(sourceVideoUri) { mutableStateOf(sourceVideoUri) }

    // Photo tab state (rely on Android 8+ NativeAllocationRegistry instead of synchronous recycle)
    var customPhoto by remember(backdropBitmap) { mutableStateOf(backdropBitmap) }
    var ownedPickedPhoto by remember { mutableStateOf<Bitmap?>(null) }
    var selectedTheme by remember(backdropBitmap) {
        mutableStateOf(
            if (backdropBitmap != null && !backdropBitmap.isRecycled) {
                CardTheme.PHOTO_BACKDROP
            } else {
                CardTheme.DARK_POSTER
            }
        )
    }
    val selectedTemplate = WatermarkTemplate.JUMPVEX_SIGNATURE
    var watermarkScale by remember { mutableFloatStateOf(1.0f) }
    var savedSuccess by remember(selectedTheme, selectedTemplate, watermarkScale, customPhoto) { mutableStateOf(false) }

    // Video tab state ([UI-09])
    var selectedHudPreset by remember { mutableStateOf(HudPositionPreset.BOTTOM_CARD) }
    var selectedResolution by remember { mutableStateOf(ExportResolutionPreset.FAST_SHARE_720P) }
    var selectedWatermarkMode by remember { mutableStateOf(WatermarkVisibilityMode.INTRO_AND_MILESTONE) }
    var exportVisualMode by remember {
        mutableStateOf(if (poseFrames.isNotEmpty()) ExportVisualMode.VIDEO_FULL_POSE else ExportVisualMode.VIDEO_CLEAN)
    }
    var exportSkeletonStyle by remember(initialSkeletonStyle) { mutableStateOf(initialSkeletonStyle) }
    var exportSignatureGender by remember(initialSignatureGender) { mutableStateOf(initialSignatureGender) }
    var exportBackdrop by remember { mutableStateOf(SkeletonBackdrop.BLACK_000000) }
    var exportShowHud by remember { mutableStateOf(true) }
    var exportMuteAudio by remember { mutableStateOf(false) }

    var isExportingVideo by remember { mutableStateOf(false) }
    var exportHandle by remember { mutableStateOf<VideoWatermarkExporter.ExportHandle?>(null) }
    var exportRunToken by remember { mutableIntStateOf(0) }
    val dialogScope = rememberCoroutineScope()
    DisposableEffect(Unit) {
        onDispose {
            exportRunToken++
            exportHandle?.cancel()
            ownedPickedPhoto = null
        }
    }
    var exportStatusLabel by remember { mutableStateOf("Exporting video...") }
    var exportProgress by remember { mutableIntStateOf(0) }
    var exportedVideoFile by remember { mutableStateOf<File?>(null) }
    var exportError by remember { mutableStateOf<String?>(null) }
    var photoDecodeJob by remember { mutableStateOf<Job?>(null) }
    var isSavingOrSharing by remember { mutableStateOf(false) }

    val photoPickerLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocument()
    ) { uri: Uri? ->
        if (uri != null) {
            photoDecodeJob?.cancel()
            photoDecodeJob = dialogScope.launch {
                val loaded = withContext(Dispatchers.IO) { context.decodeSampledBitmap(uri, maxDim = 1440) }
                if (loaded != null) {
                    ownedPickedPhoto = loaded
                    customPhoto = loaded
                    selectedTheme = CardTheme.PHOTO_BACKDROP
                } else {
                    Toast.makeText(context, "Failed to load photo", Toast.LENGTH_SHORT).show()
                }
            }
        }
    }

    val videoPickerLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocument()
    ) { uri: Uri? ->
        if (uri != null) {
            activeVideoUri = uri
            activeTab = ExportModalTab.VIDEO
            exportedVideoFile = null
            exportError = null
        }
    }

    val renderedBitmap by produceState<Bitmap?>(
        initialValue = null,
        activeTab,
        isExportingVideo,
        session,
        selectedTheme,
        selectedTemplate,
        customPhoto,
        styleLabel,
        watermarkScale
    ) {
        if (activeTab != ExportModalTab.PHOTO || isExportingVideo) {
            value = null
            return@produceState
        }
        delay(120L)
        value = withContext(Dispatchers.Default) {
            WorkoutCardRenderer.renderCard(
                session = session,
                theme = selectedTheme,
                template = selectedTemplate,
                backdropBitmap = customPhoto,
                styleLabel = styleLabel,
                overlayScale = watermarkScale
            )
        }
    }

    val videoPreviewConfig = VideoExportConfig(
        visualMode = exportVisualMode,
        skeletonStyle = exportSkeletonStyle,
        signatureGender = exportSignatureGender,
        skeletonBackdrop = exportBackdrop,
        showHud = exportShowHud,
        muteAudio = exportMuteAudio,
        hudPreset = selectedHudPreset,
        resolutionPreset = selectedResolution,
        watermarkMode = selectedWatermarkMode
    )

    val videoPreviewBitmap by produceState<Bitmap?>(
        initialValue = null,
        activeTab,
        isExportingVideo,
        session,
        customPhoto,
        poseFrames,
        telemetryEvents,
        videoPreviewConfig,
        selectedTemplate,
        watermarkScale,
        styleLabel
    ) {
        if (activeTab != ExportModalTab.VIDEO || isExportingVideo) {
            value = null
            return@produceState
        }
        delay(120L)
        value = withContext(Dispatchers.Default) {
            WorkoutCardRenderer.renderVideoHudPreviewFrame(
                context = context,
                session = session,
                backdropBitmap = customPhoto,
                poseFrames = poseFrames,
                telemetryEvents = telemetryEvents,
                exportConfig = videoPreviewConfig,
                template = selectedTemplate,
                overlayScale = watermarkScale,
                styleLabel = styleLabel
            )
        }
    }

    val hasPoseOverlay = exportVisualMode != ExportVisualMode.VIDEO_CLEAN && poseFrames.isNotEmpty()

    Dialog(onDismissRequest = { if (!isExportingVideo) onDismiss() }) {
        Surface(
            shape = RoundedCornerShape(26.dp),
            color = DeepMidnight,
            border = BorderStroke(1.dp, MidnightBorder),
            modifier = Modifier.fillMaxWidth()
        ) {
            Column(
                modifier = Modifier
                    .verticalScroll(rememberScrollState())
                    .padding(16.dp),
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                // Header
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text(
                        text = "Export & Share",
                        color = TextPrimary,
                        fontSize = 17.sp,
                        fontWeight = FontWeight.ExtraBold
                    )

                    if (activeTab == ExportModalTab.PHOTO) {
                        Surface(
                            onClick = { if (!isExportingVideo) photoPickerLauncher.launch(arrayOf("image/*")) },
                            shape = RoundedCornerShape(12.dp),
                            color = MidnightSurface,
                            border = BorderStroke(1.dp, MidnightBorder),
                            modifier = Modifier.defaultMinSize(minHeight = 48.dp)
                        ) {
                            Row(
                                modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(5.dp)
                            ) {
                                Icon(Icons.Rounded.AddPhotoAlternate, contentDescription = "Pick Photo", tint = IceMint, modifier = Modifier.size(16.dp))
                                Text("Pick Photo", color = TextPrimary, fontSize = 11.5.sp, fontWeight = FontWeight.Bold, maxLines = 1, softWrap = false)
                            }
                        }
                    } else {
                        Surface(
                            onClick = { if (!isExportingVideo) videoPickerLauncher.launch(arrayOf("video/*")) },
                            shape = RoundedCornerShape(12.dp),
                            color = MidnightSurface,
                            border = BorderStroke(1.dp, IceMint.copy(alpha = 0.55f)),
                            modifier = Modifier.defaultMinSize(minHeight = 48.dp)
                        ) {
                            Row(
                                modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(5.dp)
                            ) {
                                Icon(Icons.Rounded.VideoCall, contentDescription = "Pick Video", tint = IceMint, modifier = Modifier.size(16.dp))
                                Text(
                                    text = if (activeVideoUri != null) "Change Video" else "Pick Video",
                                    color = IceMint,
                                    fontSize = 11.5.sp,
                                    fontWeight = FontWeight.Bold,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis
                                )
                            }
                        }
                    }
                }

                // Segmented [Photo] vs [Video] Tab Switcher (>= 48dp touch height)
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    ExportModalTab.entries.forEach { tab ->
                        val selected = activeTab == tab
                        Surface(
                            onClick = { if (!isExportingVideo) activeTab = tab },
                            shape = RoundedCornerShape(14.dp),
                            color = if (selected) IceMint else MidnightSurface,
                            border = BorderStroke(1.dp, if (selected) IceMint else MidnightBorder),
                            modifier = Modifier
                                .weight(1f)
                                .defaultMinSize(minHeight = 48.dp)
                        ) {
                            Row(
                                modifier = Modifier.padding(horizontal = 10.dp, vertical = 10.dp),
                                horizontalArrangement = Arrangement.Center,
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                Icon(
                                    imageVector = if (tab == ExportModalTab.PHOTO) Icons.Rounded.PhotoCamera else Icons.Rounded.Videocam,
                                    contentDescription = null,
                                    tint = if (selected) DeepMidnight else TextSecondary,
                                    modifier = Modifier.size(16.dp)
                                )
                                Spacer(Modifier.width(6.dp))
                                Text(
                                    text = tab.label,
                                    color = if (selected) DeepMidnight else TextPrimary,
                                    fontSize = 13.sp,
                                    fontWeight = FontWeight.ExtraBold,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis
                                )
                            }
                        }
                    }
                }

                if (activeTab == ExportModalTab.PHOTO) {
                    // ==================== [PHOTO] TAB ====================
                    // Single unified Jumpvex Signature watermark identity ([UI-10])

                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .horizontalScroll(rememberScrollState()),
                        horizontalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        val themes = if (customPhoto != null && !customPhoto!!.isRecycled) {
                            listOf(CardTheme.PHOTO_BACKDROP, CardTheme.DARK_POSTER, CardTheme.TRANSPARENT_STICKER)
                        } else {
                            listOf(CardTheme.DARK_POSTER, CardTheme.TRANSPARENT_STICKER)
                        }
                        themes.forEach { theme ->
                            val selected = theme == selectedTheme
                            FilterChip(
                                selected = selected,
                                onClick = { selectedTheme = theme },
                                label = {
                                    Text(
                                        text = theme.label,
                                        fontSize = 11.sp,
                                        fontWeight = if (selected) FontWeight.Bold else FontWeight.Medium,
                                        maxLines = 1,
                                        softWrap = false,
                                        overflow = TextOverflow.Ellipsis
                                    )
                                },
                                colors = FilterChipDefaults.filterChipColors(
                                    selectedContainerColor = IceMint,
                                    selectedLabelColor = DeepMidnight,
                                    containerColor = MidnightSurface,
                                    labelColor = TextPrimary
                                )
                            )
                        }
                    }

                    Box(
                        modifier = Modifier
                            .fillMaxWidth(0.58f)
                            .aspectRatio(1080f / 1350f)
                            .clip(RoundedCornerShape(16.dp))
                    ) {
                        if (selectedTheme == CardTheme.TRANSPARENT_STICKER) {
                            CheckerboardBackground(modifier = Modifier.fillMaxSize())
                        }
                        val renderedImageBitmap = remember(renderedBitmap) {
                            renderedBitmap?.takeIf { !it.isRecycled }?.asImageBitmap()
                        }
                        renderedImageBitmap?.let { imageBitmap ->
                            Image(
                                bitmap = imageBitmap,
                                contentDescription = "Preview Photo Stats Card",
                                contentScale = ContentScale.Fit,
                                modifier = Modifier.fillMaxSize()
                            )
                        }
                    }

                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 4.dp)
                    ) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Text("Watermark Size", color = TextSecondary, fontSize = 11.sp, fontWeight = FontWeight.Medium)
                            Text("${(watermarkScale * 100).toInt()}%", color = IceMint, fontSize = 11.sp, fontWeight = FontWeight.Bold)
                        }
                        Slider(
                            value = watermarkScale,
                            onValueChange = { watermarkScale = it },
                            valueRange = 0.60f..1.30f,
                            colors = SliderDefaults.colors(
                                thumbColor = IceMint,
                                activeTrackColor = IceMint,
                                inactiveTrackColor = MidnightElevated
                            )
                        )
                    }

                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(10.dp)
                    ) {
                        OutlinedButton(
                            enabled = !isSavingOrSharing,
                            onClick = {
                                if (isSavingOrSharing) return@OutlinedButton
                                val bitmap = renderedBitmap ?: return@OutlinedButton
                                isSavingOrSharing = true
                                dialogScope.launch {
                                    try {
                                        val ok = withContext(Dispatchers.IO) {
                                            WorkoutCardRenderer.saveToGallery(context, bitmap, "Jumpvex")
                                        }
                                        savedSuccess = ok
                                        Toast.makeText(context,
                                            if (ok) "Saved to Gallery (Pictures/Jumpvex)" else "Failed to save image",
                                            Toast.LENGTH_SHORT).show()
                                    } finally {
                                        isSavingOrSharing = false
                                    }
                                }
                            },
                            shape = CircleShape,
                            border = BorderStroke(1.dp, if (savedSuccess) IceMint else MidnightBorder),
                            modifier = Modifier
                                .weight(1f)
                                .height(48.dp)
                        ) {
                            Icon(
                                imageVector = if (savedSuccess) Icons.Rounded.CheckCircle else Icons.Rounded.Download,
                                contentDescription = null,
                                tint = if (savedSuccess) IceMint else TextPrimary,
                                modifier = Modifier.size(18.dp)
                            )
                            Spacer(modifier = Modifier.width(6.dp))
                            Text(
                                text = if (savedSuccess) "SAVED" else "SAVE PNG",
                                color = if (savedSuccess) IceMint else TextPrimary,
                                fontWeight = FontWeight.Bold,
                                fontSize = 12.sp,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis
                            )
                        }

                        Button(
                            enabled = !isSavingOrSharing,
                            onClick = {
                                if (isSavingOrSharing) return@Button
                                renderedBitmap?.let { bitmap ->
                                    isSavingOrSharing = true
                                    dialogScope.launch {
                                        try {
                                            val intent = withContext(Dispatchers.IO) {
                                                WorkoutCardRenderer.prepareShareBitmap(context, bitmap, "Jumpvex")
                                            }
                                            if (intent != null) context.startActivity(intent)
                                        } finally {
                                            isSavingOrSharing = false
                                        }
                                    }
                                }
                            },
                            shape = CircleShape,
                            colors = ButtonDefaults.buttonColors(
                                containerColor = IceMint,
                                contentColor = DeepMidnight
                            ),
                            modifier = Modifier
                                .weight(1f)
                                .height(48.dp)
                        ) {
                            Icon(Icons.Rounded.Share, contentDescription = null, modifier = Modifier.size(18.dp))
                            Spacer(modifier = Modifier.width(6.dp))
                            Text(
                                text = "SHARE PNG",
                                fontWeight = FontWeight.ExtraBold,
                                fontSize = 12.sp,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis
                            )
                        }
                    }
                } else {
                    // ==================== [VIDEO] TAB ====================
                    // 1-Frame Live Preview reflecting HUD preset, Safe-Zone watermark & visual mode
                    val previewAspect = ((videoPreviewBitmap?.width?.toFloat() ?: 720f) /
                        (videoPreviewBitmap?.height?.coerceAtLeast(1)?.toFloat() ?: 1280f))
                        .coerceIn(0.45f, 2.2f)
                    Box(
                        modifier = Modifier
                            .fillMaxWidth(if (previewAspect <= 1f) 0.56f else 0.92f)
                            .aspectRatio(previewAspect)
                            .clip(RoundedCornerShape(16.dp))
                    ) {
                        val videoPreviewImageBitmap = remember(videoPreviewBitmap) {
                            videoPreviewBitmap?.takeIf { !it.isRecycled }?.asImageBitmap()
                        }
                        videoPreviewImageBitmap?.let { imageBitmap ->
                            Image(
                                bitmap = imageBitmap,
                                contentDescription = "1-Frame Video HUD Preview",
                                contentScale = ContentScale.Fit,
                                modifier = Modifier.fillMaxSize()
                            )
                        }
                        if (isExportingVideo) {
                            val overlayEta = VideoExportPolicy.formatExportEta(
                                VideoExportPolicy.estimateExportEtaSeconds(
                                    durationMs = session.durationMs,
                                    resolution = selectedResolution,
                                    hasPoseOverlay = hasPoseOverlay,
                                    progressPct = exportProgress
                                )
                            )
                            Box(
                                modifier = Modifier
                                    .fillMaxSize()
                                    .background(DeepMidnight.copy(alpha = 0.72f)),
                                contentAlignment = Alignment.Center
                            ) {
                                Column(
                                    horizontalAlignment = Alignment.CenterHorizontally,
                                    verticalArrangement = Arrangement.spacedBy(8.dp),
                                    modifier = Modifier.padding(horizontal = 18.dp)
                                ) {
                                    Text(
                                        text = "${exportProgress}%",
                                        color = IceMint,
                                        fontSize = 32.sp,
                                        fontWeight = FontWeight.Black,
                                        style = androidx.compose.ui.text.TextStyle(fontFeatureSettings = "tnum"),
                                        maxLines = 1,
                                        overflow = TextOverflow.Ellipsis
                                    )
                                    LinearProgressIndicator(
                                        progress = { (exportProgress / 100f).coerceIn(0f, 1f) },
                                        color = IceMint,
                                        trackColor = MidnightSurface,
                                        modifier = Modifier
                                            .fillMaxWidth()
                                            .height(6.dp)
                                            .clip(RoundedCornerShape(4.dp))
                                    )
                                    Text(
                                        text = "Rendering • ETA $overlayEta",
                                        color = TextPrimary,
                                        fontSize = 11.sp,
                                        fontWeight = FontWeight.Bold,
                                        maxLines = 1,
                                        overflow = TextOverflow.Ellipsis
                                    )
                                }
                            }
                        }
                    }

                    // 3 HUD Position Presets
                    Surface(
                        shape = RoundedCornerShape(16.dp),
                        color = MidnightSurface,
                        border = BorderStroke(1.dp, MidnightBorder),
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        Column(
                            modifier = Modifier.padding(10.dp),
                            verticalArrangement = Arrangement.spacedBy(8.dp)
                        ) {
                            Text("HUD Position Preset", color = IceMint, fontSize = 12.sp, fontWeight = FontWeight.Bold)
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.spacedBy(6.dp)
                            ) {
                                HudPositionPreset.entries.forEach { preset ->
                                    val selected = selectedHudPreset == preset
                                    Surface(
                                        onClick = { if (!isExportingVideo) selectedHudPreset = preset },
                                        shape = RoundedCornerShape(10.dp),
                                        color = if (selected) IceMint else DeepMidnight,
                                        border = BorderStroke(1.dp, if (selected) IceMint else MidnightBorder),
                                        modifier = Modifier
                                            .weight(1f)
                                            .defaultMinSize(minHeight = 48.dp)
                                    ) {
                                        Box(contentAlignment = Alignment.Center, modifier = Modifier.padding(horizontal = 4.dp, vertical = 6.dp)) {
                                            Text(
                                                text = preset.label,
                                                color = if (selected) DeepMidnight else TextPrimary,
                                                fontSize = 10.5.sp,
                                                fontWeight = FontWeight.Bold,
                                                maxLines = 1,
                                                softWrap = false,
                                                overflow = TextOverflow.Ellipsis
                                            )
                                        }
                                    }
                                }
                            }

                            // Single unified Jumpvex Signature telemetry deck ([UI-10])

                            // 720p Fast Share vs 1080p HQ + ETA
                            Text("Quality & Speed", color = TextSecondary, fontSize = 11.sp, fontWeight = FontWeight.SemiBold)
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.spacedBy(6.dp)
                            ) {
                                ExportResolutionPreset.entries.forEach { res ->
                                    val selected = selectedResolution == res
                                    val etaSec = VideoExportPolicy.estimateExportEtaSeconds(
                                        durationMs = session.durationMs,
                                        resolution = res,
                                        hasPoseOverlay = hasPoseOverlay
                                    )
                                    val etaLabel = VideoExportPolicy.formatExportEta(etaSec)
                                    Surface(
                                        onClick = { if (!isExportingVideo) selectedResolution = res },
                                        shape = RoundedCornerShape(10.dp),
                                        color = if (selected) IceMintSoft else DeepMidnight,
                                        border = BorderStroke(1.dp, if (selected) IceMint else MidnightBorder),
                                        modifier = Modifier
                                            .weight(1f)
                                            .defaultMinSize(minHeight = 48.dp)
                                    ) {
                                        Column(
                                            modifier = Modifier.padding(horizontal = 8.dp, vertical = 6.dp),
                                            horizontalAlignment = Alignment.CenterHorizontally
                                        ) {
                                            Text(
                                                text = res.label,
                                                color = if (selected) IceMint else TextPrimary,
                                                fontSize = 11.sp,
                                                fontWeight = FontWeight.Bold,
                                                maxLines = 1,
                                                overflow = TextOverflow.Ellipsis
                                            )
                                            Text(
                                                text = "Est. $etaLabel",
                                                color = if (selected) IceMint.copy(alpha = 0.85f) else TextSecondary,
                                                fontSize = 10.sp,
                                                maxLines = 1,
                                                overflow = TextOverflow.Ellipsis
                                            )
                                        }
                                    }
                                }
                            }

                            // Watermark Timing & Safe-Zone
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.SpaceBetween,
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                Text("Watermark", color = TextSecondary, fontSize = 11.sp, fontWeight = FontWeight.SemiBold)
                                Text(
                                    text = "9:16 Safe-Zone (>=48dp top, >=16dp left)",
                                    color = IceMint.copy(alpha = 0.8f),
                                    fontSize = 12.sp,
                                    maxLines = 1,
                                    softWrap = false,
                                    overflow = TextOverflow.Ellipsis
                                )
                            }
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.spacedBy(6.dp)
                            ) {
                                WatermarkVisibilityMode.entries.forEach { wm ->
                                    val selected = selectedWatermarkMode == wm
                                    Surface(
                                        onClick = { if (!isExportingVideo) selectedWatermarkMode = wm },
                                        shape = RoundedCornerShape(10.dp),
                                        color = if (selected) IceMintSoft else DeepMidnight,
                                        border = BorderStroke(1.dp, if (selected) IceMint else MidnightBorder),
                                        modifier = Modifier
                                            .weight(1f)
                                            .defaultMinSize(minHeight = 48.dp)
                                    ) {
                                        Box(contentAlignment = Alignment.Center, modifier = Modifier.padding(horizontal = 6.dp, vertical = 6.dp)) {
                                            Text(
                                                text = wm.label,
                                                color = if (selected) IceMint else TextSecondary,
                                                fontSize = 10.5.sp,
                                                fontWeight = FontWeight.Bold,
                                                maxLines = 1,
                                                overflow = TextOverflow.Ellipsis
                                            )
                                        }
                                    }
                                }
                            }

                            // Pose Visual Modes (when poseFrames exist)
                            if (poseFrames.isNotEmpty()) {
                                Row(
                                    modifier = Modifier.fillMaxWidth(),
                                    horizontalArrangement = Arrangement.spacedBy(4.dp)
                                ) {
                                    ExportVisualMode.entries.forEach { mode ->
                                        val selected = exportVisualMode == mode
                                        Surface(
                                            onClick = { if (!isExportingVideo) exportVisualMode = mode },
                                            shape = RoundedCornerShape(10.dp),
                                            color = if (selected) IceMint else DeepMidnight,
                                            border = BorderStroke(1.dp, if (selected) IceMint else MidnightBorder),
                                            modifier = Modifier
                                                .weight(1f)
                                                .defaultMinSize(minHeight = 48.dp)
                                        ) {
                                            Box(contentAlignment = Alignment.Center, modifier = Modifier.padding(vertical = 6.dp, horizontal = 3.dp)) {
                                                Text(
                                                    text = mode.label,
                                                    color = if (selected) DeepMidnight else TextPrimary,
                                                    fontSize = 10.sp,
                                                    fontWeight = FontWeight.Bold,
                                                    maxLines = 1,
                                                    overflow = TextOverflow.Ellipsis
                                                )
                                            }
                                        }
                                    }
                                }

                                if (exportVisualMode != ExportVisualMode.VIDEO_CLEAN) {
                                    Row(
                                        modifier = Modifier.fillMaxWidth(),
                                        horizontalArrangement = Arrangement.spacedBy(6.dp)
                                    ) {
                                        SkeletonStyle.entries.forEach { style ->
                                            val selected = exportSkeletonStyle == style
                                            Surface(
                                                onClick = { if (!isExportingVideo) exportSkeletonStyle = style },
                                                shape = RoundedCornerShape(10.dp),
                                                color = if (selected) IceMintSoft else DeepMidnight,
                                                border = BorderStroke(1.dp, if (selected) IceMint else MidnightBorder),
                                                modifier = Modifier
                                                    .weight(1f)
                                                    .defaultMinSize(minHeight = 48.dp)
                                            ) {
                                                Box(contentAlignment = Alignment.Center, modifier = Modifier.padding(vertical = 6.dp, horizontal = 10.dp)) {
                                                    Text(
                                                        text = style.label,
                                                        color = if (selected) IceMint else TextSecondary,
                                                        fontSize = 11.sp,
                                                        fontWeight = FontWeight.Bold,
                                                        maxLines = 1,
                                                        overflow = TextOverflow.Ellipsis
                                                    )
                                                }
                                            }
                                        }
                                    }

                                    if (exportSkeletonStyle == SkeletonStyle.SIGNATURE_JUMPVEX) {
                                        Row(
                                            modifier = Modifier.fillMaxWidth(),
                                            horizontalArrangement = Arrangement.spacedBy(6.dp)
                                        ) {
                                            SignatureGender.entries.forEach { gender ->
                                                val selected = exportSignatureGender == gender
                                                Surface(
                                                    onClick = { if (!isExportingVideo) exportSignatureGender = gender },
                                                    shape = RoundedCornerShape(10.dp),
                                                    color = if (selected) IceMintSoft else DeepMidnight,
                                                    border = BorderStroke(1.dp, if (selected) IceMint else MidnightBorder),
                                                    modifier = Modifier
                                                        .weight(1f)
                                                        .defaultMinSize(minHeight = 48.dp)
                                                ) {
                                                    Box(contentAlignment = Alignment.Center, modifier = Modifier.padding(vertical = 6.dp, horizontal = 8.dp)) {
                                                        Text(
                                                            text = gender.label,
                                                            color = if (selected) IceMint else TextSecondary,
                                                            fontSize = 10.5.sp,
                                                            fontWeight = FontWeight.Bold,
                                                            maxLines = 1,
                                                            overflow = TextOverflow.Ellipsis
                                                        )
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }

                                if (exportVisualMode == ExportVisualMode.SKELETON_ONLY) {
                                    Row(
                                        modifier = Modifier.fillMaxWidth(),
                                        horizontalArrangement = Arrangement.spacedBy(6.dp)
                                    ) {
                                        SkeletonBackdrop.entries.forEach { bg ->
                                            val selected = exportBackdrop == bg
                                            Surface(
                                                onClick = { if (!isExportingVideo) exportBackdrop = bg },
                                                shape = RoundedCornerShape(10.dp),
                                                color = if (selected) IceMintSoft else DeepMidnight,
                                                border = BorderStroke(1.dp, if (selected) IceMint else MidnightBorder),
                                                modifier = Modifier
                                                    .weight(1f)
                                                    .defaultMinSize(minHeight = 48.dp)
                                            ) {
                                                Box(contentAlignment = Alignment.Center, modifier = Modifier.padding(vertical = 6.dp)) {
                                                    Text(
                                                        text = "Backdrop: ${bg.label}",
                                                        color = if (selected) IceMint else TextSecondary,
                                                        fontSize = 10.5.sp,
                                                        fontWeight = FontWeight.Bold,
                                                        maxLines = 1,
                                                        overflow = TextOverflow.Ellipsis
                                                    )
                                                }
                                            }
                                        }
                                    }
                                }
                            }

                            // HUD ON/OFF + Audio ON/Mute toggles
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.spacedBy(6.dp)
                            ) {
                                Surface(
                                    onClick = { if (!isExportingVideo) exportShowHud = !exportShowHud },
                                    shape = RoundedCornerShape(10.dp),
                                    color = if (exportShowHud) IceMintSoft else DeepMidnight,
                                    border = BorderStroke(1.dp, if (exportShowHud) IceMint else MidnightBorder),
                                    modifier = Modifier
                                        .weight(1f)
                                        .defaultMinSize(minHeight = 48.dp)
                                ) {
                                    Box(contentAlignment = Alignment.Center, modifier = Modifier.padding(vertical = 7.dp)) {
                                        Text(
                                            text = if (exportShowHud) "HUD: ON" else "HUD: OFF",
                                            color = if (exportShowHud) IceMint else TextSecondary,
                                            fontSize = 11.sp,
                                            fontWeight = FontWeight.Bold,
                                            maxLines = 1,
                                            overflow = TextOverflow.Ellipsis
                                        )
                                    }
                                }
                                Surface(
                                    onClick = { if (!isExportingVideo) exportMuteAudio = !exportMuteAudio },
                                    shape = RoundedCornerShape(10.dp),
                                    color = if (!exportMuteAudio) IceMintSoft else DeepMidnight,
                                    border = BorderStroke(1.dp, if (!exportMuteAudio) IceMint else MidnightBorder),
                                    modifier = Modifier
                                        .weight(1f)
                                        .defaultMinSize(minHeight = 48.dp)
                                ) {
                                    Box(contentAlignment = Alignment.Center, modifier = Modifier.padding(vertical = 7.dp)) {
                                        Text(
                                            text = if (exportMuteAudio) "Audio: MUTE" else "Audio: ON",
                                            color = if (!exportMuteAudio) IceMint else TextSecondary,
                                            fontSize = 11.sp,
                                            fontWeight = FontWeight.Bold,
                                            maxLines = 1,
                                            overflow = TextOverflow.Ellipsis
                                        )
                                    }
                                }
                            }
                        }
                    }

                    if (exportShowHud) {
                        Column(
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(horizontal = 4.dp)
                        ) {
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.SpaceBetween,
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                Text("HUD & Watermark Scale", color = TextSecondary, fontSize = 11.sp, fontWeight = FontWeight.Medium)
                                Text("${(watermarkScale * 100).toInt()}%", color = IceMint, fontSize = 11.sp, fontWeight = FontWeight.Bold)
                            }
                            Slider(
                                value = watermarkScale,
                                onValueChange = { watermarkScale = it },
                                enabled = !isExportingVideo,
                                valueRange = 0.60f..1.30f,
                                colors = SliderDefaults.colors(
                                    thumbColor = IceMint,
                                    activeTrackColor = IceMint,
                                    inactiveTrackColor = MidnightElevated
                                )
                            )
                        }
                    }

                    if (activeVideoUri == null) {
                        Button(
                            onClick = { videoPickerLauncher.launch(arrayOf("video/*")) },
                            shape = CircleShape,
                            colors = ButtonDefaults.buttonColors(
                                containerColor = IceMint,
                                contentColor = DeepMidnight
                            ),
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(48.dp)
                        ) {
                            Icon(Icons.Rounded.VideoCall, contentDescription = null, modifier = Modifier.size(18.dp))
                            Spacer(Modifier.width(6.dp))
                            Text("Pick Video from Gallery", fontSize = 13.sp, fontWeight = FontWeight.ExtraBold, maxLines = 1, softWrap = false)
                        }
                    } else if (!isExportingVideo) {
                        val etaText = VideoExportPolicy.formatExportEta(
                            VideoExportPolicy.estimateExportEtaSeconds(
                                durationMs = session.durationMs,
                                resolution = selectedResolution,
                                hasPoseOverlay = hasPoseOverlay
                            )
                        )
                        val resShort = if (selectedResolution == ExportResolutionPreset.FAST_SHARE_720P) "720P" else "1080P"
                        Button(
                            onClick = {
                                val targetUri = activeVideoUri ?: return@Button
                                isExportingVideo = true
                                exportStatusLabel = "Exporting $resShort (${selectedHudPreset.label})..."
                                exportProgress = 0
                                exportedVideoFile = null
                                exportError = null
                                val activeToken = ++exportRunToken
                                val appContext = context.applicationContext
                                exportHandle = VideoWatermarkExporter.exportDynamicTelemetryVideo(
                                    context = appContext,
                                    sourceVideoUri = targetUri,
                                    session = session,
                                    telemetryEvents = telemetryEvents,
                                    totalDurationMs = session.durationMs,
                                    template = selectedTemplate,
                                    overlayScale = watermarkScale,
                                    poseFrames = poseFrames,
                                    exportConfig = videoPreviewConfig,
                                    onProgress = { pct ->
                                        if (exportRunToken == activeToken) exportProgress = pct
                                    },
                                    onSuccess = { outFile, savedToGallery ->
                                        if (exportRunToken == activeToken) {
                                            exportHandle = null
                                            isExportingVideo = false
                                            exportedVideoFile = outFile
                                            Toast.makeText(
                                                appContext,
                                                if (savedToGallery) "Exported video saved to Movies/Jumpvex!" else "Exported video ready!",
                                                Toast.LENGTH_LONG
                                            ).show()
                                        }
                                    },
                                    onError = { err ->
                                        if (exportRunToken == activeToken) {
                                            exportHandle = null
                                            isExportingVideo = false
                                            exportError = err
                                        }
                                    }
                                )
                            },
                            shape = CircleShape,
                            colors = ButtonDefaults.buttonColors(
                                containerColor = IceMint,
                                contentColor = DeepMidnight
                            ),
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(48.dp)
                        ) {
                            Icon(Icons.Rounded.AutoAwesome, contentDescription = null, modifier = Modifier.size(17.dp))
                            Spacer(Modifier.width(6.dp))
                            Text(
                                text = "EXPORT $resShort VIDEO ($etaText)",
                                fontSize = 12.5.sp,
                                fontWeight = FontWeight.ExtraBold,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis
                            )
                        }
                    }

                    if (isExportingVideo) {
                        val remainingEta = VideoExportPolicy.formatExportEta(
                            VideoExportPolicy.estimateExportEtaSeconds(
                                durationMs = session.durationMs,
                                resolution = selectedResolution,
                                hasPoseOverlay = hasPoseOverlay,
                                progressPct = exportProgress
                            )
                        )
                        Column(
                            modifier = Modifier.fillMaxWidth(),
                            verticalArrangement = Arrangement.spacedBy(4.dp)
                        ) {
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.SpaceBetween
                            ) {
                                Text(exportStatusLabel, color = TextPrimary, fontSize = 11.sp, fontWeight = FontWeight.SemiBold)
                                Text("$exportProgress% • $remainingEta", color = IceMint, fontSize = 11.sp, fontWeight = FontWeight.Bold)
                            }
                            OutlinedButton(
                                onClick = {
                                    exportRunToken++
                                    exportHandle?.cancel()
                                    exportHandle = null
                                    isExportingVideo = false
                                    exportStatusLabel = "Export cancelled"
                                },
                                modifier = Modifier.defaultMinSize(minHeight = 48.dp)
                            ) { Text("Cancel export") }
                            LinearProgressIndicator(
                                progress = { (exportProgress / 100f).let { if (it.isFinite()) it.coerceIn(0f, 1f) else 0f } },
                                color = IceMint,
                                trackColor = MidnightElevated,
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .height(6.dp)
                                    .clip(CircleShape)
                            )
                        }
                    } else if (exportedVideoFile != null) {
                        Surface(
                            onClick = { VideoWatermarkExporter.shareVideoFile(context, exportedVideoFile!!) },
                            shape = RoundedCornerShape(14.dp),
                            color = IceMintSoft,
                            border = BorderStroke(1.dp, IceMint.copy(alpha = 0.65f)),
                            modifier = Modifier
                                .fillMaxWidth()
                                .defaultMinSize(minHeight = 48.dp)
                        ) {
                            Row(
                                modifier = Modifier.padding(horizontal = 12.dp, vertical = 10.dp),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.Center
                            ) {
                                Icon(Icons.Rounded.CheckCircle, contentDescription = null, tint = IceMint, modifier = Modifier.size(16.dp))
                                Spacer(modifier = Modifier.width(6.dp))
                                Text(
                                    text = "Video Saved! Tap to Share",
                                    color = IceMint,
                                    fontSize = 12.sp,
                                    fontWeight = FontWeight.Bold
                                )
                            }
                        }
                    } else if (exportError != null) {
                        Text(text = exportError!!, color = DangerSoft, fontSize = 11.sp)
                    }
                }
            }
        }
    }
}

private fun Context.decodeSampledBitmap(uri: Uri, maxDim: Int): Bitmap? {
    return runCatching {
        val boundsOpts = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, boundsOpts) }
        val maxSide = maxOf(boundsOpts.outWidth, boundsOpts.outHeight)
        var sample = 1
        while (maxSide / sample > maxDim) sample *= 2
        val decodeOpts = BitmapFactory.Options().apply { inSampleSize = sample }
        contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, decodeOpts) }
    }.getOrNull()
}

@Composable
private fun CheckerboardBackground(modifier: Modifier = Modifier) {
    Canvas(modifier = modifier) {
        val tile = 20f
        val light = Color(0xFF2B313C)
        val dark = Color(0xFF1C2129)
        val cols = (size.width / tile).toInt() + 1
        val rows = (size.height / tile).toInt() + 1
        for (r in 0 until rows) {
            for (c in 0 until cols) {
                drawRect(
                    color = if ((r + c) % 2 == 0) light else dark,
                    topLeft = Offset(c * tile, r * tile),
                    size = Size(tile, tile)
                )
            }
        }
    }
}
