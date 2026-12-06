package com.example.local_llm

import android.graphics.Color
import android.graphics.drawable.ColorDrawable
import android.os.Build
import android.view.View
import android.view.Window
import android.view.WindowManager
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.enableEdgeToEdge
import androidx.core.graphics.ColorUtils
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat

/** Draws behind transparent system bars, with bar icons matching the current light or dark theme. */
fun ComponentActivity.applyEdgeToEdge() {
    val attrs = theme.obtainStyledAttributes(intArrayOf(android.R.attr.windowLightStatusBar))
    val light = attrs.getBoolean(0, false)
    attrs.recycle()
    val style = if (light) SystemBarStyle.light(Color.TRANSPARENT, Color.TRANSPARENT)
    else SystemBarStyle.dark(Color.TRANSPARENT)
    enableEdgeToEdge(statusBarStyle = style, navigationBarStyle = style)
}

/**
 * Lets a full-page dialog fill the whole screen in [pageColor], behind the status and navigation
 * bars, with its content padded clear of the bars (and of the keyboard when [imePadding]).
 * Android 15 ignores the old status and navigation bar colours, so this replaces them.
 */
fun Window.fillScreenBehindSystemBars(pageColor: Int, imePadding: Boolean = false) {
    setBackgroundDrawable(ColorDrawable(pageColor))
    // The window, not the system, paints behind the bars (otherwise dialogs get black bars).
    addFlags(WindowManager.LayoutParams.FLAG_DRAWS_SYSTEM_BAR_BACKGROUNDS)
    WindowCompat.setDecorFitsSystemWindows(this, false)
    // Dialog windows keep clear of the bars by default; let this one cover them too.
    // Both fields are newer than minSdk; older Android versions crash on them, so they get bar colours instead.
    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
        attributes = attributes.apply {
            fitInsetsTypes = 0
            layoutInDisplayCutoutMode = WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_ALWAYS
        }
    } else {
        @Suppress("DEPRECATION")
        statusBarColor = pageColor
        @Suppress("DEPRECATION")
        navigationBarColor = pageColor
    }
    val lightBars = ColorUtils.calculateLuminance(pageColor) > 0.5
    WindowCompat.getInsetsController(this, decorView).apply {
        isAppearanceLightStatusBars = lightBars
        isAppearanceLightNavigationBars = lightBars
    }
    val content = decorView.findViewById<View>(android.R.id.content)
    ViewCompat.setOnApplyWindowInsetsListener(content) { view, insets ->
        var types = WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout()
        if (imePadding) types = types or WindowInsetsCompat.Type.ime()
        val bars = insets.getInsets(types)
        view.setPadding(bars.left, bars.top, bars.right, bars.bottom)
        WindowInsetsCompat.CONSUMED
    }
    ViewCompat.requestApplyInsets(content)
}
