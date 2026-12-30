package com.example.local_llm

import android.os.Build
import android.os.SystemClock
import android.view.Choreographer
import android.view.View
import android.view.ViewTreeObserver
import android.view.inspector.WindowInspector
import androidx.annotation.RequiresApi

/**
 * Keeps the app responsive while a model loads on the GPU.
 *
 * LiteRT-LM keeps the GPU busy for seconds without a break (google-ai-edge/LiteRT-LM#4315). The first frame
 * then waits for the GPU, and a second one blocks the main thread behind it, which Android reports as "not
 * responding". While a model loads, a new frame is only drawn once the previous one is finished, so a busy
 * GPU stops the picture but not the app. All windows (chat, dialogs, sheets) share one drawing thread, so
 * they share this gate too.
 *
 * Android reports finished frames from version 10 on; older versions are not covered. Opening or closing a
 * window and leaving the app need the drawing thread itself and can still wait.
 */
internal object LoadingFrameGate {

    private val loading = HashSet<Any>()
    private var gate: Gate? = null

    /** Main thread only. [owner] is the screen that shows the load; it must report false when it goes away. */
    fun setLoading(owner: Any, isLoading: Boolean) {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) return
        if (isLoading) loading.add(owner) else loading.remove(owner)
        if (loading.isNotEmpty() && gate == null) {
            gate = Gate().also { it.open() }
        } else if (loading.isEmpty()) {
            gate?.close()
            gate = null
        }
    }

    @RequiresApi(Build.VERSION_CODES.Q)
    private class Gate : Choreographer.FrameCallback {
        private val windows = HashMap<View, WindowWatch>()
        private var unfinished: WindowWatch? = null
        private var unfinishedSince = 0L

        /** The window that was held back first; it draws next, so an animation cannot keep others waiting. */
        private var next: WindowWatch? = null

        fun open() = doFrame(0L)

        /** Runs before windows draw, so a new dialog is watched from its first frame on. */
        override fun doFrame(frameTimeNanos: Long) {
            val roots = WindowInspector.getGlobalWindowViews()
            windows.keys.filter { it !in roots }.forEach { windows.remove(it)?.stop() }
            roots.forEach { root -> windows.getOrPut(root) { WindowWatch(root).also { it.start() } } }
            Choreographer.getInstance().postFrameCallback(this)
        }

        fun close() {
            Choreographer.getInstance().removeFrameCallback(this)
            windows.values.forEach { it.stop() }
            windows.clear()
        }

        private fun mayDraw(window: WindowWatch): Boolean {
            val busy = unfinished?.takeIf {
                it.isShown() && SystemClock.uptimeMillis() - unfinishedSince < MAX_WAIT_MS
            }
            val turn = next?.takeIf { it.isShown() && it.root.isDirty }
            if (busy != null || (turn != null && turn !== window)) {
                if (turn == null && window !== busy) next = window
                return false
            }
            next = null
            return true
        }

        private inner class WindowWatch(val root: View) :
            ViewTreeObserver.OnPreDrawListener, ViewTreeObserver.OnDrawListener {
            private var reportRequested = false

            fun start() {
                root.viewTreeObserver.addOnPreDrawListener(this)
                root.viewTreeObserver.addOnDrawListener(this)
            }

            fun stop() {
                root.viewTreeObserver.removeOnPreDrawListener(this)
                root.viewTreeObserver.removeOnDrawListener(this)
                root.invalidate()
            }

            /** A hidden window's last frame may never be reported. */
            fun isShown() = root.isAttachedToWindow && root.windowVisibility == View.VISIBLE

            override fun onPreDraw(): Boolean {
                if (!mayDraw(this)) return false
                // Without changes on screen Android draws nothing and reports nothing.
                if (!reportRequested && root.isDirty) {
                    reportRequested = true
                    root.viewTreeObserver.registerFrameCommitCallback {
                        reportRequested = false
                        if (unfinished === this) unfinished = null
                    }
                }
                return true
            }

            // Only a frame that is really drawn counts; another listener may still cancel it before.
            override fun onDraw() {
                if (!reportRequested) return
                unfinished = this
                unfinishedSince = SystemClock.uptimeMillis()
            }
        }
    }

    /** Draws again after this time, in case Android never reports the frame. */
    private const val MAX_WAIT_MS = 20_000L
}
