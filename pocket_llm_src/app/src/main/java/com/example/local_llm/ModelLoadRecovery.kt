package com.example.local_llm

import android.app.ActivityManager
import android.app.ApplicationExitInfo
import android.content.Context
import android.os.Build
import androidx.annotation.RequiresApi
import java.util.UUID

enum class ModelLoadPhase {
    INITIALIZING,
    FAILED
}

data class ModelLoadRecord(
    val modelId: String,
    val attemptId: String,
    val phase: ModelLoadPhase,
    val timestampMillis: Long,
    val failureReason: String? = null
)

/** Why the process died while a model load was in flight, as reported by Android. */
enum class InterruptedLoadCause {
    NATIVE_CRASH,
    LOW_MEMORY,

    /** The user had left or closed the app, or it was updated: this says nothing about the model. */
    APP_LEFT,
    UNKNOWN;

    companion object {
        /** Turns Android's exit record (API 30+) into a cause. [importance] tells whether the app was still in use. */
        fun of(exitReason: Int, importance: Int): InterruptedLoadCause = when (exitReason) {
            ApplicationExitInfo.REASON_CRASH_NATIVE -> NATIVE_CRASH
            ApplicationExitInfo.REASON_CRASH,
            ApplicationExitInfo.REASON_ANR,
            ApplicationExitInfo.REASON_INITIALIZATION_FAILURE -> UNKNOWN
            ApplicationExitInfo.REASON_USER_REQUESTED,
            ApplicationExitInfo.REASON_PACKAGE_UPDATED -> APP_LEFT
            else -> when {
                importance >= ActivityManager.RunningAppProcessInfo.IMPORTANCE_CACHED -> APP_LEFT
                exitReason == ApplicationExitInfo.REASON_LOW_MEMORY -> LOW_MEMORY
                else -> UNKNOWN
            }
        }
    }
}

/** What a load failure message says went wrong, so the recovery dialog can give fitting advice. */
enum class ModelLoadFailureKind {
    UNSUPPORTED_ARCHITECTURE,
    OUT_OF_MEMORY,
    DAMAGED_FILE,
    OTHER;

    companion object {
        fun of(reason: String?): ModelLoadFailureKind {
            val text = reason?.lowercase() ?: return OTHER
            return when {
                "unknown model architecture" in text || "unknown architecture" in text ->
                    UNSUPPORTED_ARCHITECTURE
                listOf("out of memory", "failed to allocate", "unable to allocate", "ran out of memory")
                    .any { it in text } -> OUT_OF_MEMORY
                listOf("invalid magic", "failed to read", "not within the file bounds", "truncated", "corrupt")
                    .any { it in text } -> DAMAGED_FILE
                else -> OTHER
            }
        }
    }
}

class ModelLoadCoordinator(initialRecord: ModelLoadRecord? = null) {
    var record: ModelLoadRecord? = initialRecord
        private set

    /** A load cut short becomes a failure, unless the user had left the app: then it may simply load again. */
    fun recoverInterrupted(
        nowMillis: Long,
        cause: InterruptedLoadCause = InterruptedLoadCause.UNKNOWN
    ): ModelLoadRecord? {
        val current = record ?: return null
        if (current.phase == ModelLoadPhase.INITIALIZING) {
            record = if (cause == InterruptedLoadCause.APP_LEFT) {
                null
            } else {
                current.copy(
                    phase = ModelLoadPhase.FAILED,
                    timestampMillis = nowMillis,
                    failureReason = interruptedReason(cause)
                )
            }
        }
        return record
    }

    private fun interruptedReason(cause: InterruptedLoadCause): String = when (cause) {
        InterruptedLoadCause.NATIVE_CRASH ->
            "The app stopped while this model was loading because the on-device runtime crashed. " +
                "GPU acceleration will be skipped for this model on the next attempt."
        InterruptedLoadCause.LOW_MEMORY ->
            "The app stopped while this model was loading because Android ran out of memory. " +
                "Try a smaller model, a shorter context length, or closing other apps."
        InterruptedLoadCause.APP_LEFT, InterruptedLoadCause.UNKNOWN ->
            "The app stopped while this model was loading. It will not be retried automatically."
    }

    fun shouldAutoLoad(modelId: String): Boolean {
        val current = record ?: return true
        return current.modelId != modelId || current.phase != ModelLoadPhase.FAILED
    }

    fun begin(modelId: String, nowMillis: Long, attemptId: String = UUID.randomUUID().toString()): ModelLoadRecord {
        return ModelLoadRecord(
            modelId = modelId,
            attemptId = attemptId,
            phase = ModelLoadPhase.INITIALIZING,
            timestampMillis = nowMillis
        ).also { record = it }
    }

    fun succeed(modelId: String, attemptId: String): Boolean {
        if (!matchesInitializing(modelId, attemptId)) return false
        record = null
        return true
    }

    fun fail(modelId: String, attemptId: String, reason: String, nowMillis: Long): Boolean {
        if (!matchesInitializing(modelId, attemptId)) return false
        record = record!!.copy(
            phase = ModelLoadPhase.FAILED,
            timestampMillis = nowMillis,
            failureReason = reason
        )
        return true
    }

    fun cancel(modelId: String, attemptId: String): Boolean {
        if (!matchesInitializing(modelId, attemptId)) return false
        record = null
        return true
    }

    fun clearForModel(modelId: String): Boolean {
        if (record?.modelId != modelId) return false
        record = null
        return true
    }

    fun replace(record: ModelLoadRecord?) {
        this.record = record
    }

    private fun matchesInitializing(modelId: String, attemptId: String): Boolean {
        val current = record ?: return false
        return current.modelId == modelId &&
            current.attemptId == attemptId &&
            current.phase == ModelLoadPhase.INITIALIZING
    }
}

class ModelLoadRecoveryStore(context: Context) {
    companion object {
        private const val PREFS_NAME = "pocket_chat_model_load_recovery"
        private const val GPU_SAFETY_PREFS_NAME = "pocket_chat_gpu_safety"
        private const val GPU_UNSAFE_PREFIX = "gpu_unsafe_"
        private const val KEY_MODEL_ID = "model_id"
        private const val KEY_ATTEMPT_ID = "attempt_id"
        private const val KEY_PHASE = "phase"
        private const val KEY_TIMESTAMP = "timestamp"
        private const val KEY_FAILURE_REASON = "failure_reason"
    }

    private val prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
    // Kept separate so clearing the load record does not re-enable a GPU path that crashed.
    private val gpuSafetyPrefs = context.getSharedPreferences(GPU_SAFETY_PREFS_NAME, Context.MODE_PRIVATE)
    private val runtimeIdentity = "${Build.FINGERPRINT}/${BuildConfig.VERSION_CODE}"

    /** A native crash during load disables GPU for this model until the OS or app is updated. */
    fun markGpuUnsafe(modelId: String) {
        gpuSafetyPrefs.edit().putString(GPU_UNSAFE_PREFIX + modelId, runtimeIdentity).commit()
    }

    fun isGpuUnsafe(modelId: String): Boolean {
        return gpuSafetyPrefs.getString(GPU_UNSAFE_PREFIX + modelId, null) == runtimeIdentity
    }

    fun load(): ModelLoadRecord? {
        val modelId = prefs.getString(KEY_MODEL_ID, null) ?: return null
        val attemptId = prefs.getString(KEY_ATTEMPT_ID, null) ?: return null
        val phase = prefs.getString(KEY_PHASE, null)
            ?.let { runCatching { ModelLoadPhase.valueOf(it) }.getOrNull() }
            ?: return null
        return ModelLoadRecord(
            modelId = modelId,
            attemptId = attemptId,
            phase = phase,
            timestampMillis = prefs.getLong(KEY_TIMESTAMP, 0L),
            failureReason = prefs.getString(KEY_FAILURE_REASON, null)
        )
    }

    fun save(record: ModelLoadRecord?) {
        if (record == null) {
            prefs.edit().clear().commit()
            return
        }
        prefs.edit()
            .putString(KEY_MODEL_ID, record.modelId)
            .putString(KEY_ATTEMPT_ID, record.attemptId)
            .putString(KEY_PHASE, record.phase.name)
            .putLong(KEY_TIMESTAMP, record.timestampMillis)
            .putString(KEY_FAILURE_REASON, record.failureReason)
            .commit()
    }
}

object ProcessExitInspector {
    /** Reads Android's record of the previous process death (API 30+) to explain an interrupted load. */
    fun interruptedLoadCause(context: Context, loadStartedAtMillis: Long): InterruptedLoadCause {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.R) return InterruptedLoadCause.UNKNOWN
        return runCatching { lastExitCause(context, loadStartedAtMillis) }
            .getOrDefault(InterruptedLoadCause.UNKNOWN)
    }

    @RequiresApi(Build.VERSION_CODES.R)
    private fun lastExitCause(context: Context, loadStartedAtMillis: Long): InterruptedLoadCause {
        val exitInfo = context.getSystemService(ActivityManager::class.java)
            ?.getHistoricalProcessExitReasons(context.packageName, 0, 0)
            // The list also holds helper processes such as WebView's. The newest record comes first.
            ?.firstOrNull { it.processName == context.applicationInfo.processName }
            ?: return InterruptedLoadCause.UNKNOWN
        if (exitInfo.timestamp < loadStartedAtMillis) return InterruptedLoadCause.UNKNOWN
        return InterruptedLoadCause.of(exitInfo.reason, exitInfo.importance)
    }
}
