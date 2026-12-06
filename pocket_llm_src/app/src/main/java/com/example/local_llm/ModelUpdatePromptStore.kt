package com.example.local_llm

import android.content.Context

/** Remembers that the user chose to keep an older model file, per replacement file. */
class ModelUpdatePromptStore(context: Context) {
    private val prefs = context.getSharedPreferences("model_update_prompt", Context.MODE_PRIVATE)

    fun isKept(descriptor: ModelDescriptor): Boolean = prefs.getBoolean(key(descriptor), false)

    fun keep(descriptor: ModelDescriptor) {
        prefs.edit().putBoolean(key(descriptor), true).apply()
    }

    /** Set when the old file was deleted before its replacement downloads. */
    fun markReplacing(descriptor: ModelDescriptor) {
        prefs.edit().putBoolean("replacing_" + descriptor.id, true).apply()
    }

    fun consumeReplacing(descriptor: ModelDescriptor): Boolean {
        val key = "replacing_" + descriptor.id
        if (!prefs.getBoolean(key, false)) return false
        prefs.edit().remove(key).apply()
        return true
    }

    private fun key(descriptor: ModelDescriptor) = "keep_" + descriptor.downloadFiles.joinToString { it.localFileName }
}
