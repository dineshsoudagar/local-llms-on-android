package com.example.local_llm

import android.content.Context

object SharedChatControllerRegistry {
    private data class Entry(
        val modelId: String,
        val controller: PersistentChatController
    )

    private var entry: Entry? = null

    @Synchronized
    fun getOrCreate(
        context: Context,
        descriptor: ModelDescriptor,
        initializationPolicy: BackendInitializationPolicy = BackendInitializationPolicy()
    ): PersistentChatController {
        val current = entry
        if (current?.modelId == descriptor.id) {
            return current.controller
        }

        current?.controller?.close()
        val gpuUnusable = ModelLoadRecoveryStore(context.applicationContext).isGpuUnsafe(descriptor.id) ||
            (descriptor.isLiteRtLmModel() && !OpenClSupport.available)
        val effectivePolicy = if (gpuUnusable) {
            initializationPolicy.copy(allowCpuFallback = true, cpuOnly = true)
        } else {
            initializationPolicy
        }
        val controller = PersistentChatController(context.applicationContext, descriptor, effectivePolicy)
        entry = Entry(descriptor.id, controller)
        return controller
    }

    @Synchronized
    fun register(modelId: String, controller: PersistentChatController) {
        entry = Entry(modelId, controller)
    }

    @Synchronized
    fun peek(modelId: String): PersistentChatController? {
        return entry?.takeIf { it.modelId == modelId }?.controller
    }

    /** The model that is loaded for the chat right now, with its controller. */
    @Synchronized
    fun current(): Pair<String, PersistentChatController>? = entry?.let { it.modelId to it.controller }

    private fun ModelDescriptor.isLiteRtLmModel(): Boolean =
        this is GemmaLiteRtSpec || this is QwenLiteRtSpec || this is CustomLiteRtSpec

    @Synchronized
    fun clearIf(controller: PersistentChatController?) {
        if (controller != null && entry?.controller === controller) {
            entry = null
        }
    }
}
