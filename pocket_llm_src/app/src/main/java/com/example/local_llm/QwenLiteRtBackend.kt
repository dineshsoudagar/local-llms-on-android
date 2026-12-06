package com.example.local_llm

import android.content.Context
import android.util.Log
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Conversation
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.Contents
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.google.ai.edge.litertlm.Message
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.collect
import kotlinx.coroutines.withContext

class QwenLiteRtBackend(
    private val context: Context,
    private val spec: ModelDescriptor,
    private val modelFileResolver: ModelFileResolver,
    private val runtimeSettings: ModelRuntimeSettings = ModelRuntimeSettings(
        ModelRuntimeSettingsLimits.LITERT_DEFAULT_CONTEXT_LENGTH
    ),
    private val initializationPolicy: BackendInitializationPolicy = BackendInitializationPolicy()
) : ChatBackend {

    override val capabilities = BackendCapabilities(
        supportsNativeToolCalling = spec is QwenLiteRtSpec,
        contextWindowTokens = runtimeSettings.contextLengthTokens
    )

    companion object {
        private const val TAG = "QwenLiteRtBackend"
        private const val THOUGHT_CHANNEL_NAME = "thought"
    }

    private lateinit var engine: Engine
    private var runningOnGpu = false
    private var nativeGenerationStarted = false
    private var conversation: Conversation? = null

    private val tokenCalibration = TokenEstimateCalibration()

    override val minimumOutputReserveTokens: Int
        get() = liteRtMinimumOutputReserve(capabilities.contextWindowTokens)

    override fun estimateSerializedPromptTokens(request: InferenceRequest): Int =
        tokenCalibration.apply(rawPromptTokenEstimate(request))

    override suspend fun initialize() = withContext(Dispatchers.IO) {
        val modelFile = modelFileResolver.resolveModelFile(spec)

        if (initializationPolicy.cpuOnly) {
            // A previous GPU load crashed the process in native code; never retry the GPU path.
            engine = createInitializedEngine(modelFile.absolutePath, Backend.CPU()).getOrElse { cpuError ->
                throw IllegalStateException(
                    "Failed to initialize LiteRT-LM on CPU (GPU is disabled after a previous crash): ${cpuError.message}",
                    cpuError
                )
            }
            return@withContext
        }

        val gpuResult = createInitializedEngine(modelFile.absolutePath, Backend.GPU())
        runningOnGpu = gpuResult.isSuccess

        engine = gpuResult.getOrElse { gpuError ->
            if (!initializationPolicy.allowCpuFallback) {
                throw IllegalStateException(
                    "Failed to initialize LiteRT-LM on GPU. CPU fallback was skipped because this load is already a memory risk: ${gpuError.message}",
                    gpuError
                )
            }
            createInitializedEngine(modelFile.absolutePath, Backend.CPU()).getOrElse { cpuError ->
                throw IllegalStateException(
                    "Failed to initialize LiteRT-LM GPU (${gpuError.message}) and CPU (${cpuError.message}).",
                    cpuError
                )
            }
        }
    }

    private fun createInitializedEngine(modelPath: String, backend: Backend): Result<Engine> {
        var candidate: Engine? = null
        return runCatching {
            candidate = Engine(
                EngineConfig(
                    modelPath = modelPath,
                    backend = backend,
                    maxNumTokens = runtimeSettings.contextLengthTokens,
                    cacheDir = context.cacheDir.absolutePath
                )
            )
            candidate!!.initialize()
            candidate!!
        }.onFailure {
            candidate?.let { failed ->
                runCatching { failed.close() }
            }
        }
    }

    override suspend fun resetConversation(
        history: List<ChatTurn>,
        thinkingEnabled: Boolean,
        modelInstruction: String
    ) {
        val boundedHistory = fitHistoryWithinContext(
            InferenceRequest(
                history = history,
                thinkingEnabled = thinkingEnabled,
                modelInstruction = modelInstruction
            )
        )
        recreateConversation(boundedHistory, thinkingEnabled, modelInstruction)
    }

    override suspend fun streamReply(
        request: InferenceRequest,
        onPartial: (BackendResponse) -> Unit
    ): BackendResponse = withContext(Dispatchers.IO) {
        var emitted = false
        try {
            streamReplyOnce(request) { response ->
                emitted = true
                onPartial(response)
            }
        } catch (error: Exception) {
            // The GPU engine can load and still fail on the first reply (e.g. no OpenCL for the
            // sampler). Reload on CPU once and retry, so the user gets an answer instead of nothing.
            if (error is CancellationException || !runningOnGpu || !nativeGenerationStarted || emitted ||
                !initializationPolicy.allowCpuFallback
            ) throw error
            Log.w(TAG, "GPU generation failed for ${spec.displayName}; reloading on CPU.", error)
            reloadOnCpu()
            streamReplyOnce(request, onPartial)
        }
    }

    private fun reloadOnCpu() {
        closeConversation()
        runCatching { engine.close() }
        runningOnGpu = false
        ModelLoadRecoveryStore(context).markGpuUnsafe(spec.id)
        val modelPath = modelFileResolver.resolveModelFile(spec).absolutePath
        engine = createInitializedEngine(modelPath, Backend.CPU()).getOrElse { cpuError ->
            throw IllegalStateException("GPU generation failed and CPU reload failed: ${cpuError.message}", cpuError)
        }
    }

    private suspend fun streamReplyOnce(
        request: InferenceRequest,
        onPartial: (BackendResponse) -> Unit
    ): BackendResponse {
        nativeGenerationStarted = false
        require(request.imageFilePaths.isEmpty()) {
            "This text model does not support direct image input. Use OCR."
        }
        require(request.nativeAudioInputs.isEmpty()) {
            "This text model does not support native audio input."
        }
        val boundedHistory = fitHistoryWithinContext(request)
        require(
            boundedHistory.isNotEmpty() &&
                (boundedHistory.last().role == ChatRole.USER || boundedHistory.last().isToolResult)
        ) {
            "Qwen LiteRT backend expects the final history turn to be a user or tool message."
        }

        val initialHistory = boundedHistory.dropLast(1)
        val userTurn = boundedHistory.last()
        recreateConversation(
            initialHistory,
            request.thinkingEnabled,
            request.modelInstruction,
            request.tools
        )

        val activeConversation = conversation
            ?: throw IllegalStateException("Conversation was not created.")

        val rawOutputBuilder = StringBuilder()
        val channelThinkingBuilder = StringBuilder()

        var externalToolCalls = emptyList<ExternalToolCall>()
        nativeGenerationStarted = true
        activeConversation.sendMessageAsync(userTurn.toLiteRtMessage()).collect { message ->
            val chunkText = message.visibleText()
            if (chunkText.isNotEmpty()) {
                rawOutputBuilder.append(chunkText)
            }

            val thoughtChunk = message.channels[THOUGHT_CHANNEL_NAME].orEmpty()
            if (thoughtChunk.isNotEmpty()) {
                channelThinkingBuilder.append(thoughtChunk)
            }

            val parsed = if (spec is CustomLiteRtSpec) {
                BackendResponse(rawOutputBuilder.toString(), toolCalls = externalToolCalls)
            } else QwenResponseParser.parseVisibleResponse(
                    rawOutput = rawOutputBuilder.toString(),
                    channelThinking = channelThinkingBuilder.toString().takeIf { it.isNotBlank() }
                )
            if (message.toolCalls.isNotEmpty()) {
                externalToolCalls = nativeToolCallsToExternal(
                    message.toolCalls,
                    externalToolCalls,
                    request.parallelToolCalls
                )
            }
            onPartial(
                parsed.copy(toolCalls = externalToolCalls)
            )
        }

        val finalResponse = if (spec is CustomLiteRtSpec) {
            BackendResponse(rawOutputBuilder.toString())
        } else QwenResponseParser.parseVisibleResponse(
            rawOutput = rawOutputBuilder.toString(),
            channelThinking = channelThinkingBuilder.toString().takeIf { it.isNotBlank() }
        )
        observeTokenUsage(
            tokenCalibration,
            activeConversation,
            request.copy(history = boundedHistory),
            rawOutputBuilder.toString() + channelThinkingBuilder.toString()
        )
        return finalResponse.copy(toolCalls = externalToolCalls)
    }

    override fun probeContextFill(fillerParts: List<String>, onFilled: (Int) -> Unit): Int {
        closeConversation()
        return engine.createConversation(
            ConversationConfig(channels = emptyList(), automaticToolCalling = false)
        ).use { probe ->
            fillerParts.forEachIndexed { index, part ->
                val outputTokens = if (index == fillerParts.lastIndex) {
                    CONTEXT_PROBE_OUTPUT_TOKENS
                } else {
                    CONTEXT_PROBE_PART_OUTPUT_TOKENS
                }
                probe.sendMessage(Message.user(part), maxOutputToken = outputTokens)
                onFilled(probe.getTokenCount())
            }
            probe.getTokenCount()
        }
    }

    override fun cancelGeneration() {
        conversation?.cancelProcess()
    }

    override fun close() {
        closeConversation()
        if (::engine.isInitialized && engine.isInitialized()) {
            engine.close()
        }
    }

    private fun recreateConversation(
        history: List<ChatTurn>,
        thinkingEnabled: Boolean,
        modelInstruction: String,
        tools: List<ExternalToolDefinition> = emptyList()
    ) {
        closeConversation()
        conversation = engine.createConversation(
            ConversationConfig(
                systemInstruction = Contents.of(buildSystemInstruction(thinkingEnabled, modelInstruction)),
                initialMessages = history.map { turn ->
                    turn.toLiteRtMessage()
                },
                tools = externalToolProviders(tools),
                automaticToolCalling = false,
                channels = if (spec is CustomLiteRtSpec || (spec is QwenLiteRtSpec && !thinkingEnabled)) emptyList() else null
            )
        )
    }

    private fun buildSystemInstruction(thinkingEnabled: Boolean, modelInstruction: String): String {
        if (spec !is QwenLiteRtSpec || !spec.thinkingModeAvailable) {
            return modelInstruction.trim()
        }

        val thinkingDirective = if (thinkingEnabled) "/think" else "/no_think"
        return "$modelInstruction $thinkingDirective".trim()
    }

    private fun closeConversation() {
        val currentConversation = conversation ?: return
        runCatching { currentConversation.close() }
        conversation = null
    }
}
