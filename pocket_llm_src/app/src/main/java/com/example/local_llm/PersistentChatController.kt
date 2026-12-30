package com.example.local_llm

import android.content.Context
import android.os.SystemClock
import android.util.Log
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.util.UUID

data class ActiveChatSnapshot(
    val sessionId: String?,
    val createdAtMillis: Long,
    val turns: List<ChatTurn>,
    val activeAttachmentId: String? = null,
    val compaction: ChatCompaction? = null
)

data class ChatNotice(val id: Int, val message: String)

class PersistentChatController(
    context: Context,
    private val modelDescriptor: ModelDescriptor,
    private val initializationPolicy: BackendInitializationPolicy = BackendInitializationPolicy()
) {

    companion object {
        private val backendReleaseScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)

        private const val MIN_SPEED_SAMPLE_MILLIS = 300L
        // Roughly 10 tokens worth of text before live markdown rendering kicks in.
        private const val MARKDOWN_STREAM_CHAR_THRESHOLD = 40
        private const val TABLE_MARKDOWN_UPDATE_WORD_STEP = 50
        private const val TABLE_MARKDOWN_UPDATE_CHAR_STEP = 220
        private const val MATH_MARKDOWN_UPDATE_WORD_STEP = 24
        private const val MATH_MARKDOWN_UPDATE_CHAR_STEP = 180
        private const val MATH_MARKDOWN_UPDATE_MIN_INTERVAL_MS = 650L
        private const val MAX_SYNTHESIS_ROUNDS = 8
        private const val TAG = "PersistentChatController"
        private const val COMPACTING_STATUS_TEXT = "Summarizing earlier messages to stay within the context…"
        private const val SUMMARY_FAILED_TEXT =
            "Could not summarize earlier messages. The oldest ones are left out instead."
        private val TABLE_SEPARATOR_REGEX = Regex("^\\|?(?:\\s*:?-{3,}:?\\s*\\|)+\\s*:?-{3,}:?\\s*\\|?$")
        private val LATEX_DELIMITER_REGEX = Regex(
            """\\\[|\\\]|\\\(|\\\)|\${'$'}\${'$'}|(?<!\\)\${'$'}(?=\S*[A-Za-z\\_^{}=+\-*/<>])"""
        )
        private val LATEX_COMMAND_REGEX = Regex(
            """\\(?:begin|end|frac|sqrt|sum|prod|int|lim|left|right|cdot|times|div|pm|mp|leq|geq|neq|approx|alpha|beta|gamma|delta|theta|lambda|mu|pi|sigma|omega|infty)\b"""
        )
    }

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    private val appContext = context.applicationContext
    private val sessionStore = ChatSessionStore(appContext)
    private val modelInstructionStore = ModelInstructionStore(appContext)
    private val contextGuard = ContextMemoryGuard(appContext)
    private val savedRuntimeSettings = ModelRuntimeSettingsStore(appContext).load(modelDescriptor)
    val contextDecision: ContextDecision =
        contextGuard.decide(modelDescriptor, savedRuntimeSettings.contextLengthTokens)
    private val modelRuntimeSettings =
        savedRuntimeSettings.copy(contextLengthTokens = contextDecision.effectiveTokens)
    private val backend: ChatBackend
    private val committedTurns = mutableListOf<ChatTurn>()
    private var compaction: ChatCompaction? = null
    private val _state = MutableStateFlow(
        ChatUiState(
            title = "Pocket LLM - ${modelDescriptor.displayName}",
            statusMessage = MODEL_LOADING_STATUS_MESSAGE,
            isLoading = true,
            supportsThinking = modelDescriptor.supportsThinking
        )
    )

    val state: StateFlow<ChatUiState> = _state.asStateFlow()

    private var generationJob: Job? = null
    private var latestGenerationResult: CompletableDeferred<BackendResponse>? = null
    private var initializationJob: Job? = null
    private var streamingAssistantTurn: ChatTurn? = null
    private var thinkingEnabled = false
    private var contextUsageKey: List<Any?>? = null
    private var contextUsageTokens = 0
    private var contextBreakdown = ContextBreakdown()
    private var liveMarkdownEnabled = false
    private var currentGenerationId: Long = 0L
    private var currentSessionId: String? = null
    private var currentSessionCreatedAtMillis: Long = 0L
    private var preparedPromptUserTurnId: String? = null
    private var preparedPromptTurnIds: Set<String> = emptySet()
    private var lastPublishedMarkdownWordCount: Int = 0
    private var lastPublishedMarkdownTextLength: Int = 0
    private var lastPublishedMarkdownAtMillis: Long = 0L
    private var currentGenerationStartedAtMillis: Long? = null
    private var firstOutputAtMillis: Long? = null
    private var currentThinkingStartedAtMillis: Long? = null
    private var currentThinkingFinishedAtMillis: Long? = null
    private var currentGenerationImageFilePaths: List<String> = emptyList()
    private var currentNativeAudioInputs: List<NativeAudioInput> = emptyList()
    private var currentAttachmentContext: AttachmentContext? = null
    private var activeAttachmentId: String? = null

    init {
        val modelFileResolver = ModelFileResolver(appContext)
        backend = when (modelDescriptor) {
            is OnnxQwenSpec -> OnnxChatBackend(appContext, modelDescriptor, modelFileResolver, modelRuntimeSettings)
            is GemmaLiteRtSpec -> GemmaLiteRtBackend(
                appContext,
                modelDescriptor,
                modelFileResolver,
                modelRuntimeSettings,
                initializationPolicy
            )
            is QwenLiteRtSpec -> QwenLiteRtBackend(
                appContext,
                modelDescriptor,
                modelFileResolver,
                modelRuntimeSettings,
                initializationPolicy
            )
            is CustomLiteRtSpec -> GemmaLiteRtBackend(
                appContext,
                modelDescriptor,
                modelFileResolver,
                modelRuntimeSettings,
                initializationPolicy
            )
            is ImageGenSpec -> throw IllegalArgumentException("${modelDescriptor.displayName} is not a chat model.")
            is GgufSpec -> LlamaFeature.instance?.createBackend(appContext, modelDescriptor, modelFileResolver, modelRuntimeSettings)
                ?: throw IllegalArgumentException("${modelDescriptor.displayName} is not supported without the llama feature.")
        }
    }

    fun initialize(
        activeChatSnapshot: ActiveChatSnapshot? = null,
        onComplete: (Result<Unit>) -> Unit = {}
    ): Job {
        val snapshotToRestore = activeChatSnapshot?.takeIf {
            it.turns.isNotEmpty() || it.sessionId != null || it.activeAttachmentId != null
        }
        if (snapshotToRestore != null) {
            restoreActiveChat(snapshotToRestore)
            publishState(isLoading = true, isReady = false)
        }

        initializationJob?.cancel()
        return scope.launch {
            try {
                withContext(Dispatchers.IO) {
                    initializeBackendTracked()
                    if (snapshotToRestore != null) {
                        backend.resetConversation(
                            modelHistory(),
                            thinkingEnabled,
                            modelInstruction()
                        )
                    } else {
                        resetConversationForFreshSession()
                    }
                }

                publishState(
                    statusMessage = MODEL_READY_STATUS_MESSAGE,
                    isLoading = false,
                    isReady = true
                )
                onComplete(Result.success(Unit))
            } catch (_: CancellationException) {
                publishState(statusMessage = "Model loading cancelled.", isLoading = false, isReady = false)
            } catch (error: OutOfMemoryError) {
                runCatching { backend.close() }
                val message = "Not enough memory to initialize ${modelDescriptor.displayName}."
                publishState(statusMessage = "Error: $message", isLoading = false, isReady = false)
                onComplete(Result.failure(IllegalStateException(message, error)))
            } catch (error: LinkageError) {
                // A missing or broken native engine library must not take the app down.
                runCatching { backend.close() }
                val message = "${modelDescriptor.displayName} cannot run on this phone."
                publishState(statusMessage = "Error: $message", isLoading = false, isReady = false)
                onComplete(Result.failure(IllegalStateException(message, error)))
            } catch (e: Exception) {
                runCatching { backend.close() }
                publishState(
                    statusMessage = "Error: ${e.message ?: "Unknown error."}",
                    isLoading = false,
                    isReady = false
                )
                onComplete(Result.failure(e))
            } finally {
                initializationJob = null
            }
        }.also { initializationJob = it }
    }

    fun cancelInitialization() {
        initializationJob?.cancel(CancellationException("Model loading cancelled."))
        initializationJob = null
    }

    fun setThinkingEnabled(enabled: Boolean) {
        thinkingEnabled = enabled
    }

    fun isThinkingEnabled(): Boolean {
        return thinkingEnabled
    }

    fun snapshotActiveChat(): ActiveChatSnapshot {
        return ActiveChatSnapshot(
            sessionId = currentSessionId,
            createdAtMillis = currentSessionCreatedAtMillis,
            turns = committedTurns.toList(),
            activeAttachmentId = activeAttachmentId,
            compaction = compaction
        )
    }

    fun ensureSessionId(): String {
        ensureActiveSession()
        return requireNotNull(currentSessionId)
    }

    fun setActiveAttachment(attachmentId: String?) {
        activeAttachmentId = attachmentId
        persistCurrentSession()
        publishState()
    }

    fun restoreAttachmentSession(sessionId: String) {
        if (currentSessionId == null && committedTurns.isEmpty()) {
            currentSessionId = sessionId
            currentSessionCreatedAtMillis = System.currentTimeMillis()
        }
    }

    fun buildAttachmentContext(
        descriptor: AttachmentDescriptor,
        chunks: List<AttachmentChunk>,
        userPrompt: String
    ): AttachmentContext {
        val outputReserve = attachmentOutputReserve()
        val baseHistory = attachmentPriorHistory(modelHistory())
        val modelInstruction = modelInstruction()
        val promptFits: (String) -> Boolean = { prompt ->
            runCatching {
                backend.requirePromptFits(
                    InferenceRequest(
                        history = baseHistory + ChatTurn(role = ChatRole.USER, text = prompt),
                        thinkingEnabled = thinkingEnabled,
                        modelInstruction = modelInstruction,
                        outputTokenReserve = outputReserve
                    )
                )
            }.isSuccess
        }
        val measuredChunks = chunks.map { chunk ->
            chunk.copy(estimatedTokens = backend.estimateTokens(chunk.text))
        }
        val task = AttachmentTaskRouter.route(userPrompt)
        val sourceTokens = measuredChunks.sumOf(AttachmentChunk::estimatedTokens)
        require(task != AttachmentTask.SUMMARY || sourceTokens <= AttachmentLimits.MAX_SUMMARY_SOURCE_TOKENS) {
            "Whole-document summaries are limited to 100,000 source tokens."
        }
        require(task != AttachmentTask.TRANSFORMATION || sourceTokens <= AttachmentLimits.MAX_TRANSFORMATION_SOURCE_TOKENS) {
            "Whole-document transformations are limited to 25,000 source tokens."
        }
        val limitProbe = InferenceRequest(
            history = baseHistory + ChatTurn(role = ChatRole.USER, text = userPrompt),
            thinkingEnabled = thinkingEnabled,
            modelInstruction = modelInstruction,
            outputTokenReserve = outputReserve
        )
        val plan = AttachmentPromptPlanner(promptFits).plan(
            measuredChunks,
            userPrompt,
            backend.promptTokenLimit(limitProbe)
        )
        return AttachmentContext(
            attachmentId = descriptor.id,
            displayName = descriptor.displayName,
            route = descriptor.processingRoute,
            contextText = plan.batches.firstOrNull()?.prompt.orEmpty(),
            sourceRefs = plan.batches.flatMap { it.chunks }.map(AttachmentChunk::source).distinct(),
            task = plan.task,
            promptBatches = plan.batches.map(AttachmentPromptBatch::prompt),
            requiresFinalSynthesis = plan.requiresFinalSynthesis
        )
    }

    /**
     * Runs [prompt] on each audio segment with the loaded model's own audio input and joins the
     * cleaned replies. Runs outside the chat: nothing is added to the history and the chat status
     * is left alone. Long recordings arrive as overlapping segments, joined with the overlap removed.
     */
    suspend fun transcribeNativeAudio(
        inputs: List<NativeAudioInput>,
        prompt: String,
        instruction: String,
        clean: (String) -> String
    ): String = withContext(Dispatchers.IO) {
        check(generationJob == null && initializationJob == null) { "The model is busy. Try again in a moment." }
        require(inputs.isNotEmpty()) { "There is no audio to transcribe." }
        require(backend.supportsNativeAudioInput) { "Native audio is unavailable on this device." }
        var transcript = ""
        for (input in inputs) {
            ensureActive()
            val response = streamReplyWithinBudget(
                InferenceRequest(
                    history = listOf(ChatTurn(role = ChatRole.USER, text = prompt)),
                    thinkingEnabled = false,
                    modelInstruction = instruction,
                    nativeAudioInputs = listOf(input)
                ),
                onPartial = {}
            )
            val piece = clean(response.text)
            val newText = if (transcript.isEmpty()) piece else deduplicateSegmentOverlap(transcript, piece)
            transcript = listOf(transcript, newText).filter(String::isNotBlank).joinToString(" ")
        }
        transcript
    }

    suspend fun <T> withRuntimeLease(work: suspend () -> T): T {
        // A saved transcription job can reconnect while the model is still loading or replying.
        // Wait for that work instead of failing. Both jobs only change on the main thread, so
        // nothing new can start between the last check and the state update below.
        while (true) {
            val busy = listOfNotNull(initializationJob, generationJob).firstOrNull { it.isActive } ?: break
            busy.join()
        }
        publishState(
            statusMessage = "Releasing the chat model for attachment processing…",
            isLoading = true,
            isReady = false
        )
        withContext(Dispatchers.IO) { backend.close() }
        var workFailure: Throwable? = null
        try {
            return work()
        } catch (error: Throwable) {
            workFailure = error
            throw error
        } finally {
            try {
                withContext(Dispatchers.IO) {
                    initializeBackendTracked()
                    backend.resetConversation(
                        modelHistory(),
                        thinkingEnabled,
                        modelInstruction()
                    )
                }
                publishState(
                    statusMessage = MODEL_READY_STATUS_MESSAGE,
                    isLoading = false,
                    isReady = true
                )
            } catch (restoreError: Throwable) {
                if (workFailure != null) workFailure.addSuppressed(restoreError) else throw restoreError
                publishState(
                    statusMessage = "Error: the chat model could not be restored after attachment processing.",
                    isLoading = false,
                    isReady = false
                )
            }
        }
    }

    fun beginPromptPreparation(
        displayText: String,
        statusText: String,
        leadingTurns: List<ChatTurn> = emptyList()
    ): Boolean {
        val displayPrompt = PromptPreprocessor.normalize(displayText)
        if (
            (displayPrompt.isEmpty() && leadingTurns.isEmpty()) ||
            generationJob != null ||
            preparedPromptUserTurnId != null ||
            !_state.value.isReady
        ) {
            return false
        }

        ensureActiveSession()
        committedTurns += leadingTurns
        val userTurn = ChatTurn(
            role = ChatRole.USER,
            text = displayPrompt,
            displayText = displayPrompt
        )
        committedTurns += userTurn
        preparedPromptUserTurnId = userTurn.id
        preparedPromptTurnIds = (leadingTurns.map { it.id } + userTurn.id).toSet()
        streamingAssistantTurn = ChatTurn(
            role = ChatRole.ASSISTANT,
            text = "",
            preResponseStatusText = statusText,
            isStreaming = true
        )
        publishState(statusMessage = "")
        return true
    }

    fun cancelPromptPreparation() {
        if (preparedPromptTurnIds.isEmpty()) {
            return
        }
        committedTurns.removeAll { it.id in preparedPromptTurnIds }
        preparedPromptUserTurnId = null
        preparedPromptTurnIds = emptySet()
        streamingAssistantTurn = null
        publishState()
    }

    fun sendPreparedPrompt(
        text: String,
        displayText: String = text,
        imageFilePaths: List<String> = emptyList(),
        nativeAudioInputs: List<NativeAudioInput> = emptyList(),
        attachmentContext: AttachmentContext? = null,
        leadingTurns: List<ChatTurn> = emptyList()
    ): Boolean {
        val preparedUserTurnId = preparedPromptUserTurnId
            ?: return sendPrompt(
                text,
                displayText,
                imageFilePaths,
                nativeAudioInputs,
                attachmentContext,
                leadingTurns
            )
        val prompt = text.trim()
        if (prompt.isEmpty() || generationJob != null || !_state.value.isReady) {
            return false
        }

        val preparedUserTurnIndex = committedTurns.indexOfFirst { it.id == preparedUserTurnId }
        if (preparedUserTurnIndex == -1) {
            committedTurns.removeAll { it.id in preparedPromptTurnIds }
            preparedPromptUserTurnId = null
            preparedPromptTurnIds = emptySet()
            streamingAssistantTurn = null
            return sendPrompt(
                text,
                displayText,
                imageFilePaths,
                nativeAudioInputs,
                attachmentContext,
                leadingTurns
            )
        }

        val displayPrompt = normalizeDisplayPrompt(displayText, prompt)
        committedTurns[preparedUserTurnIndex] = committedTurns[preparedUserTurnIndex].copy(
            text = prompt,
            displayText = displayPrompt
        )
        preparedPromptUserTurnId = null
        preparedPromptTurnIds = emptySet()
        persistCurrentSession()

        return startGeneration(imageFilePaths, nativeAudioInputs, attachmentContext)
    }

    fun sendPrompt(
        text: String,
        displayText: String = text,
        imageFilePaths: List<String> = emptyList(),
        nativeAudioInputs: List<NativeAudioInput> = emptyList(),
        attachmentContext: AttachmentContext? = null,
        leadingTurns: List<ChatTurn> = emptyList()
    ): Boolean {
        val prompt = text.trim()
        if (prompt.isEmpty() || generationJob != null || !_state.value.isReady) {
            return false
        }

        ensureActiveSession()
        committedTurns += leadingTurns
        val displayPrompt = normalizeDisplayPrompt(displayText, prompt)
        committedTurns += ChatTurn(
            role = ChatRole.USER,
            text = prompt,
            displayText = displayPrompt
        )
        preparedPromptUserTurnId = null
        preparedPromptTurnIds = emptySet()
        persistCurrentSession()

        return startGeneration(imageFilePaths, nativeAudioInputs, attachmentContext)
    }

    /** Asks again for the message that got no reply, without adding it to the chat a second time. */
    fun retryUnanswered(): Boolean {
        if (generationJob != null || !_state.value.isReady) return false
        val failed = committedTurns.lastOrNull()?.takeIf { it.notice?.noReply == true } ?: return false
        if (committedTurns.getOrNull(committedTurns.lastIndex - 1)?.isUser != true) return false
        // Pictures and files sit just before the user turn; the flag alone is lost when the chat is reopened.
        val sentWithFiles = committedTurns.getOrNull(committedTurns.lastIndex - 2)
            ?.let { it.isUser && (it.isImage || it.isAttachment) } == true
        if (lastReplyUsedFiles || sentWithFiles) {
            // The files of that send are deleted once it ends.
            postNotice("Send the attachment again to retry.")
            return false
        }
        committedTurns.remove(failed)
        persistCurrentSession()
        return startGeneration()
    }

    suspend fun sendPromptAndAwait(text: String): BackendResponse {
        val generation = withContext(Dispatchers.Main.immediate) {
            if (!sendPrompt(text)) {
                throw IllegalStateException("The model is busy or not ready.")
            }
            latestGenerationResult
                ?: error("The generation request was not created.")
        }
        return generation.await()
    }

    suspend fun sendExternalChatAndAwait(
        history: List<ChatTurn>,
        systemInstruction: String? = null,
        outputTokenReserve: Int? = null,
        tools: List<ExternalToolDefinition> = emptyList(),
        toolChoice: ExternalToolChoice = ExternalToolChoice(),
        parallelToolCalls: Boolean = true,
        imageFilePaths: List<String> = emptyList(),
        /** False leaves out the user's own model instruction, for tasks with a fixed, tested prompt. */
        includeModelInstruction: Boolean = true,
        templateKwargs: Map<String, String> = emptyMap(),
        onPartial: (BackendResponse) -> Unit = {}
    ): BackendResponse {
        val generation = withContext(Dispatchers.Main.immediate) {
            val modelHistory = history.asModelMemoryTurns()
            if (
                modelHistory.isEmpty() ||
                (modelHistory.last().role != ChatRole.USER && !modelHistory.last().isToolResult)
            ) {
                throw IllegalArgumentException("External chat requests must end with a user or tool message.")
            }
            val modelInstruction = listOfNotNull(
                currentModelInstruction().takeIf { includeModelInstruction && it.isNotBlank() },
                systemInstruction?.trim()?.takeIf(String::isNotBlank)
            ).joinToString("\n\n")
            if (!startGeneration(
                    historyOverride = modelHistory,
                    modelInstructionOverride = modelInstruction,
                    outputTokenReserveOverride = outputTokenReserve,
                    toolsOverride = tools,
                    toolChoiceOverride = toolChoice,
                    parallelToolCallsOverride = parallelToolCalls,
                    imageFilePaths = imageFilePaths,
                    persistResult = false,
                    templateKwargs = templateKwargs,
                    onExternalPartial = onPartial
                )
            ) {
                throw IllegalStateException("The model is busy or not ready.")
            }
            latestGenerationResult
                ?: error("The external generation request was not created.")
        }
        return generation.await()
    }

    private fun startGeneration(
        imageFilePaths: List<String> = emptyList(),
        nativeAudioInputs: List<NativeAudioInput> = emptyList(),
        attachmentContext: AttachmentContext? = null,
        historyOverride: List<ChatTurn>? = null,
        modelInstructionOverride: String? = null,
        outputTokenReserveOverride: Int? = null,
        toolsOverride: List<ExternalToolDefinition> = emptyList(),
        toolChoiceOverride: ExternalToolChoice = ExternalToolChoice(),
        parallelToolCallsOverride: Boolean = true,
        persistResult: Boolean = true,
        templateKwargs: Map<String, String> = emptyMap(),
        onExternalPartial: (BackendResponse) -> Unit = {}
    ): Boolean {
        if (generationJob != null || !_state.value.isReady) {
            return false
        }

        val generationId = currentGenerationId + 1L
        currentGenerationId = generationId
        startGenerationTimer()
        resetLiveMarkdownState()
        streamingAssistantTurn = ChatTurn(role = ChatRole.ASSISTANT, text = "", isStreaming = true)
        publishState(statusMessage = "", isGenerating = true)
        currentGenerationImageFilePaths = imageFilePaths
        currentNativeAudioInputs = nativeAudioInputs
        currentAttachmentContext = attachmentContext
        if (persistResult) {
            lastReplyUsedFiles = imageFilePaths.isNotEmpty() || nativeAudioInputs.isNotEmpty() ||
                attachmentContext != null
        }
        val generationResult = CompletableDeferred<BackendResponse>()
        latestGenerationResult = generationResult

        generationJob = scope.launch {
            // The caller is resumed only after this generation has given up its slot, so it can
            // send the next request right away without finding the model busy.
            var outcome: Result<BackendResponse>? = null
            try {
                if (historyOverride == null && persistResult && attachmentContext == null) {
                    compactHistoryIfNeeded()
                }
                val response = withContext(Dispatchers.IO) {
                    executeInferenceRequest(
                        request = InferenceRequest(
                            history = historyOverride
                                ?: if (currentAttachmentContext != null) attachmentRequestHistory() else modelHistory(),
                            thinkingEnabled = thinkingEnabled,
                            modelInstruction = modelInstructionOverride ?: modelInstruction(),
                            imageFilePaths = currentGenerationImageFilePaths,
                            nativeAudioInputs = currentNativeAudioInputs,
                            attachmentContext = currentAttachmentContext,
                            outputTokenReserve = if (currentAttachmentContext != null) {
                                attachmentOutputReserve()
                            } else {
                                outputTokenReserveOverride?.coerceAtLeast(0) ?: 0
                            },
                            tools = toolsOverride,
                            toolChoice = toolChoiceOverride,
                            parallelToolCalls = parallelToolCallsOverride,
                            allowWebTools = historyOverride == null && persistResult,
                            templateKwargs = templateKwargs,
                            // API clients have already received what streamed, so it cannot be cut back.
                            maxOutputChars = OutputGuard.REPLY_MAX_CHARS.takeIf { historyOverride == null },
                            chatSampling = historyOverride == null
                        ),
                        onPartial = partialCallback@{ partial ->
                            if (generationId != currentGenerationId) {
                                return@partialCallback
                            }

                            onExternalPartial(partial)
                            liveMarkdownEnabled = liveMarkdownEnabled || shouldEnableLiveMarkdown(partial)
                            if (!shouldPublishStreamingUpdate(partial)) {
                                return@partialCallback
                            }
                            scope.launch {
                                if (generationId != currentGenerationId) {
                                    return@launch
                                }

                                updateThinkingTimer(partial)
                                streamingAssistantTurn = (streamingAssistantTurn
                                    ?: ChatTurn(role = ChatRole.ASSISTANT, text = "", isStreaming = true)).copy(
                                    text = partial.text,
                                    thinkingText = partial.thinkingText,
                                    thinkingDurationMillis = thinkingDurationMillis(partial.thinkingText)
                                        .takeIf { partial.text.isNotBlank() },
                                    renderAsMarkdown = liveMarkdownEnabled,
                                    isStreaming = true
                                )
                                publishState(isGenerating = true)
                            }
                        }
                    )
                }

                if (generationId != currentGenerationId) {
                    generationResult.cancel()
                    return@launch
                }

                updateThinkingTimer(response)
                val finalThinkingText = response.thinkingText
                    ?: streamingAssistantTurn?.thinkingText
                val finalAssistantTurn = (streamingAssistantTurn
                    ?: ChatTurn(role = ChatRole.ASSISTANT, text = response.text)).copy(
                    text = response.text,
                    thinkingText = finalThinkingText,
                    thinkingDurationMillis = thinkingDurationMillis(finalThinkingText),
                    // A cut reply no longer holds everything that was generated, so it has no speed.
                    tokensPerSecond = tokensPerSecond(response.text, finalThinkingText)
                        .takeIf { response.stoppedBy == null },
                    stopped = false,
                    renderAsMarkdown = true,
                    isStreaming = false,
                    preResponseStatusText = null,
                    notice = when {
                        response.text.isBlank() -> when (response.stoppedBy) {
                            OutputStop.LOOP -> ReplyNotice.NO_REPLY_LOOP
                            OutputStop.LENGTH -> ReplyNotice.NO_REPLY_LENGTH
                            null -> ReplyNotice.NO_REPLY
                        }
                        response.stoppedBy == OutputStop.LOOP -> ReplyNotice.LOOP
                        response.stoppedBy == OutputStop.LENGTH -> ReplyNotice.LENGTH
                        else -> null
                    }
                )

                if (persistResult) {
                    if (finalAssistantTurn.notice != null) {
                        Log.w(
                            TAG,
                            "Reply of ${modelDescriptor.id}: ${finalAssistantTurn.notice} " +
                                "(stopped by ${response.stoppedBy}, ${response.text.length} text and " +
                                "${finalThinkingText?.length ?: 0} thinking characters)."
                        )
                    }
                    committedTurns += finalAssistantTurn
                    persistCurrentSession()
                }

                currentGenerationId = 0L
                streamingAssistantTurn = null
                resetLiveMarkdownState()
                resetGenerationTimer()
                if (response.text.isNotBlank() && response.stoppedBy == null) finishedAnswers++
                publishState(isGenerating = false)
                outcome = Result.success(response)
            } catch (_: CancellationException) {
                if (generationId == currentGenerationId) {
                    currentGenerationId = 0L
                }
                if (persistResult) {
                    commitStoppedAssistantTurn()
                } else {
                    streamingAssistantTurn = null
                }
                resetLiveMarkdownState()
                resetGenerationTimer()
                publishState(statusMessage = "Generation stopped.", isGenerating = false)
                generationResult.cancel()
            } catch (e: Exception) {
                if (generationId == currentGenerationId) {
                    currentGenerationId = 0L
                }
                streamingAssistantTurn = null
                resetLiveMarkdownState()
                resetGenerationTimer()
                if (persistResult && e is PromptBudgetExceededException) {
                    // Keep the failed request in saved history, but never retry it automatically.
                    persistCurrentSession()
                    clearActiveChatState()
                    publishState(isReady = false, isLoading = true, isGenerating = false)
                    try {
                        withContext(Dispatchers.IO) {
                            backend.resetConversation(emptyList(), thinkingEnabled, currentModelInstruction())
                        }
                        publishState(
                            statusMessage = "Started a new chat because the prompt was too large. " +
                                "Shorten the message, attachment, or system instruction before sending again.",
                            isReady = true,
                            isLoading = false
                        )
                    } catch (cancelled: CancellationException) {
                        throw cancelled
                    } catch (resetError: Exception) {
                        publishState(
                            statusMessage = "Error: could not start a new chat. ${resetError.message.orEmpty()}",
                            isReady = false,
                            isLoading = false
                        )
                    }
                } else {
                    publishState(
                        statusMessage = "Error: ${e.message ?: "Unknown error."}",
                        isGenerating = false
                    )
                }
                outcome = Result.failure(e)
            } finally {
                deleteTransientImageFiles(currentGenerationImageFilePaths)
                currentAttachmentContext?.temporaryFiles?.forEach { path -> runCatching { File(path).delete() } }
                currentGenerationImageFilePaths = emptyList()
                currentNativeAudioInputs = emptyList()
                currentAttachmentContext = null
                generationJob = null
            }
            outcome?.fold(generationResult::complete, generationResult::completeExceptionally)
        }
        return true
    }

    private suspend fun executeInferenceRequest(
        request: InferenceRequest,
        onPartial: (BackendResponse) -> Unit
    ): BackendResponse {
        val context = request.attachmentContext
        if (shouldUseWebTools(request)) {
            return executeWithWebTools(request, onPartial)
        }
        if (request.nativeAudioInputs.isNotEmpty()) {
            return executeNativeAudioRequest(request, context, onPartial)
        }
        val batches = context?.promptBatches.orEmpty()
        if (batches.size <= 1) {
            val prompt = batches.firstOrNull() ?: context?.contextText
            return streamReplyWithinBudget(request.withUserPrompt(prompt), onPartial)
        }

        val results = batches.map { batch ->
            streamReplyWithinBudget(
                request.copy(
                    history = request.history.replaceLastUserText(batch),
                    attachmentContext = null
                ),
                onPartial = {}
            ).text
        }
        if (context?.task == AttachmentTask.TRANSFORMATION) {
            val merged = BackendResponse(text = results.joinToString("\n\n"))
            onPartial(merged)
            return merged
        }
        return synthesizeAttachmentResults(request, results, context, onPartial)
    }

    private fun shouldUseWebTools(request: InferenceRequest): Boolean {
        return request.allowWebTools &&
            request.tools.isEmpty() &&
            request.attachmentContext == null &&
            request.nativeAudioInputs.isEmpty() &&
            backend.capabilities.supportsNativeToolCalling &&
            WebSearchFeature.instance?.isUsable(appContext) == true
    }

    /**
     * Lets the model call web_search / fetch_url. The app runs each tool, feeds the result back as a
     * tool turn, and generates again, for at most [WebSearchFeature.maxRounds] rounds. Only the final answer
     * is saved to the chat; the intermediate tool turns live in this request only.
     */
    private suspend fun executeWithWebTools(
        request: InferenceRequest,
        onPartial: (BackendResponse) -> Unit
    ): BackendResponse {
        val feature = WebSearchFeature.instance ?: throw IllegalStateException("Web search is not available.")
        var history = request.history
        val sources = feature.createSourcesState()
        for (round in 0..feature.maxRounds) {
            val offerTools = round < feature.maxRounds
            val response = streamReplyWithinBudget(
                request.copy(
                    history = history,
                    modelInstruction = listOf(request.modelInstruction, feature.systemInstruction)
                        .filter(String::isNotBlank).joinToString("\n\n"),
                    tools = if (offerTools) feature.toolDefinitions else emptyList()
                ),
                onPartial
            )
            if (response.toolCalls.isEmpty() || !offerTools) {
                val answer = response.text.ifBlank {
                    if (response.toolCalls.isEmpty()) response.text else feature.incompleteText
                }
                return response.copy(text = answer + sources.markdown(answer))
            }

            history = history + ChatTurn(
                role = ChatRole.ASSISTANT,
                text = response.text,
                toolCalls = response.toolCalls
            )
            response.toolCalls.forEach { call ->
                setToolStatus(feature.statusForTool(call))
                val result = withContext(Dispatchers.IO) { feature.executeTool(appContext, call) }
                sources.collect(call, result)
                history = history + ChatTurn(
                    role = ChatRole.ASSISTANT,
                    text = result,
                    toolCallId = call.id,
                    toolName = call.name,
                    isToolResult = true
                )
            }
            setToolStatus(null)
        }
        throw IllegalStateException("The web lookup did not finish.")
    }

    private suspend fun setToolStatus(status: String?) {
        withContext(Dispatchers.Main.immediate) {
            streamingAssistantTurn = streamingAssistantTurn?.copy(preResponseStatusText = status)
            publishState(isGenerating = true)
        }
    }

    private suspend fun executeNativeAudioRequest(
        request: InferenceRequest,
        context: AttachmentContext?,
        onPartial: (BackendResponse) -> Unit
    ): BackendResponse {
        require(backend.supportsNativeAudioInput) {
            "Native audio is unavailable on this device."
        }
        val originalPrompt = request.history.lastOrNull { it.role == ChatRole.USER }?.text.orEmpty()
        if (request.nativeAudioInputs.size == 1) {
            val input = request.nativeAudioInputs.single()
            require((input.endMillis ?: 0L) - input.startMillis <= modelDescriptor.nativeAudioSegmentMillis) {
                "A native-audio segment may not exceed ${modelDescriptor.nativeAudioSegmentMillis / 1000} seconds."
            }
            return streamReplyWithinBudget(request, onPartial)
        }

        val notes = request.nativeAudioInputs.mapIndexed { index, input ->
            val segmentPrompt = buildString {
                append("Analyze audio segment ${input.startMillis}-${input.endMillis ?: input.startMillis} ms. ")
                append("Produce a timestamped transcript plus audible-event notes. Preserve the spoken language. ")
                append("This is segment ${index + 1} of ${request.nativeAudioInputs.size}. User request: ")
                append(originalPrompt)
            }
            streamReplyWithinBudget(
                request.copy(
                    history = request.history.replaceLastUserText(segmentPrompt),
                    nativeAudioInputs = listOf(input),
                    attachmentContext = null
                ),
                onPartial = {}
            ).text
        }.fold(mutableListOf<String>()) { merged, next ->
            val deduplicated = merged.lastOrNull()?.let { deduplicateSegmentOverlap(it, next) } ?: next
            merged += deduplicated
            merged
        }

        if (context?.task == AttachmentTask.TRANSFORMATION) {
            val merged = BackendResponse(text = notes.joinToString("\n\n"))
            onPartial(merged)
            return merged
        }

        val synthesisInputs = if (context?.task == AttachmentTask.QUESTION) {
            val noteChunks = notes.mapIndexed { index, note ->
                AttachmentChunk(
                    ordinal = index,
                    text = note,
                    source = AttachmentSourceRef(
                        startMillis = request.nativeAudioInputs[index].startMillis,
                        endMillis = request.nativeAudioInputs[index].endMillis
                    ),
                    estimatedTokens = backend.estimateTokens(note)
                )
            }
            val budget = (backend.capabilities.contextWindowTokens / 2).coerceAtLeast(128)
            val relevant = Bm25AttachmentRetriever(noteChunks).retrieve(originalPrompt, budget)
            relevant.map { chunk ->
                val input = request.nativeAudioInputs[chunk.ordinal]
                streamReplyWithinBudget(
                    request.copy(
                        history = request.history.replaceLastUserText(
                            "Answer this request from the attached source audio segment ${chunk.source.label()}: $originalPrompt"
                        ),
                        nativeAudioInputs = listOf(input),
                        attachmentContext = null
                    ),
                    onPartial = {}
                ).text
            }
        } else {
            notes
        }
        return synthesizeAttachmentResults(request, synthesisInputs, context, onPartial)
    }

    private suspend fun synthesizeAttachmentResults(
        request: InferenceRequest,
        results: List<String>,
        context: AttachmentContext?,
        onPartial: (BackendResponse) -> Unit
    ): BackendResponse {
        val originalPrompt = request.history.lastOrNull { it.role == ChatRole.USER }?.text.orEmpty()
        var level = results.filter(String::isNotBlank)
        var round = 0
        while (level.size > 1) {
            require(round++ < MAX_SYNTHESIS_ROUNDS) {
                "Attachment synthesis did not converge within $MAX_SYNTHESIS_ROUNDS budgeted rounds."
            }
            val fits: (String) -> Boolean = { prompt ->
                runCatching {
                    backend.requirePromptFits(
                        request.copy(
                            history = request.history.replaceLastUserText(prompt),
                            nativeAudioInputs = emptyList(),
                            attachmentContext = null
                        )
                    )
                }.isSuccess
            }
            val groups = planAttachmentSynthesisBatches(level, originalPrompt, fits)
            level = groups.map { group ->
                streamReplyWithinBudget(
                    request.copy(
                        history = request.history.replaceLastUserText(group.prompt),
                        nativeAudioInputs = emptyList(),
                        attachmentContext = null
                    ),
                    onPartial = if (groups.size == 1) onPartial else { _: BackendResponse -> }
                ).text
            }
        }
        if (level.isEmpty()) throw IllegalStateException("Attachment processing produced no result.")
        val response = BackendResponse(text = level.single())
        onPartial(response)
        return response
    }

    private suspend fun streamReplyWithinBudget(
        request: InferenceRequest,
        onPartial: (BackendResponse) -> Unit
    ): BackendResponse {
        if (request.outputTokenReserve > 0) backend.requirePromptFits(request)
        val contextTokens = modelRuntimeSettings.contextLengthTokens
        val promptTokens = backend.estimateSerializedPromptTokens(request)
        if (modelDescriptor is OnnxQwenSpec || !ContextMemoryBudget.isHighContextRun(contextTokens, promptTokens)) {
            return streamWatched(request, onPartial)
        }
        return contextGuard.tracked(modelDescriptor.id, contextTokens) {
            streamWatched(request, onPartial)
        }
    }

    private suspend fun streamWatched(
        request: InferenceRequest,
        onPartial: (BackendResponse) -> Unit
    ): BackendResponse {
        val maxChars = request.maxOutputChars ?: return backend.streamReply(request, onPartial)
        return streamGuarded(maxChars, backend::cancelGeneration, onPartial) { watched ->
            backend.streamReply(request, watched)
        }
    }

    private suspend fun initializeBackendTracked() {
        if (modelDescriptor is OnnxQwenSpec) {
            backend.initialize()
            return
        }
        contextGuard.tracked(modelDescriptor.id, modelRuntimeSettings.contextLengthTokens) {
            backend.initialize()
        }
    }

    private fun InferenceRequest.withUserPrompt(prompt: String?): InferenceRequest {
        if (prompt.isNullOrBlank()) return this
        return copy(history = history.replaceLastUserText(prompt), attachmentContext = null)
    }

    private fun attachmentOutputReserve(): Int {
        return (backend.capabilities.contextWindowTokens / 4).coerceIn(128, 512)
    }

    private fun List<ChatTurn>.replaceLastUserText(text: String): List<ChatTurn> {
        val index = indexOfLast { it.role == ChatRole.USER }
        require(index >= 0) { "Inference history must contain a user turn." }
        return mapIndexed { turnIndex, turn -> if (turnIndex == index) turn.copy(text = text) else turn }
    }

    /**
     * Adds a generated image to the chat: the prompt on the user side and the picture as the reply.
     * Neither turn is sent to the chat model.
     */
    fun appendGeneratedImage(prompt: String, imagePath: String) {
        ensureActiveSession()
        committedTurns += ChatTurn(
            role = ChatRole.USER,
            text = prompt.trim(),
            contentType = ChatTurnContentType.IMAGE_PROMPT
        )
        committedTurns += ChatTurn(
            role = ChatRole.ASSISTANT,
            text = "",
            contentType = ChatTurnContentType.IMAGE,
            imagePath = imagePath
        )
        persistCurrentSession()
        publishState()
    }

    fun cancelGeneration() {
        val job = generationJob ?: return
        backend.cancelGeneration()
        job.cancel(CancellationException("Generation stopped by user."))
    }

    fun supportsNativeToolCalling(): Boolean = backend.capabilities.supportsNativeToolCalling

    fun startNewChat() {
        if (generationJob != null || !_state.value.isReady) {
            return
        }

        clearActiveChatState()
        publishState(isLoading = true, isReady = false)

        scope.launch {
            try {
                withContext(Dispatchers.IO) {
                    backend.resetConversation(emptyList(), thinkingEnabled, currentModelInstruction())
                }
                publishState(statusMessage = "Started a new chat.", isLoading = false, isReady = true)
            } catch (e: Exception) {
                publishState(
                    statusMessage = "Error: ${e.message ?: "Unknown error."}",
                    isLoading = false,
                    isReady = false
                )
            }
        }
    }

    fun listSavedSessions(): List<ChatSessionSummary> {
        return sessionStore.list()
    }

    fun deleteSession(sessionId: String): Boolean {
        val deleted = sessionStore.delete(sessionId)
        if (deleted && currentSessionId == sessionId) {
            currentSessionId = null
            currentSessionCreatedAtMillis = 0L
        }
        return deleted
    }

    fun loadSession(sessionId: String) {
        if (generationJob != null) {
            return
        }

        scope.launch {
            val session = withContext(Dispatchers.IO) {
                sessionStore.load(sessionId)
            }

            if (session == null) {
                publishState(statusMessage = "Could not load that chat.")
                return@launch
            }

            currentSessionId = session.sessionId
            currentSessionCreatedAtMillis = session.createdAtMillis
            activeAttachmentId = session.activeAttachmentId
            committedTurns.clear()
            committedTurns += session.turns
            compaction = session.compaction
            chatLoadId++
            lastReplyUsedFiles = false
            streamingAssistantTurn = null
            currentGenerationId = 0L
            preparedPromptUserTurnId = null
            preparedPromptTurnIds = emptySet()
            resetGenerationTimer()
            resetLiveMarkdownState()

            try {
                withContext(Dispatchers.IO) {
                    backend.resetConversation(
                        modelHistory(),
                        thinkingEnabled,
                        modelInstruction()
                    )
                }
                publishState(statusMessage = "Loaded ${session.title}.")
            } catch (e: Exception) {
                publishState(statusMessage = "Error: ${e.message ?: "Unknown error."}")
            }
        }
    }

    fun close() {
        val scopeJob = scope.coroutineContext[Job]
        cancelInitialization()
        generationJob?.cancel()
        runCatching { backend.cancelGeneration() }
        scope.cancel()
        // Cancelled jobs stay incomplete until their blocking IO section returns.
        val hasPendingWork = scopeJob?.children?.any { !it.isCompleted } == true
        if (scopeJob == null || !hasPendingWork) {
            runCatching { backend.close() }
            return
        }
        // Native load/inference calls cannot be interrupted by coroutine cancellation. Freeing
        // the runtime while they still run is a use-after-free, which hardened allocators
        // (GrapheneOS hardened_malloc, MTE) turn into a crash. Release once that work returns.
        backendReleaseScope.launch {
            scopeJob.join()
            runCatching { backend.close() }
        }
    }

    private suspend fun resetConversationForFreshSession() {
        clearActiveChatState()
        backend.resetConversation(emptyList(), thinkingEnabled, currentModelInstruction())
    }

    private fun restoreActiveChat(snapshot: ActiveChatSnapshot) {
        currentSessionId = snapshot.sessionId
        currentSessionCreatedAtMillis = snapshot.createdAtMillis
        activeAttachmentId = snapshot.activeAttachmentId
        committedTurns.clear()
        committedTurns += snapshot.turns
        compaction = snapshot.compaction
        chatLoadId++
        streamingAssistantTurn = null
        currentGenerationId = 0L
        preparedPromptUserTurnId = null
        preparedPromptTurnIds = emptySet()
        deleteTransientImageFiles(currentGenerationImageFilePaths)
        currentGenerationImageFilePaths = emptyList()
        currentNativeAudioInputs = emptyList()
        currentAttachmentContext = null
        resetGenerationTimer()
        resetLiveMarkdownState()
    }

    private fun clearActiveChatState() {
        committedTurns.clear()
        compaction = null
        streamingAssistantTurn = null
        currentGenerationId = 0L
        preparedPromptUserTurnId = null
        preparedPromptTurnIds = emptySet()
        currentSessionId = null
        currentSessionCreatedAtMillis = 0L
        activeAttachmentId = null
        resetGenerationTimer()
        resetLiveMarkdownState()
    }

    private fun ensureActiveSession() {
        if (currentSessionId != null) {
            return
        }

        currentSessionId = UUID.randomUUID().toString()
        currentSessionCreatedAtMillis = System.currentTimeMillis()
    }

    private fun persistCurrentSession() {
        val sessionId = currentSessionId ?: return
        if (committedTurns.isEmpty()) {
            return
        }

        val session = PersistedChatSession(
            sessionId = sessionId,
            title = buildChatSessionTitle(committedTurns),
            modelId = modelDescriptor.id,
            modelDisplayName = modelDescriptor.displayName,
            createdAtMillis = currentSessionCreatedAtMillis.takeIf { it > 0 } ?: System.currentTimeMillis(),
            updatedAtMillis = System.currentTimeMillis(),
            turns = committedTurns.toList(),
            activeAttachmentId = activeAttachmentId,
            compaction = compaction
        )
        sessionStore.save(session)
    }

    private fun commitStoppedAssistantTurn() {
        val partialTurn = streamingAssistantTurn
        if (partialTurn != null && (partialTurn.text.isNotBlank() || !partialTurn.thinkingText.isNullOrBlank())) {
            committedTurns += partialTurn.copy(
                text = RepetitionGuard.withoutLoop(partialTurn.text),
                thinkingText = partialTurn.thinkingText?.let(RepetitionGuard::withoutLoop),
                preResponseStatusText = null,
                thinkingDurationMillis = thinkingDurationMillis(partialTurn.thinkingText),
                tokensPerSecond = tokensPerSecond(partialTurn.text, partialTurn.thinkingText),
                stopped = true,
                renderAsMarkdown = true,
                isStreaming = false
            )
            persistCurrentSession()
        }
        streamingAssistantTurn = null
        currentGenerationId = 0L
        preparedPromptUserTurnId = null
        preparedPromptTurnIds = emptySet()
        resetGenerationTimer()
        resetLiveMarkdownState()
    }

    private fun startGenerationTimer() {
        val now = SystemClock.elapsedRealtime()
        currentGenerationStartedAtMillis = now
        firstOutputAtMillis = null
        currentThinkingStartedAtMillis = null
        currentThinkingFinishedAtMillis = null
    }

    private fun updateThinkingTimer(response: BackendResponse) {
        val now = SystemClock.elapsedRealtime()
        if (firstOutputAtMillis == null && (response.text.isNotBlank() || !response.thinkingText.isNullOrBlank())) {
            firstOutputAtMillis = now
        }
        if (!response.thinkingText.isNullOrBlank() && currentThinkingStartedAtMillis == null) {
            currentThinkingStartedAtMillis = currentGenerationStartedAtMillis ?: now
        }
        if (response.text.isNotBlank() && currentThinkingStartedAtMillis != null && currentThinkingFinishedAtMillis == null) {
            currentThinkingFinishedAtMillis = now
        }
    }

    private fun thinkingDurationMillis(thinkingText: String?): Long? {
        if (thinkingText.isNullOrBlank()) {
            return null
        }

        val start = currentThinkingStartedAtMillis ?: currentGenerationStartedAtMillis ?: return null
        val end = currentThinkingFinishedAtMillis ?: SystemClock.elapsedRealtime()
        return (end - start).coerceAtLeast(0L)
    }

    /** Decode speed from the first streamed output, using the same estimate as prompt sizing. */
    private fun tokensPerSecond(text: String, thinkingText: String?): Float? {
        val start = firstOutputAtMillis ?: return null
        val elapsedMillis = SystemClock.elapsedRealtime() - start
        if (elapsedMillis < MIN_SPEED_SAMPLE_MILLIS) return null
        val tokens = PromptTokenEstimator.estimate(text) +
            (thinkingText?.let(PromptTokenEstimator::estimate) ?: 0)
        if (tokens <= 0) return null
        return tokens * 1000f / elapsedMillis
    }

    private fun resetGenerationTimer() {
        firstOutputAtMillis = null
        currentGenerationStartedAtMillis = null
        currentThinkingStartedAtMillis = null
        currentThinkingFinishedAtMillis = null
    }

    private fun currentModelInstruction(): String {
        return modelInstructionStore.loadInstruction(modelDescriptor)
    }

    /** Chat turns sent verbatim; turns already folded into the summary are left out. */
    private fun modelHistory(): List<ChatTurn> =
        ChatCompactionPlanner.visibleTurns(committedTurns.asModelMemoryTurns(), compaction)
            // Chats saved before replies were watched can still hold a looped one.
            .map { if (it.role == ChatRole.ASSISTANT) it.copy(text = RepetitionGuard.withoutLoop(it.text)) else it }

    /** Earlier chat kept with an attachment; the attachment gets the rest of the context. */
    private fun attachmentPriorHistory(turns: List<ChatTurn>): List<ChatTurn> {
        val budget = backend.capabilities.contextWindowTokens * ChatCompactionPlanner.ATTACHMENT_HISTORY_PERCENT / 100
        return ChatCompactionPlanner.recentTurns(turns, budget, ::estimateTurnTokens)
    }

    /** Same history the attachment was planned with, plus the turn that carries it. */
    private fun attachmentRequestHistory(): List<ChatTurn> {
        val turns = modelHistory()
        val lastUser = turns.indexOfLast { it.role == ChatRole.USER }
        if (lastUser < 0) return turns
        return attachmentPriorHistory(turns.subList(0, lastUser)) + turns.subList(lastUser, turns.size)
    }

    /** Estimated tokens the next prompt starts with; cached because state is published per streamed token. */
    private fun contextUsage(): Int {
        val instruction = modelInstruction()
        val key = listOf(committedTurns.size, committedTurns.lastOrNull()?.id, compaction, instruction, thinkingEnabled)
        if (key != contextUsageKey) {
            contextUsageTokens = runCatching {
                backend.estimateSerializedPromptTokens(
                    InferenceRequest(history = modelHistory(), thinkingEnabled = thinkingEnabled, modelInstruction = instruction)
                )
            }.getOrDefault(0)
            contextBreakdown = runCatching { contextBreakdown(instruction, contextUsageTokens) }
                .getOrDefault(ContextBreakdown(conversationTokens = contextUsageTokens))
            contextUsageKey = key
        }
        return contextUsageTokens
    }

    /**
     * Splits the prompt estimate into the instruction, the summary of earlier messages, document
     * passages added to user messages, and the conversation itself. The conversation takes the
     * remainder so the parts always add up to [total].
     */
    private fun contextBreakdown(instruction: String, total: Int): ContextBreakdown {
        if (total <= 0) return ContextBreakdown()
        val baseInstruction = currentModelInstruction()
        val instructionTokens = if (baseInstruction.isBlank()) 0 else estimateInstructionTokens(baseInstruction)
        val withSummaryTokens = if (instruction == baseInstruction) {
            instructionTokens
        } else {
            estimateInstructionTokens(instruction)
        }
        val fixedTokens = withSummaryTokens.coerceAtMost(total)
        val originals = committedTurns.associateBy { it.id }
        var documentTokens = 0
        modelHistory().forEach { turn ->
            val typed = originals[turn.id]?.displayText ?: return@forEach
            if (turn.role == ChatRole.USER && typed.length < turn.text.length) {
                documentTokens += (estimateTurnTokens(turn) - estimateTurnTokens(turn.copy(text = typed)))
                    .coerceAtLeast(0)
            }
        }
        documentTokens = documentTokens.coerceAtMost(total - fixedTokens)
        return ContextBreakdown(
            instructionTokens = instructionTokens.coerceAtMost(fixedTokens),
            summaryTokens = (fixedTokens - instructionTokens).coerceAtLeast(0),
            documentTokens = documentTokens,
            conversationTokens = total - fixedTokens - documentTokens
        )
    }

    private fun estimateInstructionTokens(instruction: String): Int =
        backend.estimateSerializedPromptTokens(
            InferenceRequest(history = emptyList(), thinkingEnabled = false, modelInstruction = instruction)
        )

    private fun activeSummary(): String? =
        compaction?.takeIf { ChatCompactionPlanner.isActive(committedTurns.asModelMemoryTurns(), it) }?.summary

    private fun modelInstruction(): String =
        ChatCompactionPlanner.instructionWithSummary(currentModelInstruction(), activeSummary())

    private fun estimateTurnTokens(turn: ChatTurn): Int {
        // Same estimator the backend uses for prompt budgeting, so compaction plans match trimming.
        return backend.estimateSerializedPromptTokens(
            InferenceRequest(history = listOf(turn), thinkingEnabled = false, modelInstruction = "")
        )
    }

    /**
     * Summarizes the oldest turns once the chat nears the context limit, so they are condensed
     * rather than silently dropped. Any failure leaves the chat as it was; the regular history
     * trimming still applies.
     */
    private suspend fun compactHistoryIfNeeded() {
        if (modelDescriptor is OnnxQwenSpec) return
        val contextTokens = backend.capabilities.contextWindowTokens
        val visible = modelHistory()
        val probe = InferenceRequest(
            history = visible,
            thinkingEnabled = thinkingEnabled,
            modelInstruction = modelInstruction()
        )
        if (!ChatCompactionPlanner.shouldCompact(backend.estimateSerializedPromptTokens(probe), contextTokens)) return
        val tailStart = ChatCompactionPlanner.tailStart(visible, contextTokens, ::estimateTurnTokens)
        if (tailStart <= 0) return
        val toSummarize = visible.subList(0, tailStart).toList()

        streamingAssistantTurn = streamingAssistantTurn?.copy(preResponseStatusText = COMPACTING_STATUS_TEXT)
        publishState(isGenerating = true)
        try {
            val batchBudget = ChatCompactionPlanner.batchBudget(contextTokens)
            val charLimit = ChatCompactionPlanner.summaryCharLimit(contextTokens)
            val maxWords = ChatCompactionPlanner.summaryWordTarget(contextTokens)
            var summary = activeSummary()
            for (batch in ChatCompactionPlanner.batches(toSummarize, batchBudget, ::estimateTurnTokens)) {
                val prompt = ChatCompactionPlanner.summaryPrompt(summary, batch, maxWords, batchBudget)
                val response = withContext(Dispatchers.IO) {
                    streamReplyWithinBudget(
                        InferenceRequest(
                            history = listOf(ChatTurn(role = ChatRole.USER, text = prompt)),
                            thinkingEnabled = false,
                            modelInstruction = ChatCompactionPlanner.SUMMARY_INSTRUCTION,
                            outputTokenReserve = contextTokens * ChatCompactionPlanner.SUMMARY_OUTPUT_RESERVE_PERCENT / 100,
                            maxOutputChars = ChatCompactionPlanner.summaryOutputCharLimit(contextTokens),
                            chatSampling = true
                        ),
                        onPartial = {}
                    )
                }
                summary = ChatCompactionPlanner.cleanSummary(response.text, charLimit)
                if (summary.isBlank()) {
                    Log.w(TAG, "Blank summary from ${modelDescriptor.id}; falling back to history trimming.")
                    postNotice(SUMMARY_FAILED_TEXT)
                    return
                }
            }
            compaction = ChatCompaction(requireNotNull(summary), toSummarize.last().id)
            persistCurrentSession()
        } catch (cancelled: CancellationException) {
            throw cancelled
        } catch (error: Exception) {
            Log.w(TAG, "Chat compaction failed; falling back to history trimming.", error)
            postNotice(SUMMARY_FAILED_TEXT)
        } finally {
            streamingAssistantTurn = streamingAssistantTurn?.copy(preResponseStatusText = null)
            publishState(isGenerating = true)
        }
    }

    private fun normalizeDisplayPrompt(
        displayText: String,
        prompt: String
    ): String? {
        val normalizedDisplay = PromptPreprocessor.normalize(displayText)
        return if (normalizedDisplay == prompt && normalizedDisplay.isNotBlank()) {
            null
        } else {
            normalizedDisplay
        }
    }

    private fun shouldEnableLiveMarkdown(partial: BackendResponse): Boolean {
        return partial.text.length >= MARKDOWN_STREAM_CHAR_THRESHOLD
    }

    private fun shouldPublishStreamingUpdate(partial: BackendResponse): Boolean {
        val hasTable = containsMarkdownTable(partial.text)
        val hasMath = containsLatexMath(partial.text)
        if (!liveMarkdownEnabled || (!hasTable && !hasMath)) {
            lastPublishedMarkdownWordCount = countWords(partial.text)
            lastPublishedMarkdownTextLength = partial.text.length
            lastPublishedMarkdownAtMillis = SystemClock.elapsedRealtime()
            return true
        }

        val now = SystemClock.elapsedRealtime()
        val wordCount = countWords(partial.text)
        val wordDelta = wordCount - lastPublishedMarkdownWordCount
        val charDelta = partial.text.length - lastPublishedMarkdownTextLength
        val elapsedMillis = now - lastPublishedMarkdownAtMillis
        val shouldPublish = if (hasMath) {
            lastPublishedMarkdownTextLength == 0 ||
                wordDelta >= MATH_MARKDOWN_UPDATE_WORD_STEP ||
                charDelta >= MATH_MARKDOWN_UPDATE_CHAR_STEP ||
                elapsedMillis >= MATH_MARKDOWN_UPDATE_MIN_INTERVAL_MS
        } else {
            lastPublishedMarkdownTextLength == 0 ||
                wordDelta >= TABLE_MARKDOWN_UPDATE_WORD_STEP ||
                charDelta >= TABLE_MARKDOWN_UPDATE_CHAR_STEP
        }

        if (shouldPublish) {
            lastPublishedMarkdownWordCount = wordCount
            lastPublishedMarkdownTextLength = partial.text.length
            lastPublishedMarkdownAtMillis = now
        }

        return shouldPublish
    }

    private fun containsMarkdownTable(text: String): Boolean {
        val lines = text
            .replace("\r\n", "\n")
            .lineSequence()
            .toList()

        return lines.zipWithNext().any { (current, next) ->
            current.contains('|') && TABLE_SEPARATOR_REGEX.matches(next.trim())
        }
    }

    private fun containsLatexMath(text: String): Boolean {
        return LATEX_DELIMITER_REGEX.containsMatchIn(text) ||
            LATEX_COMMAND_REGEX.containsMatchIn(text)
    }

    private fun countWords(text: String): Int {
        return Regex("\\S+").findAll(text).count()
    }

    private fun resetLiveMarkdownState() {
        liveMarkdownEnabled = false
        lastPublishedMarkdownWordCount = 0
        lastPublishedMarkdownTextLength = 0
        lastPublishedMarkdownAtMillis = 0L
    }

    private fun deleteTransientImageFiles(paths: List<String>) {
        paths.forEach { path ->
            runCatching { File(path).delete() }
        }
    }

    private var finishedAnswers = 0
    /** Counts chats put on screen from storage or another model, so the screen can jump to their end. */
    private var chatLoadId = 0
    private var notice: ChatNotice? = null
    private var lastReplyUsedFiles = false

    /** A short message about something that did not stop the chat. */
    private fun postNotice(message: String) {
        notice = ChatNotice((notice?.id ?: 0) + 1, message)
        publishState()
    }

    private fun publishState(
        statusMessage: String = _state.value.statusMessage,
        isLoading: Boolean = _state.value.isLoading,
        isReady: Boolean = _state.value.isReady,
        isGenerating: Boolean = _state.value.isGenerating
    ) {
        _state.value = ChatUiState(
            title = "Pocket LLM - ${modelDescriptor.displayName}",
            transcript = buildTranscript(),
            statusMessage = if (isReady && modelDescriptor is CustomLiteRtSpec && statusMessage == MODEL_READY_STATUS_MESSAGE)
                backend.capabilities.customReadyStatus() else statusMessage,
            isLoading = isLoading,
            isReady = isReady,
            isGenerating = isGenerating,
            supportsThinking = modelDescriptor.supportsThinking,
            supportsDirectImageInput = backend.supportsDirectImageInput,
            supportsNativeAudioInput = backend.supportsNativeAudioInput,
            activeAttachmentId = activeAttachmentId,
            contextUsedTokens = if (isReady) contextUsage() else 0,
            contextWindowTokens = if (isReady) backend.capabilities.contextWindowTokens else 0,
            contextBreakdown = if (isReady) contextBreakdown else ContextBreakdown(),
            finishedAnswers = finishedAnswers,
            chatLoadId = chatLoadId,
            notice = notice
        )
    }

    private fun buildTranscript(): List<ChatTurn> {
        return if (streamingAssistantTurn == null) {
            committedTurns.toList()
        } else {
            committedTurns + listOfNotNull(streamingAssistantTurn)
        }
    }
}
