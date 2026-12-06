package com.example.local_llm

const val MODEL_LOADING_STATUS_MESSAGE = "Please wait model is being loaded"
const val MODEL_READY_STATUS_MESSAGE = "Model is ready"

data class ChatUiState(
    val title: String,
    val transcript: List<ChatTurn> = emptyList(),
    val statusMessage: String = "",
    val isLoading: Boolean = false,
    val isReady: Boolean = false,
    val isGenerating: Boolean = false,
    val supportsThinking: Boolean = false,
    val supportsDirectImageInput: Boolean = false,
    val supportsNativeAudioInput: Boolean = false,
    val activeAttachmentId: String? = null,
    /** Estimated tokens the chat already takes in the context window; 0 when unknown. */
    val contextUsedTokens: Int = 0,
    val contextWindowTokens: Int = 0,
    /** How [contextUsedTokens] splits into its parts; parts add up to it. */
    val contextBreakdown: ContextBreakdown = ContextBreakdown(),
    /** Answers that finished normally (not stopped, not failed) since the model loaded. */
    val finishedAnswers: Int = 0,
    /** Changes when another saved or carried-over chat is put on screen. */
    val chatLoadId: Int = 0,
    /** Something to tell the user once; a new id means a new message. */
    val notice: ChatNotice? = null
)

data class ContextBreakdown(
    val instructionTokens: Int = 0,
    val summaryTokens: Int = 0,
    val documentTokens: Int = 0,
    val conversationTokens: Int = 0
)
