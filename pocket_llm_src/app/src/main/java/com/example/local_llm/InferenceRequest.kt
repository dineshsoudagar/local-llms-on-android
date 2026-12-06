package com.example.local_llm

data class BackendCapabilities(
    val supportsNativeImage: Boolean = false,
    val supportsNativeAudio: Boolean = false,
    val supportsNativeToolCalling: Boolean = false,
    val contextWindowTokens: Int = 512
)

data class InferenceRequest(
    val history: List<ChatTurn>,
    val thinkingEnabled: Boolean,
    val modelInstruction: String,
    val imageFilePaths: List<String> = emptyList(),
    val nativeAudioInputs: List<NativeAudioInput> = emptyList(),
    val attachmentContext: AttachmentContext? = null,
    val outputTokenReserve: Int = 0,
    val tools: List<ExternalToolDefinition> = emptyList(),
    val toolChoice: ExternalToolChoice = ExternalToolChoice(),
    val parallelToolCalls: Boolean = true,
    val allowWebTools: Boolean = false,
    /** Extra variables for the GGUF chat template (PLaMo Translate reads source_lang and target_lang). */
    val templateKwargs: Map<String, String> = emptyMap(),
    /** Longest reply, thinking included, before the app stops it. Null leaves the reply unwatched. */
    val maxOutputChars: Int? = OutputGuard.REPLY_MAX_CHARS,
    /** Sample like the model maker recommends. Off keeps the engine default, which tasks were tested with. */
    val chatSampling: Boolean = false
)
