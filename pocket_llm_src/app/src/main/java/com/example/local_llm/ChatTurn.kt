package com.example.local_llm

import java.util.UUID

enum class ChatRole {
    USER,
    ASSISTANT
}

enum class ChatTurnContentType {
    TEXT,
    IMAGE,
    ATTACHMENT,
    /** The prompt of a generated image; shown in the chat but never sent to the chat model. */
    IMAGE_PROMPT
}

/** What the app has to tell the user about a reply. Turns with [noReply] are never sent to the model. */
enum class ReplyNotice(val noReply: Boolean) {
    NO_REPLY(true),
    /** Only thinking came, and it was stopped for repeating itself. */
    NO_REPLY_LOOP(true),
    /** Only thinking came, and it was stopped at the length limit. */
    NO_REPLY_LENGTH(true),
    LOOP(false),
    LENGTH(false)
}

data class ChatTurn(
    val id: String = UUID.randomUUID().toString(),
    val role: ChatRole,
    val text: String,
    val displayText: String? = null,
    val preResponseStatusText: String? = null,
    val thinkingText: String? = null,
    val thinkingDurationMillis: Long? = null,
    val tokensPerSecond: Float? = null,
    val stopped: Boolean = false,
    val renderAsMarkdown: Boolean = false,
    val isStreaming: Boolean = false,
    val contentType: ChatTurnContentType = ChatTurnContentType.TEXT,
    val imagePath: String? = null,
    val attachmentId: String? = null,
    val attachmentName: String? = null,
    val attachmentKind: AttachmentKind? = null,
    val attachmentProcessingRoute: AttachmentProcessingRoute? = null,
    val toolCalls: List<ExternalToolCall> = emptyList(),
    val toolCallId: String? = null,
    val toolName: String? = null,
    val isToolResult: Boolean = false,
    val notice: ReplyNotice? = null
) {
    val isUser: Boolean
        get() = role == ChatRole.USER

    val isImage: Boolean
        get() = contentType == ChatTurnContentType.IMAGE

    val isAttachment: Boolean
        get() = contentType == ChatTurnContentType.ATTACHMENT

    val isImagePrompt: Boolean
        get() = contentType == ChatTurnContentType.IMAGE_PROMPT

    val transcriptText: String
        get() = if (isImage || isAttachment) "" else displayText ?: text
}

fun ChatTurn.asModelMemoryTurn(): ChatTurn? {
    if (isImage || isAttachment || isImagePrompt || notice?.noReply == true) {
        return null
    }

    return copy(
        displayText = null,
        preResponseStatusText = null,
        thinkingText = null,
        thinkingDurationMillis = null,
        tokensPerSecond = null,
        stopped = false,
        renderAsMarkdown = false,
        isStreaming = false,
        notice = null,
        contentType = ChatTurnContentType.TEXT,
        imagePath = null,
        attachmentId = null,
        attachmentName = null,
        attachmentKind = null,
        attachmentProcessingRoute = null
    )
}

fun List<ChatTurn>.asModelMemoryTurns(): List<ChatTurn> {
    return mapNotNull { it.asModelMemoryTurn() }
}
