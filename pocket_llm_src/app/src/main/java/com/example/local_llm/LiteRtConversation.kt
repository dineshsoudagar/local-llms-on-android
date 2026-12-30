package com.example.local_llm

import android.util.Log
import com.google.ai.edge.litertlm.Conversation
import com.google.ai.edge.litertlm.Message
import com.google.ai.edge.litertlm.MessageCallback
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.callbackFlow
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

/**
 * A LiteRT-LM conversation that is only closed after the engine has finished its reply.
 *
 * Stopping the collector does not stop the engine, and the engine ignores a cancel that arrives before
 * it has queued the prompt. Closing the conversation then crashes the app when the prompt has been read
 * (google-ai-edge/LiteRT-LM#3771, fixed in 0.21.0). So [close] repeats the cancel until the engine
 * reports the end of the reply. It can block for as long as the engine needs to read the prompt.
 */
internal class LiteRtConversation(val native: Conversation) : AutoCloseable {

    @Volatile
    private var runningReply: CountDownLatch? = null

    fun reply(message: Message): Flow<Message> = callbackFlow {
        val finished = CountDownLatch(1)
        runningReply = finished
        try {
            native.sendMessageAsync(message, object : MessageCallback {
                override fun onMessage(message: Message) {
                    trySend(message)
                }

                override fun onDone() {
                    finished.countDown()
                    channel.close()
                }

                override fun onError(throwable: Throwable) {
                    finished.countDown()
                    channel.close(throwable)
                }
            })
        } catch (error: Throwable) {
            finished.countDown()
            throw error
        }
        awaitClose { }
    }

    fun cancel() = native.cancelProcess()

    override fun close() {
        runningReply?.let(::stopAndWait)
        native.close()
    }

    private fun stopAndWait(reply: CountDownLatch) {
        val deadline = System.nanoTime() + TimeUnit.MINUTES.toNanos(MAX_WAIT_MINUTES)
        while (reply.count > 0L) {
            native.cancelProcess()
            if (reply.await(CANCEL_INTERVAL_MS, TimeUnit.MILLISECONDS)) return
            if (System.nanoTime() > deadline) {
                Log.e(TAG, "The engine did not end its reply within $MAX_WAIT_MINUTES minutes.")
                return
            }
        }
    }

    private companion object {
        const val TAG = "LiteRtConversation"
        const val CANCEL_INTERVAL_MS = 100L

        /** The engine's own limit for waiting on a session. */
        const val MAX_WAIT_MINUTES = 10L
    }
}
