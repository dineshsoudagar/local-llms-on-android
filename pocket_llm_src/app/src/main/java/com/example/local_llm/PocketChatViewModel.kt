package com.example.local_llm

import androidx.lifecycle.ViewModel

class PocketChatViewModel : ViewModel() {
    var chatController: PersistentChatController? = null
    var modelId: String? = null
    /** A load that was asked for but has no controller yet; a rebuilt screen carries on with it. */
    var requestedModelId: String? = null
    var pendingModelLoadSnapshot: ActiveChatSnapshot? = null
    /** Where the switch in the open automatic loading dialog stands; a rebuilt screen keeps it. */
    var autoLoadSwitchOn = true

    override fun onCleared() {
        if (!LanServerFeature.isRunning()) {
            SharedChatControllerRegistry.clearIf(chatController)
            chatController?.close()
        }
        chatController = null
        requestedModelId = null
        pendingModelLoadSnapshot = null
        super.onCleared()
    }
}
