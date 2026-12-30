package com.example.local_llm

/**
 * Decides whether a model may be loaded without the user asking for it: at app start, after a
 * download and after an import. A load the user taps is always allowed and does not pass here.
 */
object ModelAutoLoadPolicy {
    /**
     * [loadRequested] is a load the user already asked for that a screen rebuild (rotation, theme
     * change) interrupted; it carries on whatever the setting says.
     */
    fun mayLoad(autoLoadEnabled: Boolean, manuallyUnloaded: Boolean, loadRequested: Boolean = false): Boolean =
        loadRequested || (autoLoadEnabled && !manuallyUnloaded)

    /**
     * Whether to show the one-time dialog with the automatic loading switch. [busy] is anything that comes first:
     * a load already asked for, a model in memory, content shared from another app, terms not accepted.
     */
    fun shouldOfferChoice(alreadyChosen: Boolean, modelOnPhone: Boolean, busy: Boolean): Boolean =
        !alreadyChosen && modelOnPhone && !busy
}
