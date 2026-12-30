package com.example.local_llm

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ModelAutoLoadPolicyTest {
    @Test
    fun loadsByItselfOnlyWhenTheSettingIsOnAndNothingWasUnloaded() {
        assertTrue(ModelAutoLoadPolicy.mayLoad(autoLoadEnabled = true, manuallyUnloaded = false))
        assertFalse(ModelAutoLoadPolicy.mayLoad(autoLoadEnabled = false, manuallyUnloaded = false))
        assertFalse(ModelAutoLoadPolicy.mayLoad(autoLoadEnabled = true, manuallyUnloaded = true))
        assertFalse(ModelAutoLoadPolicy.mayLoad(autoLoadEnabled = false, manuallyUnloaded = true))
    }

    @Test
    fun offersTheChoiceOnceAndOnlyWhenAModelIsThereAndNothingElseComesFirst() {
        assertTrue(ModelAutoLoadPolicy.shouldOfferChoice(alreadyChosen = false, modelOnPhone = true, busy = false))
        assertFalse(ModelAutoLoadPolicy.shouldOfferChoice(alreadyChosen = true, modelOnPhone = true, busy = false))
        assertFalse(ModelAutoLoadPolicy.shouldOfferChoice(alreadyChosen = false, modelOnPhone = false, busy = false))
        assertFalse(ModelAutoLoadPolicy.shouldOfferChoice(alreadyChosen = false, modelOnPhone = true, busy = true))
    }

    @Test
    fun aLoadTheUserAskedForSurvivesAScreenRebuild() {
        assertTrue(ModelAutoLoadPolicy.mayLoad(autoLoadEnabled = false, manuallyUnloaded = false, loadRequested = true))
        assertTrue(ModelAutoLoadPolicy.mayLoad(autoLoadEnabled = true, manuallyUnloaded = true, loadRequested = true))
    }
}
