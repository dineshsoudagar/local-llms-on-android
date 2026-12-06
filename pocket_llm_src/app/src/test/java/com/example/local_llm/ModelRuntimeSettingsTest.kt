package com.example.local_llm

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ModelRuntimeSettingsTest {
    @Test
    fun gemma4ModelsExposeTheir128kContextCeiling() {
        assertEquals(
            ModelRuntimeSettingsLimits.GEMMA_CONTEXT_LENGTH,
            ModelRuntimeSettingsLimits.maxFor(ModelRegistry.gemma4E2B)
        )
        assertEquals(
            ModelRuntimeSettingsLimits.GEMMA_CONTEXT_LENGTH,
            ModelRuntimeSettingsLimits.maxFor(ModelRegistry.gemma4E4B)
        )
    }

    @Test
    fun otherBackendsKeepTheirExistingContextCeilings() {
        assertEquals(
            ModelRuntimeSettingsLimits.LITERT_CONTEXT_LENGTH,
            ModelRuntimeSettingsLimits.maxFor(ModelRegistry.qwen3LiteRt)
        )
        assertEquals(
            ModelRuntimeSettingsLimits.ONNX_CONTEXT_LENGTH,
            ModelRuntimeSettingsLimits.maxFor(ModelRegistry.qwen3)
        )
    }

    @Test
    fun onlyValuesAbove8192RequireExplicitWarning() {
        // A small model on a big phone: 32K fits, no warning.
        assertFalse(ModelRuntimeSettingsLimits.requiresMemoryWarning(32_768, 65_536))
        assertFalse(ModelRuntimeSettingsLimits.requiresMemoryWarning(8_192, 8_192))
        assertTrue(ModelRuntimeSettingsLimits.requiresMemoryWarning(8_193, 8_192))
    }
}
