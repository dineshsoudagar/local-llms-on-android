package com.example.local_llm

import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.FileNotFoundException

class AssetLocatorTest {

    private val folders = listOf("Readme.md", "legal", "models", "more")
    private val opened = mutableListOf<String>()

    private fun find(path: String, vararg files: String): String =
        AssetLocator.resolvePath(path, { folders }, { opened += it; it in files })

    @Test
    fun findsFileInTheAssetsFolder() {
        assertEquals("tokenizer.json", find("tokenizer.json", "tokenizer.json", "models/tokenizer.json"))
        assertEquals(listOf("tokenizer.json"), opened)
    }

    @Test
    fun findsFileInOneNestedFolder() {
        assertEquals("models/model.onnx", find("model.onnx", "models/model.onnx"))
    }

    @Test
    fun findsFileElsewhereWhenThePreferredFolderIsWrong() {
        assertEquals("models/model.onnx", find("old/model.onnx", "models/model.onnx"))
        assertEquals("model.onnx", find("old/model.onnx", "model.onnx"))
    }

    @Test
    fun missingFileOnlyChecksTheTopLevel() {
        assertThrows(FileNotFoundException::class.java) { find("model.onnx") }
        assertEquals(1 + folders.size, opened.size)
    }

    @Test
    fun twoCopiesAreReported() {
        val error = assertThrows(FileNotFoundException::class.java) {
            find("model.onnx", "models/model.onnx", "more/model.onnx")
        }
        assertTrue(error.message!!.contains("multiple assets"))
    }
}
