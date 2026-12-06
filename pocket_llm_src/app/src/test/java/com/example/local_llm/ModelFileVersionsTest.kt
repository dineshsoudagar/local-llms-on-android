package com.example.local_llm

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.io.RandomAccessFile

class ModelFileVersionsTest {
    @get:Rule
    val temporaryFolder = TemporaryFolder()

    private val artifact = ModelDownloadFile(
        "new.litertlm", "unused", expectedBytes = 200L, replaces = ReplacedModelFile("old.litertlm", 100L)
    )

    private fun file(name: String, bytes: Long): File = temporaryFolder.newFile(name).also { file ->
        RandomAccessFile(file, "rw").use { it.setLength(bytes) }
    }

    @Test
    fun usesTheOldFileWhileTheNewOneIsMissing() {
        val old = file("old.litertlm", 100L)
        assertEquals(old, ModelFileVersions.installed(temporaryFolder.root, artifact))
        assertEquals(old, ModelFileVersions.outdated(temporaryFolder.root, artifact))
        assertEquals(100L, ModelFileVersions.artifactFor(old, artifact).expectedBytes)
    }

    @Test
    fun prefersTheNewFile() {
        file("old.litertlm", 100L)
        val current = file("new.litertlm", 200L)
        assertEquals(current, ModelFileVersions.installed(temporaryFolder.root, artifact))
        assertNull(ModelFileVersions.outdated(temporaryFolder.root, artifact))
        assertEquals(artifact, ModelFileVersions.artifactFor(current, artifact))
    }

    @Test
    fun ignoresIncompleteFiles() {
        file("old.litertlm", 99L)
        file("new.litertlm", 150L)
        assertNull(ModelFileVersions.installed(temporaryFolder.root, artifact))
    }

    @Test
    fun deletesOnlyTheOldFileAndItsCaches() {
        val old = file("old.litertlm", 100L)
        val cache = file("old.litertlm_gpu.bin", 5L)
        val current = file("new.litertlm", 200L)
        assertTrue(ModelFileVersions.delete(temporaryFolder.root, "old.litertlm"))
        assertFalse(old.exists())
        assertFalse(cache.exists())
        assertTrue(current.exists())
    }
}
