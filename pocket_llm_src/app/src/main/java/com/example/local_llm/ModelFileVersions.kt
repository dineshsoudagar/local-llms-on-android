package com.example.local_llm

import java.io.File

/** Which file of a model is on the phone, for models whose file was replaced by a newer one. */
object ModelFileVersions {
    fun installed(directory: File, artifact: ModelDownloadFile): File? {
        val current = File(directory, artifact.localFileName)
        if (matches(current, artifact.expectedBytes)) return current
        return outdated(directory, artifact)
    }

    /** The replaced file, only while it is complete and the current one is not there yet. */
    fun outdated(directory: File, artifact: ModelDownloadFile): File? {
        val old = artifact.replaces ?: return null
        if (matches(File(directory, artifact.localFileName), artifact.expectedBytes)) return null
        return File(directory, old.localFileName).takeIf { matches(it, old.expectedBytes) }
    }

    /** Deletes [fileName] and the files named after it. Returns true if [fileName] itself was deleted. */
    fun delete(directory: File, fileName: String): Boolean {
        var deleted = false
        directory.listFiles().orEmpty()
            .filter { it.isFile && (it.name == fileName || it.name.startsWith("$fileName.") || it.name.startsWith("${fileName}_")) }
            .forEach { if (it.delete() && it.name == fileName) deleted = true }
        return deleted
    }

    /** The size check for [file], which may be the current file or the one it replaces. */
    fun artifactFor(file: File, artifact: ModelDownloadFile): ModelDownloadFile {
        val old = artifact.replaces?.takeIf { it.localFileName == file.name } ?: return artifact
        return artifact.copy(localFileName = old.localFileName, expectedBytes = old.expectedBytes)
    }

    private fun matches(file: File, expectedBytes: Long?): Boolean =
        file.isFile && file.length() > 0L && (expectedBytes == null || file.length() == expectedBytes)
}
