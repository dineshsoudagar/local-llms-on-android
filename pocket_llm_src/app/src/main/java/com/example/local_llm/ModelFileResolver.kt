package com.example.local_llm

import android.content.Context
import java.io.File
import java.io.FileNotFoundException
import java.io.FileOutputStream

class ModelFileResolver(private val context: Context) {

    fun getModelDirectory(descriptor: ModelDescriptor): File {
        return File(context.filesDir, "models/${descriptor.id}").apply { mkdirs() }
    }

    fun getDownloadedFile(descriptor: ModelDescriptor, fileName: String): File {
        return File(getModelDirectory(descriptor), fileName)
    }

    fun isFileDownloaded(descriptor: ModelDescriptor, fileName: String): Boolean {
        return installedFile(descriptor, fileName) != null
    }

    /** The file to load: the current one, or the one it replaces while only that is on the phone. */
    private fun installedFile(descriptor: ModelDescriptor, fileName: String): File? {
        val artifact = descriptor.downloadFiles.firstOrNull { it.localFileName == fileName }
            ?: ModelDownloadFile(fileName, "")
        return ModelFileVersions.installed(getModelDirectory(descriptor), artifact)
    }

    /** True while the model still runs from a file that has a newer replacement. */
    fun hasOutdatedFile(descriptor: ModelDescriptor): Boolean {
        val directory = getModelDirectory(descriptor)
        return descriptor.downloadFiles.any { ModelFileVersions.outdated(directory, it) != null }
    }

    fun outdatedBytes(descriptor: ModelDescriptor): Long {
        val directory = getModelDirectory(descriptor)
        return descriptor.downloadFiles.sumOf { ModelFileVersions.outdated(directory, it)?.length() ?: 0L }
    }

    /** Deletes replaced files and the engine caches built from them. Returns true if a model file went. */
    fun deleteReplacedFiles(descriptor: ModelDescriptor): Boolean {
        val directory = getModelDirectory(descriptor)
        var deleted = false
        descriptor.downloadFiles.forEach { artifact ->
            val old = artifact.replaces ?: return@forEach
            if (ModelFileVersions.delete(directory, old.localFileName)) deleted = true
            ModelFileVersions.delete(context.cacheDir, old.localFileName)
        }
        return deleted
    }

    // Bundled assets cannot change while the app runs. Looking one up opens it and, when it is missing,
    // walks the whole asset tree, which is too slow to repeat for every model row on the main thread.
    private val bundledAssetCache = java.util.concurrent.ConcurrentHashMap<String, Boolean>()

    fun hasBundledAsset(fileName: String): Boolean {
        return bundledAssetCache.getOrPut(fileName) {
            runCatching {
                AssetLocator.resolvePath(context, fileName)
                true
            }.getOrDefault(false)
        }
    }

    fun isModelDownloaded(descriptor: ModelDescriptor): Boolean {
        return descriptor.downloadFiles.all { downloadFile ->
            isFileDownloaded(descriptor, downloadFile.localFileName)
        }
    }

    fun isModelAvailable(descriptor: ModelDescriptor): Boolean {
        return descriptor.downloadFiles.all { downloadFile ->
            isFileDownloaded(descriptor, downloadFile.localFileName) ||
                hasBundledAsset(downloadFile.localFileName)
        }
    }

    fun deleteDownloadedModel(descriptor: ModelDescriptor): Boolean {
        val modelDirectory = getModelDirectory(descriptor)
        if (!modelDirectory.exists()) {
            return true
        }

        return modelDirectory.deleteRecursively()
    }

    fun resolveModelFile(descriptor: ModelDescriptor): File {
        return resolveFile(descriptor, descriptor.primaryModelFileName)
    }

    fun resolveFile(descriptor: ModelDescriptor, fileName: String): File {
        installedFile(descriptor, fileName)?.let { return it }
        val downloadedFile = getDownloadedFile(descriptor, fileName)

        val resolvedAssetPath = runCatching { AssetLocator.resolvePath(context, fileName) }
            .getOrElse {
                throw FileNotFoundException(
                    "Missing '$fileName' for ${descriptor.displayName}. Download the model first."
                )
            }

        val tempFile = File(downloadedFile.absolutePath + ".tmp")
        tempFile.parentFile?.mkdirs()

        context.assets.open(resolvedAssetPath).use { input ->
            FileOutputStream(tempFile).use { output ->
                input.copyTo(output)
            }
        }

        if (downloadedFile.exists()) {
            downloadedFile.delete()
        }
        check(tempFile.renameTo(downloadedFile)) {
            "Failed to move copied asset into place: ${downloadedFile.absolutePath}"
        }

        return downloadedFile
    }
}
