package com.example.local_llm

import android.content.Context
import java.io.FileNotFoundException

/** Finds a bundled file in the assets folder itself or in one folder directly inside it. */
object AssetLocator {

    fun resolvePath(context: Context, preferredPath: String): String {
        val assets = context.applicationContext.assets
        return resolvePath(
            preferredPath = preferredPath,
            topLevelEntries = { runCatching { assets.list("").orEmpty().toList() }.getOrDefault(emptyList()) },
            exists = { path -> runCatching { assets.open(path).close() }.isSuccess }
        )
    }

    /**
     * Only opens candidate paths. Listing every folder instead froze the app on
     * some phones: the libraries bundle hundreds of files, and this runs on the main thread.
     */
    internal fun resolvePath(
        preferredPath: String,
        topLevelEntries: () -> List<String>,
        exists: (String) -> Boolean
    ): String {
        if (exists(preferredPath)) {
            return preferredPath
        }

        val fileName = preferredPath.substringAfterLast('/')
        val matches = (listOf(fileName) + topLevelEntries().map { "$it/$fileName" })
            .filter { it != preferredPath && exists(it) }

        return when (matches.size) {
            1 -> matches.single()
            0 -> throw FileNotFoundException(
                "Could not find '$preferredPath' in app assets. " +
                    "Place it in app/src/main/assets/ or inside a single nested model folder."
            )
            else -> throw FileNotFoundException(
                "Found multiple assets named '$fileName': ${matches.joinToString()}. " +
                    "Keep only one copy or update the configured asset path."
            )
        }
    }
}
