package com.example.local_llm

import android.os.Process
import android.util.Log
import java.io.File

/**
 * LiteRT-LM GPU generation needs OpenCL. Without it the engine falls back to WebGPU, takes minutes
 * to load and then fails on the first reply, so such devices should load chat models on CPU.
 * The check uses the same app linker namespace as LiteRT (libOpenCL.so is declared in the manifest).
 */
object OpenClSupport {
    private const val TAG = "OpenClSupport"

    val available: Boolean by lazy {
        val found = canLoad()
        Log.i(TAG, "OpenCL available: $found")
        found
    }

    private fun canLoad(): Boolean {
        if (runCatching { System.loadLibrary("OpenCL") }.isSuccess) return true
        val libDir = if (Process.is64Bit()) "lib64" else "lib"
        return listOf("/vendor/$libDir", "/system/vendor/$libDir", "/system/$libDir")
            .map { File(it, "libOpenCL.so") }
            .any { file -> file.exists() && runCatching { System.load(file.absolutePath) }.isSuccess }
    }
}
