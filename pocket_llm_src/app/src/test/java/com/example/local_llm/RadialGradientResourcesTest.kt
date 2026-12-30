package com.example.local_llm

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

/**
 * Android 7 to 9 crash while opening a screen whose radial gradient has a theme attribute (?attr) of its own:
 * applying the theme reads the gradient again without its radius. Tint the shape instead.
 */
class RadialGradientResourcesTest {

    @Test
    fun radialGradientsHaveNoThemeAttributes() {
        val gradients = File("src").walkTopDown()
            .filter { it.extension == "xml" && it.parentFile.name.startsWith("drawable") }
            .flatMap { file -> GRADIENT.findAll(file.readText()).map { file.name to it.value } }
            .filter { (_, tag) -> "android:type=\"radial\"" in tag }
            .toList()

        assertTrue("No radial gradient found, is the path still right?", gradients.isNotEmpty())
        assertEquals(emptyList<String>(), gradients.filter { (_, tag) -> "\"?" in tag }.map { it.first })
    }

    private companion object {
        val GRADIENT = Regex("<gradient[^>]*>")
    }
}
