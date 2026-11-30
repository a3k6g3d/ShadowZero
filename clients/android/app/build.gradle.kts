plugins {
    id("com.android.application")
    // AGP 9 has built-in Kotlin: the kotlin-android plugin is no longer applied.
    id("org.jetbrains.kotlin.plugin.compose") version "2.2.10"
    id("org.jetbrains.kotlin.plugin.serialization") version "2.2.10"
}

android {
    namespace = "com.shadowzero.remote"
    compileSdk = 37
    buildToolsVersion = "37.0.0"

    defaultConfig {
        applicationId = "com.shadowzero.remote"
        minSdk = 24
        targetSdk = 37
        versionCode = 7
        versionName = "0.2.5"
    }

    buildTypes {
        release {
            isMinifyEnabled = false
        }
    }

    // the release build's lint pass needs a lint download the offline build does not have (STATUS 247)
    lint {
        checkReleaseBuilds = false
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    buildFeatures {
        compose = true
    }

    sourceSets["main"].manifest.srcFile("src/main/AndroidManifest.xml")
}

/** The 3-D viewer page of the app, assets/viewer.html: the PC page's own model readers, viewer and styles cut out of ui.rs, then
 *  viewer-shim.js.  One copy of the code: a change to the PC viewer is in the next app build, and a marker that moved stops the build. */
abstract class ViewerPageTask : DefaultTask() {
    @get:InputFile abstract val page: RegularFileProperty
    @get:InputFile abstract val shim: RegularFileProperty
    @get:OutputDirectory abstract val outputDir: DirectoryProperty

    @TaskAction
    fun make() {
        val ui = page.get().asFile.readText().replace("\r\n", "\n")
        /** From the line starting with [from] up to the one starting with [to], or through it. */
        fun cut(from: String, to: String, through: Boolean = false): String {
            val a = ui.indexOf("\n$from")
            val b = if (a < 0) -1 else ui.indexOf("\n$to", a + from.length)
            require(a >= 0 && b >= 0) { "viewer page: ui.rs no longer has the part from '$from' to '$to'" }
            return ui.substring(a + 1, if (through) ui.indexOf('\n', b + 1) + 1 else b + 1)
        }
        val styles = cut("    :root {", "    }", through = true) + cut("    .ovl { position: fixed", "    .v3d-help {", through = true)
        val code = cut("    function parseSTL(buf) {", "    // the picture of an attached model") +
            cut("    // ---- 3-D viewer (WebGL2", "    // ---- model cards:")
        for (need in listOf("function parseSTEP(", "function glScene(", "function openViewer(", "function paintModel(", "function project("))
            require(need in code) { "viewer page: $need was not cut out of ui.rs" }
        val html = "<!DOCTYPE html>\n<html><head><meta charset=\"utf-8\">" +
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1, maximum-scale=1, user-scalable=no\">\n<style>\n" + styles +
            "    html, body { margin: 0; height: 100%; background: #090a0f; color: var(--text); font-family: system-ui, sans-serif; }\n" +
            "    [data-v=open] { display: none; }\n    .ovl-title { max-width: 62vw; }\n    .v3d-help { right: 0.8rem; }\n" +
            "</style></head>\n<body><script>\n" + code + shim.get().asFile.readText() + "</script></body></html>\n"
        outputDir.get().asFile.resolve("viewer.html").writeText(html)
    }
}

val viewerPage = tasks.register<ViewerPageTask>("viewerPage") {
    page.set(rootProject.layout.projectDirectory.file("../../crates/shadowzero-serve/src/ui.rs"))
    shim.set(layout.projectDirectory.file("viewer-shim.js"))
}

androidComponents {
    onVariants { variant -> variant.sources.assets?.addGeneratedSourceDirectory(viewerPage, ViewerPageTask::outputDir) }
}

dependencies {
    implementation(platform("androidx.compose:compose-bom:2026.09.00"))
    implementation("androidx.activity:activity-compose:1.10.1")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.material:material-icons-core:1.7.8")
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.foundation:foundation")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.9.1")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.9.1")
    implementation("androidx.navigation:navigation-compose:2.9.0")
    implementation("androidx.core:core-ktx:1.6.0")
    implementation("androidx.datastore:datastore-preferences:1.1.7")
    implementation("com.squareup.okhttp3:okhttp:4.12.0")
    implementation("org.jetbrains.kotlinx:kotlinx-serialization-json:1.9.0")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.10.2")
    testImplementation("junit:junit:4.13.2")
}
