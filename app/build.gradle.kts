import java.util.zip.ZipFile

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
}
android {
    namespace = "app.inphotomaniak"
    compileSdk = 36
    ndkVersion = "28.2.13676358"
    defaultConfig {
        applicationId = "app.inphotomaniak"
        minSdk = 26
        targetSdk = 35
        versionCode = 16
        versionName = "0.9.2"
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
        externalNativeBuild {
            cmake {
                arguments += "-DANDROID_STL=c++_static"
                targets += "sentencepiece_jni"
            }
        }
    }
    val isReleaseTask = gradle.startParameter.taskNames.any { it.contains("Release", ignoreCase = true) }
    if (isReleaseTask) {
        splits {
            abi {
                isEnable = true
                reset()
                include("arm64-v8a", "armeabi-v7a")
                isUniversalApk = false
            }
        }
    } else {
        defaultConfig.ndk {
            abiFilters += listOf("arm64-v8a", "armeabi-v7a", "x86_64")
        }
    }
    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
        }
    }
    packaging {
        jniLibs {
            useLegacyPackaging = false
        }
    }
    flavorDimensions += "edition"
    productFlavors {
        create("FOSS") {
            dimension = "edition"
            resValue("string", "edition_name", "FOSS")
        }
        create("nonFOSS") {
            dimension = "edition"
            resValue("string", "edition_name", "nonFOSS")
        }
    }
    buildFeatures { compose = true; buildConfig = true }
    compileOptions { sourceCompatibility = JavaVersion.VERSION_17; targetCompatibility = JavaVersion.VERSION_17 }
    kotlinOptions { jvmTarget = "17" }
}
dependencies {
    implementation(platform("androidx.compose:compose-bom:2025.04.01"))
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.material:material-icons-extended")
    implementation("androidx.compose.ui:ui-tooling-preview")
    debugImplementation("androidx.compose.ui:ui-tooling")
    "nonFOSSImplementation"("com.google.android.gms:play-services-cast-framework:22.3.1")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("androidx.fragment:fragment-ktx:1.8.6")
    implementation("androidx.activity:activity-compose:1.10.1")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.9.0")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.9.0")
    implementation("androidx.lifecycle:lifecycle-process:2.9.0")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.10.2")
    implementation("com.squareup.okhttp3:okhttp:4.12.0")
    implementation("io.coil-kt:coil-compose:2.7.0")
    implementation("androidx.exifinterface:exifinterface:1.4.2")
    implementation("androidx.media3:media3-exoplayer:1.6.1")
    implementation("androidx.media3:media3-ui:1.6.1")
    implementation("androidx.media3:media3-datasource-okhttp:1.6.1")
    // Local on-device ML intelligence stack (shared by FOSS and nonFOSS).
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.32.0")
    implementation("net.zetetic:sqlcipher-android:4.20.0@aar")
    implementation("androidx.sqlite:sqlite:2.7.0")
    implementation("org.maplibre.gl:android-sdk:13.8.1")
    implementation("androidx.work:work-runtime-ktx:2.10.1")
    androidTestImplementation(platform("androidx.compose:compose-bom:2025.04.01"))
    androidTestImplementation("androidx.compose.ui:ui-test-junit4")
    debugImplementation("androidx.compose.ui:ui-test-manifest")
    androidTestImplementation("androidx.test:runner:1.6.2")
    androidTestImplementation("androidx.test.espresso:espresso-core:3.7.0")
    androidTestImplementation("com.squareup.okhttp3:mockwebserver:4.12.0")
    androidTestImplementation("com.squareup.okhttp3:okhttp-tls:4.12.0")
    androidTestImplementation("androidx.test.ext:junit:1.2.1")
    testImplementation("junit:junit:4.13.2")
    testImplementation("org.json:json:20240303")
    testImplementation("com.squareup.okhttp3:mockwebserver:4.12.0")
}

// Keep proprietary Google SDKs and non-FOSS face weight references out of every FOSS configuration, including tests.
val forbiddenFossSubstrings = listOf("insightface", "buffalo_", "scrfd_", "w600k_")
configurations.configureEach {
    if (name.startsWith("foss", ignoreCase = true)) {
        resolutionStrategy.eachDependency {
            val group = requested.group
            val moduleName = requested.name
            val coord = "${group}:${moduleName}:${requested.version}".lowercase()
            val isProprietaryGoogle =
                group == "com.google.android.gms" ||
                group == "com.google.firebase" ||
                group == "com.google.android.play" ||
                group.startsWith("com.google.ads") ||
                group == "com.google.mlkit" ||
                group.startsWith("com.google.mlkit.") ||
                group == "com.google.ai.edge.litert.playservices" ||
                coord.contains("com.google.ai.edge.litert.playservices")
            val isForbiddenWeight = forbiddenFossSubstrings.any { coord.contains(it) }
            if (isProprietaryGoogle || isForbiddenWeight) {
                throw GradleException("Proprietary or forbidden dependency is not allowed in FOSS: $requested")
            }
        }
    }
}

tasks.register("fossDependencyReport") {
    description = "List the resolved libraries packaged in the FOSS debug APK."
    doLast {
        configurations.getByName("FOSSDebugRuntimeClasspath").resolvedConfiguration.resolvedArtifacts
            .map { it.moduleVersion.id.toString() }.distinct().sorted().forEach { println(it) }
    }
}

tasks.register("verify16KbPageAlignment") {
    description = "Verify 16 KB ELF LOAD alignment on arm64-v8a/x86_64 native libs and zipalign -P 16 on FOSS debug APK."
    dependsOn("assembleFOSSDebug")
    doLast {
        val apkFile = layout.buildDirectory.file("outputs/apk/FOSS/debug/app-FOSS-debug.apk").get().asFile
        if (!apkFile.isFile) {
            throw GradleException("FOSS debug APK not found: ${apkFile.absolutePath}")
        }

        val isWindows = System.getProperty("os.name").lowercase().contains("win")
        val exeSuffix = if (isWindows) ".exe" else ""
        val sdkDir = android.sdkDirectory
        val ndkDir = android.ndkDirectory

        val prebuiltDir = File(ndkDir, "toolchains/llvm/prebuilt")
        val readelf = prebuiltDir.listFiles()
            ?.map { File(it, "bin/llvm-readelf$exeSuffix") }
            ?.firstOrNull { it.isFile }
            ?: throw GradleException("llvm-readelf not found under ${prebuiltDir.absolutePath}")

        val zipalign = File(sdkDir, "build-tools/35.0.0/zipalign$exeSuffix")
            .takeIf { it.isFile }
            ?: throw GradleException("zipalign not found at ${sdkDir.absolutePath}/build-tools/35.0.0/zipalign$exeSuffix")

        val tempDir = layout.buildDirectory.dir("tmp/verify16KbPageAlignment").get().asFile
        if (tempDir.exists()) tempDir.deleteRecursively()
        tempDir.mkdirs()

        val checkedLibs = mutableListOf<String>()
        val unalignedLibs = mutableListOf<String>()
        val requiredAbis = listOf("arm64-v8a", "x86_64")
        val seenAbis = mutableSetOf<String>()

        ZipFile(apkFile).use { zip ->
            val entries = zip.entries()
            while (entries.hasMoreElements()) {
                val entry = entries.nextElement()
                val name = entry.name
                if (!name.startsWith("lib/") || !name.endsWith(".so")) continue
                val abi = name.removePrefix("lib/").substringBefore("/")
                if (abi !in requiredAbis) continue
                seenAbis += abi

                val outSo = File(tempDir, name.replace("/", "_"))
                zip.getInputStream(entry).use { input ->
                    outSo.outputStream().use { output -> input.copyTo(output) }
                }

                val proc = ProcessBuilder(readelf.absolutePath, "-lW", outSo.absolutePath)
                    .redirectErrorStream(true)
                    .start()
                val output = proc.inputStream.bufferedReader().readText()
                val exit = proc.waitFor()
                if (exit != 0) {
                    throw GradleException("llvm-readelf failed (exit $exit) for $name:\n$output")
                }

                val loadLines = output.lineSequence()
                    .map { it.trim() }
                    .filter { it.startsWith("LOAD") }
                    .toList()
                if (loadLines.isEmpty()) {
                    throw GradleException("No LOAD segments found in $name")
                }

                for (line in loadLines) {
                    val tokens = line.split(Regex("\\s+"))
                    val alignToken = tokens.lastOrNull() ?: "0x0"
                    val alignVal = alignToken.removePrefix("0x").removePrefix("0X").toLongOrNull(16)
                        ?: throw GradleException("Could not parse LOAD alignment '$alignToken' in $name: $line")
                    if (alignVal < 16384L) {
                        unalignedLibs += "$name (p_align=$alignToken < 0x4000)"
                    }
                }
                checkedLibs += name
            }
        }

        val missingAbis = requiredAbis.filter { it !in seenAbis }
        if (missingAbis.isNotEmpty()) {
            throw GradleException("Missing native libraries for required ABIs $missingAbis in ${apkFile.name}")
        }
        if (unalignedLibs.isNotEmpty()) {
            throw GradleException("16 KB ELF alignment check FAILED:\n" + unalignedLibs.joinToString("\n"))
        }

        val zipProc = ProcessBuilder(zipalign.absolutePath, "-c", "-P", "16", "4", apkFile.absolutePath)
            .redirectErrorStream(true)
            .start()
        val zipOut = zipProc.inputStream.bufferedReader().readText()
        val zipExit = zipProc.waitFor()
        if (zipExit != 0) {
            throw GradleException("zipalign -c -P 16 4 FAILED (exit $zipExit) for ${apkFile.name}:\n$zipOut")
        }

        println("16 KB alignment PASSED: ${checkedLibs.size} libs checked across $requiredAbis + zipalign -P 16 OK")
    }
}

tasks.matching { it.name == "check" }.configureEach {
    dependsOn("verify16KbPageAlignment")
}
