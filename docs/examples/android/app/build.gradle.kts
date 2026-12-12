plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

val quick3dRepoRoot = file("../../../..")
val generatedAssetsDir = layout.buildDirectory.dir("generated/quick3dAssets")
val rustManifest = file("../rust/Cargo.toml")
val jniLibsDir = file("src/main/jniLibs")

android {
    namespace = "com.quick3d.android"
    compileSdk = 35
    ndkVersion = (findProperty("ndkVersion") as String?) ?: "27.2.12479018"

    defaultConfig {
        applicationId = "com.quick3d.android"
        minSdk = 26
        targetSdk = 35
        versionCode = 1
        versionName = "0.2.0"

        ndk {
            abiFilters += listOf("arm64-v8a", "armeabi-v7a", "x86_64")
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }

    sourceSets["main"].apply {
        jniLibs.srcDirs(jniLibsDir)
        assets.srcDirs("src/main/assets", generatedAssetsDir)
    }

    androidResources {
        // Keep SPIR-V modules and binary scenes uncompressed so AAsset_openFileDescriptor64 works if needed.
        noCompress += listOf("spv", "gz", "bin")
    }

    packaging {
        jniLibs {
            keepDebugSymbols += "**/*.so"
        }
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.15.0")
}

// Copy bundled test.bin.gz and compiled SPIR-V shaders from the quick-3d repository into APK assets.
val syncQuick3dAssets by tasks.registering(Copy::class) {
    from(quick3dRepoRoot.resolve("test.bin.gz"))
    from(quick3dRepoRoot.resolve("shaders")) {
        include("*.spv")
        into("shaders")
    }
    into(generatedAssetsDir)
}

// Build libquick3d_android.so for Android ABIs via cargo-ndk (requires `cargo install cargo-ndk`).
val cargoNdkBuild by tasks.registering(Exec::class) {
    workingDir = file("../rust")
    val isRelease = gradle.startParameter.taskNames.any { it.contains("Release", ignoreCase = true) }
    val args = mutableListOf(
        "cargo", "ndk",
        "-t", "arm64-v8a",
        "-t", "armeabi-v7a",
        "-t", "x86_64",
        "-p", "26",
        "-o", jniLibsDir.absolutePath,
        "build",
        "--manifest-path", rustManifest.absolutePath,
    )
    if (isRelease) {
        args.add("--release")
    }
    commandLine(args)
}

tasks.named("preBuild") {
    dependsOn(syncQuick3dAssets, cargoNdkBuild)
}
