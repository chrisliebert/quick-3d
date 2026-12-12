# Keep native JNI/NativeActivity symbols intact if R8/ProGuard is enabled for release builds.
-keepclasseswithmembernames class * {
    native <methods>;
}
-keep class com.quick3d.android.Quick3dActivity { *; }
