# Copyright (C) 2016-2026 Chris Liebert

cmake_minimum_required(VERSION 3.16)
project(quick3dwrapper LANGUAGES C CXX)

option(QUICK3D_SHARED "Link against the quick3d shared library instead of the static library" OFF)
option(QUICK3D_SQLITE "Link extra dependencies required when quick3d is built with --features sqlite" OFF)

if(NOT DEFINED QUICK3D_INCLUDE_DIR OR QUICK3D_INCLUDE_DIR STREQUAL "")
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/quick3d.i" AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/quick3d.h")
        set(QUICK3D_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
    else()
        get_filename_component(QUICK3D_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
    endif()
endif()

if(NOT EXISTS "${QUICK3D_INCLUDE_DIR}/quick3d.i" OR NOT EXISTS "${QUICK3D_INCLUDE_DIR}/quick3d.h")
    message(FATAL_ERROR "quick3d.i and quick3d.h not found in QUICK3D_INCLUDE_DIR=${QUICK3D_INCLUDE_DIR}")
endif()

if(NOT DEFINED QUICK3D_LIB_DIR OR QUICK3D_LIB_DIR STREQUAL "")
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/quick3d.lib" OR EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/libquick3d.a")
        set(QUICK3D_LIB_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
    else()
        get_filename_component(_q3d_root "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
        if(CMAKE_BUILD_TYPE STREQUAL "Release" AND EXISTS "${_q3d_root}/target/release")
            set(QUICK3D_LIB_DIR "${_q3d_root}/target/release")
        elseif(EXISTS "${_q3d_root}/target/debug")
            set(QUICK3D_LIB_DIR "${_q3d_root}/target/debug")
        else()
            set(QUICK3D_LIB_DIR "${_q3d_root}/target/release")
        endif()
    endif()
endif()

if(QUICK3D_SHARED)
    if(WIN32)
        find_library(QUICK3D_LIBRARY NAMES quick3d.dll quick3d.dll.lib PATHS "${QUICK3D_LIB_DIR}" NO_DEFAULT_PATH REQUIRED)
    else()
        find_library(QUICK3D_LIBRARY NAMES quick3d PATHS "${QUICK3D_LIB_DIR}" NO_DEFAULT_PATH REQUIRED)
    endif()
else()
    if(WIN32)
        find_library(QUICK3D_LIBRARY NAMES quick3d PATHS "${QUICK3D_LIB_DIR}" NO_DEFAULT_PATH REQUIRED)
    else()
        find_library(QUICK3D_LIBRARY NAMES libquick3d.a quick3d PATHS "${QUICK3D_LIB_DIR}" NO_DEFAULT_PATH REQUIRED)
    endif()
endif()

set(QUICK3D_LINK_LIBS "${QUICK3D_LIBRARY}")

if(NOT QUICK3D_SHARED)
    if(MSVC)
        list(APPEND QUICK3D_LINK_LIBS
            legacy_stdio_definitions
            kernel32
            ntdll
            userenv
            ws2_32
            dbghelp
            user32
            gdi32
            advapi32
            shell32
            ole32
            imm32
            dwmapi
            uxtheme
        )
        if(QUICK3D_SQLITE)
            list(APPEND QUICK3D_LINK_LIBS sqlite3)
        endif()
    elseif(APPLE)
        list(APPEND QUICK3D_LINK_LIBS
            "-framework Cocoa"
            "-framework Foundation"
            "-framework QuartzCore"
            "-framework CoreVideo"
            "-framework CoreGraphics"
            "-framework IOKit"
        )
        if(QUICK3D_SQLITE)
            list(APPEND QUICK3D_LINK_LIBS c++ sqlite3)
        endif()
    else()
        list(APPEND QUICK3D_LINK_LIBS pthread dl m)
        if(QUICK3D_SQLITE)
            list(APPEND QUICK3D_LINK_LIBS stdc++ sqlite3)
        endif()
    endif()
endif()

find_package(Python3 COMPONENTS Interpreter Development REQUIRED)

find_package(SWIG QUIET)
if(NOT SWIG_FOUND)
    message(FATAL_ERROR
        "SWIG not found. Install SWIG (or pass -DSWIG_EXECUTABLE=...) to build the native _quick3dwrapper Python module; "
        "the pure-Python ctypes fallback in ffi/Python/quick3dwrapper.py works without SWIG."
    )
endif()

include(UseSWIG)
set(UseSWIG_TARGET_NAME_PREFERENCE STANDARD)

set(_q3d_swig_interface "${QUICK3D_INCLUDE_DIR}/quick3d.i")
set_property(SOURCE "${_q3d_swig_interface}" PROPERTY INCLUDE_DIRECTORIES "${QUICK3D_INCLUDE_DIR}")
set_property(SOURCE "${_q3d_swig_interface}" PROPERTY SWIG_MODULE_NAME quick3dwrapper)

swig_add_library(quick3dwrapper
    TYPE MODULE
    LANGUAGE python
    OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/python"
    OUTFILE_DIR "${CMAKE_CURRENT_BINARY_DIR}"
    SOURCES "${_q3d_swig_interface}"
)

target_include_directories(quick3dwrapper PRIVATE "${QUICK3D_INCLUDE_DIR}")
target_link_directories(quick3dwrapper PRIVATE "${QUICK3D_LIB_DIR}")
target_link_libraries(quick3dwrapper PRIVATE Python3::Module ${QUICK3D_LINK_LIBS})

set_target_properties(quick3dwrapper PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
    C_EXTENSIONS OFF
)

if(WIN32)
    target_compile_definitions(quick3dwrapper PRIVATE _CRT_SECURE_NO_WARNINGS)
endif()
if(MSVC)
    # Rust staticlib targets the dynamic release CRT (/defaultlib:msvcrt).
    set_property(TARGET quick3dwrapper PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")
endif()

get_property(_q3d_swig_support_files TARGET quick3dwrapper PROPERTY SWIG_SUPPORT_FILES)
install(TARGETS quick3dwrapper LIBRARY DESTINATION . RUNTIME DESTINATION .)
if(_q3d_swig_support_files)
    install(FILES ${_q3d_swig_support_files} DESTINATION .)
endif()

if(QUICK3D_SHARED AND WIN32 AND EXISTS "${QUICK3D_LIB_DIR}/quick3d.dll")
    install(FILES "${QUICK3D_LIB_DIR}/quick3d.dll" DESTINATION .)
endif()
