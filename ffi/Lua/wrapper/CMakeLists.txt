# Copyright (C) 2016-2026 Chris Liebert

cmake_minimum_required(VERSION 3.16)
project(quick3d_lua_wrapper LANGUAGES C CXX)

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
    message(FATAL_ERROR "quick3d.i / quick3d.h not found in QUICK3D_INCLUDE_DIR=${QUICK3D_INCLUDE_DIR}")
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

find_package(Lua QUIET)
if(NOT LUA_FOUND)
    message(FATAL_ERROR
        "Lua development library not found. Install Lua/LuaJIT dev headers (or pass -DLUA_INCLUDE_DIR=... -DLUA_LIBRARIES=...) to build the native SWIG quick3dwrapper Lua module; LuaJIT FFI in ffi/Lua/quick3d.lua works directly with quick3d.h + the quick3d shared library without SWIG."
    )
endif()

find_package(SWIG QUIET)
if(NOT SWIG_FOUND)
    message(FATAL_ERROR
        "SWIG not found. Install SWIG (or pass -DSWIG_EXECUTABLE=...) to build the native quick3dwrapper Lua module."
    )
endif()

include(UseSWIG)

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

set(QUICK3D_LINK_LIBS "${QUICK3D_LIBRARY}" ${LUA_LIBRARIES})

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

set_property(SOURCE "${QUICK3D_INCLUDE_DIR}/quick3d.i" PROPERTY CPLUSPLUS OFF)
set(CMAKE_SWIG_FLAGS "-I${QUICK3D_INCLUDE_DIR}")

swig_add_library(quick3dwrapper
    TYPE MODULE
    LANGUAGE lua
    SOURCES "${QUICK3D_INCLUDE_DIR}/quick3d.i"
)

target_include_directories(quick3dwrapper PRIVATE
    "${QUICK3D_INCLUDE_DIR}"
    ${LUA_INCLUDE_DIR}
)
target_link_directories(quick3dwrapper PRIVATE "${QUICK3D_LIB_DIR}")
target_link_libraries(quick3dwrapper PRIVATE ${QUICK3D_LINK_LIBS})
set_target_properties(quick3dwrapper PROPERTIES
    LINKER_LANGUAGE CXX
    PREFIX ""
    CXX_STANDARD 14
    CXX_STANDARD_REQUIRED ON
)

if(MSVC)
    set_target_properties(quick3dwrapper PROPERTIES
        MSVC_RUNTIME_LIBRARY "MultiThreadedDLL"
    )
endif()

install(TARGETS quick3dwrapper
    LIBRARY DESTINATION "${CMAKE_INSTALL_PREFIX}"
    RUNTIME DESTINATION "${CMAKE_INSTALL_PREFIX}"
)
