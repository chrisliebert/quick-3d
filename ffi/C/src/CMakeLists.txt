# Copyright (C) 2016-2026 Chris Liebert

cmake_minimum_required(VERSION 3.16)
project(quick3d_c_example LANGUAGES C)

option(QUICK3D_SHARED "Link against the quick3d shared library instead of the static library" OFF)
option(QUICK3D_SQLITE "Link extra dependencies required when quick3d is built with --features sqlite" OFF)

if(NOT DEFINED QUICK3D_INCLUDE_DIR OR QUICK3D_INCLUDE_DIR STREQUAL "")
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/quick3d.h")
        set(QUICK3D_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
    else()
        get_filename_component(QUICK3D_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
    endif()
endif()

if(NOT EXISTS "${QUICK3D_INCLUDE_DIR}/quick3d.h")
    message(FATAL_ERROR "quick3d.h not found in QUICK3D_INCLUDE_DIR=${QUICK3D_INCLUDE_DIR}")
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

add_executable(c_example example.c)
add_executable(c_test test.c)

foreach(_target IN ITEMS c_example c_test)
    target_include_directories(${_target} PRIVATE "${QUICK3D_INCLUDE_DIR}")
    target_link_directories(${_target} PRIVATE "${QUICK3D_LIB_DIR}")
    target_link_libraries(${_target} PRIVATE ${QUICK3D_LINK_LIBS})
    set_target_properties(${_target} PROPERTIES
        C_STANDARD 11
        C_STANDARD_REQUIRED ON
        C_EXTENSIONS OFF
        LINKER_LANGUAGE C
    )
    if(WIN32)
        target_compile_definitions(${_target} PRIVATE _CRT_SECURE_NO_WARNINGS)
    endif()
    if(MSVC)
        # Rust staticlib targets the dynamic release CRT (/defaultlib:msvcrt).
        set_property(TARGET ${_target} PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")
        target_compile_options(${_target} PRIVATE /W4)
    else()
        target_compile_options(${_target} PRIVATE -Wall -Wextra -Wstrict-prototypes)
    endif()
endforeach()

if(QUICK3D_SHARED AND WIN32 AND EXISTS "${QUICK3D_LIB_DIR}/quick3d.dll")
    foreach(_target IN ITEMS c_example c_test)
        add_custom_command(TARGET ${_target} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${QUICK3D_LIB_DIR}/quick3d.dll"
                "$<TARGET_FILE_DIR:${_target}>/quick3d.dll"
        )
    endforeach()
    install(FILES "${QUICK3D_LIB_DIR}/quick3d.dll" DESTINATION bin)
endif()

install(TARGETS c_example c_test RUNTIME DESTINATION bin)
