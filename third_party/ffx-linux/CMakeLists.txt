cmake_minimum_required(VERSION 3.23)
project(ffx_linux LANGUAGES C CXX ASM)

option(FFX_LINUX_BUILD_FSR4 "Build native Linux FSR 4.1.2 Vulkan library via pinned fsr4up-vk" ON)

set(FFX_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/Kits/FidelityFX")
set(FFX_API_INCLUDE_DIR "${FFX_ROOT}/api/include")
set(FFX_UPSCALERS_INCLUDE_DIR "${FFX_ROOT}/upscalers/include")
set(FFX_SIGNEDBIN_DIR "${FFX_ROOT}/signedbin")

add_library(ffx_api_headers INTERFACE)
target_include_directories(ffx_api_headers INTERFACE
    "${FFX_API_INCLUDE_DIR}"
    "${FFX_UPSCALERS_INCLUDE_DIR}")

if(WIN32)
    add_library(ffx_upscaler_vk SHARED IMPORTED GLOBAL)
    set_target_properties(ffx_upscaler_vk PROPERTIES
        IMPORTED_LOCATION "${FFX_SIGNEDBIN_DIR}/amd_fidelityfx_upscaler_vk.dll"
        IMPORTED_IMPLIB "${FFX_SIGNEDBIN_DIR}/amd_fidelityfx_loader_vk.lib")
    target_link_libraries(ffx_upscaler_vk INTERFACE ffx_api_headers)
elseif(UNIX AND NOT APPLE AND FFX_LINUX_BUILD_FSR4)
    include(ExternalProject)
    set(_fsr4up_args
        "-DFSR4UP_AMD_DLL=${FFX_SIGNEDBIN_DIR}/amd_fidelityfx_upscaler_vk.dll"
        "-DFSR4UP_BUILD_HARNESS=OFF"
        "-DFSR4UP_BUILD_HARNESS_EXE=OFF"
        "-DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}"
        "-DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}")
    if(DEFINED VULKAN_HEADERS_DIR)
        list(APPEND _fsr4up_args "-DVULKAN_HEADERS_DIR=${VULKAN_HEADERS_DIR}")
    endif()
    ExternalProject_Add(fsr4up_vk_ep
        GIT_REPOSITORY https://github.com/auz466/fsr4up-vk.git
        GIT_TAG bef010431d775de1d07e1145d387798ecf84c47b
        CMAKE_ARGS ${_fsr4up_args}
        BUILD_BYPRODUCTS "<BINARY_DIR>/amd_fidelityfx_upscaler_vk.so"
        INSTALL_COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "<BINARY_DIR>/amd_fidelityfx_upscaler_vk.so"
            "${CMAKE_BINARY_DIR}/amd_fidelityfx_upscaler_vk.so"
    )
    add_custom_target(ffx_upscaler_vk ALL DEPENDS fsr4up_vk_ep)
endif()
