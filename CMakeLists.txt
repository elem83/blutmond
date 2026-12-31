cmake_minimum_required(VERSION 3.28)
project(blutmond VERSION 0.1.0 LANGUAGES C CXX)
if(APPLE)
    enable_language(OBJC)
    enable_language(OBJCXX)
endif()

set(CMAKE_CXX_STANDARD 26)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_program(CCACHE_PROGRAM ccache)
if(CCACHE_PROGRAM)
    set(CMAKE_CXX_COMPILER_LAUNCHER "${CCACHE_PROGRAM}")
endif()

if(NOT APPLE)
    find_program(MOLD_PROGRAM mold)
endif()
if(MOLD_PROGRAM)
    include(CheckLinkerFlag)
    check_linker_flag(CXX "-fuse-ld=mold" HAS_MOLD)
    if(HAS_MOLD)
        add_link_options("-fuse-ld=mold")
    endif()
endif()

include(${CMAKE_CURRENT_LIST_DIR}/cmake/SlangSDK.cmake)

foreach(check LINT FORMAT IWYU CPPCHECK ASAN TSAN MSAN)
    set(BLUTMOND_${check} OFF CACHE BOOL "")
endforeach()

if(BLUTMOND_LINT)
    find_program(T clang-tidy)
    if(T)
        set(CMAKE_CXX_CLANG_TIDY "${T}" "--config-file=${CMAKE_CURRENT_SOURCE_DIR}/.clang-tidy")
    endif()
endif()

if(BLUTMOND_FORMAT)
    find_program(T clang-format)
    if(T)
        set(CMAKE_CXX_CLANG_FORMAT "${T}")
    endif()
endif()

if(BLUTMOND_IWYU)
    find_program(T include-what-you-use)
    if(T)
        set(CMAKE_CXX_INCLUDE_WHAT_YOU_USE "${T}")
    endif()
endif()

if(BLUTMOND_CPPCHECK)
    find_program(T cppcheck)
    if(T)
        set(CMAKE_CXX_CPPCHECK "${T}" "--enable=warning,performance,portability" "--inline-suppr")
    endif()
endif()

set(_sans "")
if(BLUTMOND_ASAN)
    list(APPEND _sans address)
endif()
if(BLUTMOND_TSAN)
    list(APPEND _sans thread)
endif()
if(BLUTMOND_MSAN)
    list(APPEND _sans memory)
endif()
if(BLUTMOND_ASAN)
    list(APPEND _sans undefined)
endif()
if(_sans)
    string(REPLACE ";" "," _san_list "${_sans}")
    add_compile_options(-fsanitize=${_san_list} -fno-omit-frame-pointer -g)
    add_link_options(-fsanitize=${_san_list})
endif()

function(blutmond_warnings target)
    target_compile_options(${target} PRIVATE
        $<$<COMPILE_LANG_AND_ID:CXX,Clang,GNU>:-Wall>
        $<$<COMPILE_LANG_AND_ID:CXX,Clang,GNU>:-Wextra>
        $<$<COMPILE_LANG_AND_ID:CXX,Clang,GNU>:-Wpedantic>
        $<$<COMPILE_LANG_AND_ID:CXX,Clang,GNU>:-Wshadow>
        $<$<COMPILE_LANG_AND_ID:CXX,Clang,GNU>:-Wconversion>
        $<$<COMPILE_LANG_AND_ID:CXX,Clang,GNU>:-Wsign-conversion>
        $<$<COMPILE_LANG_AND_ID:CXX,Clang,GNU>:-Wnull-dereference>
        $<$<COMPILE_LANG_AND_ID:CXX,Clang,GNU>:-Woverloaded-virtual>
        $<$<COMPILE_LANG_AND_ID:CXX,Clang,GNU>:-Wformat=2>
        # Vulkan create-infos are designated-initialised with only the interesting fields.
        $<$<COMPILE_LANG_AND_ID:CXX,Clang>:-Wno-missing-designated-field-initializers>
        $<$<COMPILE_LANG_AND_ID:CXX,GNU>:-Wno-missing-field-initializers>
    )
endfunction()

include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/CPM.cmake)
set(CPM_SOURCE_CACHE "$ENV{HOME}/.cache/CPM" CACHE PATH "")
set(VOLK_PULL_IN_VULKAN OFF CACHE BOOL "" FORCE)
set(CMAKE_DISABLE_FIND_PACKAGE_simdjson TRUE CACHE BOOL "" FORCE)

CPMAddPackage("gh:glfw/glfw#3.4")
CPMAddPackage("gh:KhronosGroup/Vulkan-Headers#v1.4.313")
CPMAddPackage("gh:zeux/volk#vulkan-sdk-1.4.313.0")
target_link_libraries(volk PUBLIC Vulkan::Headers)
CPMAddPackage("gh:GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator#v3.4.0")
CPMAddPackage("gh:jkuhlmann/cgltf#v1.13")
CPMAddPackage("gh:nothings/stb#6b5799bae8a1fe3792691ef4b72ae26434c3e799")
CPMAddPackage("gh:g-truc/glm#1.0.1")
CPMAddPackage("gh:zeux/meshoptimizer#v0.22")
CPMAddPackage(
    NAME ufbx
    GITHUB_REPOSITORY ufbx/ufbx
    GIT_TAG v0.25.0
    DOWNLOAD_ONLY YES)
add_library(ufbx STATIC ${ufbx_SOURCE_DIR}/ufbx.c)
set_target_properties(ufbx PROPERTIES POSITION_INDEPENDENT_CODE ON LINKER_LANGUAGE C)
target_include_directories(ufbx SYSTEM PUBLIC ${ufbx_SOURCE_DIR})
target_compile_options(ufbx PRIVATE $<$<COMPILE_LANG_AND_ID:C,Clang,AppleClang,GNU>:-w>)
# windows seems to not support 16-bit floats? when removing this, compilation fails with `error: undefined symbol: __extendhfsf2`
if(WIN32)
    add_compile_options("-U__FLT16_MAX__")
endif()
CPMAddPackage("gh:spnda/fastgltf#v1.0.1")
if(TARGET fastgltf_simdjson)
    target_compile_options(fastgltf_simdjson PRIVATE
        $<$<COMPILE_LANG_AND_ID:CXX,Clang,AppleClang,GNU>:-Wno-missing-declarations>
        $<$<COMPILE_LANG_AND_ID:CXX,Clang,AppleClang,GNU>:-Wno-undef>)
endif()
CPMAddPackage("gh:ocornut/imgui#v1.93.1-docking")
CPMAddPackage(
    NAME bc7enc_rdo
    GITHUB_REPOSITORY richgel999/bc7enc_rdo
    GIT_TAG b9438627eef73a1157e84201b6fa6eb2ffd6d9f0
    DOWNLOAD_ONLY YES)
set(BLUTMOND_BC7ENC_SOURCES
    ${bc7enc_rdo_SOURCE_DIR}/bc7enc.cpp
    ${bc7enc_rdo_SOURCE_DIR}/rgbcx.cpp)

set(BLUTMOND_GPU_BACKEND "auto" CACHE STRING "GPU backend: auto|vulkan|metal|dx12")
if(BLUTMOND_GPU_BACKEND STREQUAL "metal")
    set(_blutmond_backend metal)
elseif(BLUTMOND_GPU_BACKEND STREQUAL "dx12")
    if(NOT WIN32)
        message(FATAL_ERROR "BLUTMOND_GPU_BACKEND=dx12 requires Windows")
    endif()
    message(FATAL_ERROR "BLUTMOND_GPU_BACKEND=dx12 is not implemented yet (see docs/superpowers/plans/2026-12-14-pointer-free-backend.md Task 6)")
elseif(BLUTMOND_GPU_BACKEND STREQUAL "vulkan" OR BLUTMOND_GPU_BACKEND STREQUAL "auto")
    set(_blutmond_backend vulkan)
else()
    message(FATAL_ERROR "unknown BLUTMOND_GPU_BACKEND '${BLUTMOND_GPU_BACKEND}' (auto|vulkan|metal|dx12)")
endif()
if(_blutmond_backend STREQUAL "metal")
    if(NOT APPLE)
        message(FATAL_ERROR "BLUTMOND_GPU_BACKEND=metal requires macOS")
    endif()
    enable_language(OBJCXX)
    set(_imgui_backend_src ${imgui_SOURCE_DIR}/backends/imgui_impl_metal.mm)
else()
    set(_imgui_backend_src ${imgui_SOURCE_DIR}/backends/imgui_impl_vulkan.cpp)
endif()

add_library(imgui STATIC
    ${imgui_SOURCE_DIR}/imgui.cpp
    ${imgui_SOURCE_DIR}/imgui_draw.cpp
    ${imgui_SOURCE_DIR}/imgui_tables.cpp
    ${imgui_SOURCE_DIR}/imgui_widgets.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp
    ${_imgui_backend_src}
)
target_include_directories(imgui SYSTEM PUBLIC
    ${imgui_SOURCE_DIR} ${imgui_SOURCE_DIR}/backends)
if(_blutmond_backend STREQUAL "metal")
    find_library(_metal_framework Metal REQUIRED)
    target_link_libraries(imgui PUBLIC glfw ${_metal_framework})
else()
    target_compile_definitions(imgui PUBLIC
        VK_NO_PROTOTYPES IMGUI_IMPL_VULKAN_NO_PROTOTYPES)
    target_link_libraries(imgui PUBLIC glfw volk::volk)
endif()

function(blutmond_pch target)
    if(_blutmond_backend STREQUAL "metal")
        target_precompile_headers(${target} PRIVATE
            <glm/glm.hpp>
            <vector> <iterator> <string_view> <string> <memory>)
    else()
        target_precompile_headers(${target} PRIVATE
            <volk.h> <vk_mem_alloc.h> <glm/glm.hpp>
            <vector> <iterator> <string_view> <string> <memory>)
    endif()
endfunction()

# core: shader-shared data layouts and CPU scene data, no Vulkan.
file(GLOB_RECURSE BLUTMOND_CORE_SOURCES CONFIGURE_DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/src/shared/*.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/core/*.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/gfx/api/*.cpp)
add_library(blutmond_core STATIC ${BLUTMOND_CORE_SOURCES})
blutmond_warnings(blutmond_core)
target_include_directories(blutmond_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(blutmond_core PUBLIC glm::glm)
target_precompile_headers(blutmond_core PRIVATE
    <glm/glm.hpp> <vector> <string_view> <string> <memory>)
target_compile_definitions(blutmond_core PUBLIC
    $<$<CONFIG:Debug>:BLUTMOND_VALIDATION=1>
    VMA_STATIC_VULKAN_FUNCTIONS=0
    VMA_DYNAMIC_VULKAN_FUNCTIONS=0
    SLANGC_EXE="${SLANGC}"
    SHADER_SRC_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders")

# gfx: Vulkan device context, resources, swapchain, bindless and pipelines.
file(GLOB BLUTMOND_GFX_SOURCES CONFIGURE_DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/src/gfx/*.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/gfx/backend/${_blutmond_backend}/*.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/gfx/backend/${_blutmond_backend}/*.mm)
list(FILTER BLUTMOND_GFX_SOURCES EXCLUDE REGEX "/(graph|graph_exec)\\.(cpp|mm)$")
add_library(blutmond_gfx STATIC ${BLUTMOND_GFX_SOURCES})
blutmond_warnings(blutmond_gfx)
blutmond_pch(blutmond_gfx)
target_include_directories(blutmond_gfx SYSTEM PUBLIC ${stb_SOURCE_DIR})
if(_blutmond_backend STREQUAL "metal")
    find_library(_quartzcore_framework QuartzCore REQUIRED)
    target_include_directories(blutmond_gfx PRIVATE ${CMAKE_BINARY_DIR}/shaders)
    target_link_libraries(blutmond_gfx PUBLIC
        blutmond_core glfw volk::volk GPUOpen::VulkanMemoryAllocator ${_metal_framework} ${_quartzcore_framework})
    target_compile_definitions(blutmond_gfx PUBLIC BLUTMOND_BACKEND_METAL=1)
else()
    target_link_libraries(blutmond_gfx PUBLIC
        blutmond_core glfw volk::volk GPUOpen::VulkanMemoryAllocator)
    target_compile_definitions(blutmond_gfx PUBLIC BLUTMOND_BACKEND_VULKAN=1)
endif()

set(_graph_exec_ext cpp)
if(_blutmond_backend STREQUAL "metal")
    set(_graph_exec_ext mm)
endif()
add_library(blutmond_rendergraph STATIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src/gfx/graph.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/gfx/backend/${_blutmond_backend}/graph_exec.${_graph_exec_ext})
blutmond_warnings(blutmond_rendergraph)
blutmond_pch(blutmond_rendergraph)
target_link_libraries(blutmond_rendergraph PUBLIC blutmond_gfx)

# renderer: all render passes. It knows the graphs and GPU resources, not the scene loader.
file(GLOB BLUTMOND_RENDERER_SOURCES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/render/*.cpp)
add_library(blutmond_renderer STATIC ${BLUTMOND_RENDERER_SOURCES})
blutmond_warnings(blutmond_renderer)
blutmond_pch(blutmond_renderer)
target_link_libraries(blutmond_renderer PUBLIC blutmond_rendergraph blutmond_core ${CMAKE_DL_LIBS})
set(BLUTMOND_FFX_DIR "" CACHE PATH "")
if(BLUTMOND_FFX_DIR AND NOT EXISTS "${BLUTMOND_FFX_DIR}/Kits/FidelityFX/api/include/ffx_api.h")
    unset(BLUTMOND_FFX_DIR CACHE)
endif()
if(NOT BLUTMOND_FFX_DIR AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ffx-linux/Kits/FidelityFX/api/include/ffx_api.h")
    set(BLUTMOND_FFX_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ffx-linux" CACHE PATH "" FORCE)
endif()
if(BLUTMOND_FFX_DIR AND EXISTS "${BLUTMOND_FFX_DIR}/Kits/FidelityFX/api/include/ffx_api.h")
    target_include_directories(blutmond_renderer SYSTEM PRIVATE
        ${BLUTMOND_FFX_DIR}/Kits/FidelityFX/api/include
        ${BLUTMOND_FFX_DIR}/Kits/FidelityFX/upscalers/include)
    target_compile_definitions(blutmond_renderer PRIVATE BLUTMOND_HAS_FFX_API=1)
    if(UNIX AND NOT APPLE AND EXISTS "${BLUTMOND_FFX_DIR}/CMakeLists.txt")
        if(DEFINED Vulkan-Headers_SOURCE_DIR)
            set(VULKAN_HEADERS_DIR "${Vulkan-Headers_SOURCE_DIR}/include")
        endif()
        add_subdirectory("${BLUTMOND_FFX_DIR}" "${CMAKE_BINARY_DIR}/ffx_linux")
    endif()
endif()

set(FFX_BRIX_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ffx_brixelizer")
set(FFX_BRIX_BLOBS_DIR "${CMAKE_BINARY_DIR}/ffx_brixelizer_blobs")
set(FFX_BRIX_STAMP "${FFX_BRIX_BLOBS_DIR}/.stamp")
if(EXISTS "${FFX_BRIX_DIR}/src/components/brixelizer/ffx_brixelizer.cpp")
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    add_custom_command(
        OUTPUT "${FFX_BRIX_STAMP}"
        COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/scripts/gen_ffx_brixelizer_blobs.py"
                --ffx-root "${FFX_BRIX_DIR}"
                --out-dir "${FFX_BRIX_BLOBS_DIR}"
                --slangc "${SLANGC}"
        COMMAND ${CMAKE_COMMAND} -E touch "${FFX_BRIX_STAMP}"
        VERBATIM)
    add_custom_target(ffx_brixelizer_blobs DEPENDS "${FFX_BRIX_STAMP}")
    add_library(ffx_brixelizer STATIC
        "${FFX_BRIX_DIR}/src/shared/ffx_assert.cpp"
        "${FFX_BRIX_DIR}/src/shared/ffx_message.cpp"
        "${FFX_BRIX_DIR}/src/shared/ffx_breadcrumbs_list.cpp"
        "${FFX_BRIX_DIR}/src/shared/ffx_object_management.cpp"
        "${FFX_BRIX_DIR}/src/backends/shared/ffx_shader_blobs.cpp"
        "${FFX_BRIX_DIR}/src/backends/shared/blob_accessors/ffx_brixelizer_shaderblobs.cpp"
        "${FFX_BRIX_DIR}/src/backends/vk/ffx_vk.cpp"
        "${FFX_BRIX_DIR}/src/components/brixelizer/ffx_brixelizer.cpp"
        "${FFX_BRIX_DIR}/src/components/brixelizer/ffx_brixelizer_raw.cpp")
    add_dependencies(ffx_brixelizer ffx_brixelizer_blobs)
    set_target_properties(ffx_brixelizer PROPERTIES CXX_STANDARD 17)
    target_compile_definitions(ffx_brixelizer PUBLIC FFX_BRIXELIZER=1 PRIVATE FFX_CPU=1 FFX_GCC=1)
    if(UNIX)
        target_compile_options(ffx_brixelizer PRIVATE -w -Wno-c++11-narrowing "SHELL:-include ${FFX_BRIX_DIR}/ffx_linux_compat.h")
    else()
        target_compile_options(ffx_brixelizer PRIVATE -w)
    endif()
    target_include_directories(ffx_brixelizer SYSTEM PUBLIC
        "${FFX_BRIX_DIR}/include"
        PRIVATE
        "${FFX_BRIX_DIR}/src/components"
        "${FFX_BRIX_DIR}/src/shared"
        "${FFX_BRIX_DIR}/src/backends/shared"
        "${FFX_BRIX_BLOBS_DIR}")
    target_link_libraries(ffx_brixelizer PUBLIC Vulkan::Headers PRIVATE volk::volk)
    target_link_libraries(blutmond_renderer PUBLIC ffx_brixelizer)
    target_compile_definitions(blutmond_renderer PRIVATE BLUTMOND_HAS_BRIXELIZER=1)
endif()

add_library(blutmond_runtime INTERFACE)
target_link_libraries(blutmond_runtime INTERFACE blutmond_scene blutmond_renderer)

file(GLOB BLUTMOND_FRAME_SOURCES CONFIGURE_DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/src/frame/*.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/frame/passes/*.cpp)
add_library(blutmond_frames STATIC ${BLUTMOND_FRAME_SOURCES})
blutmond_warnings(blutmond_frames)
target_link_libraries(blutmond_frames PUBLIC blutmond_rendergraph blutmond_runtime)

add_library(blutmond_scene_cpu STATIC
    src/scene/runtime/runtime_core.cpp
    src/scene/runtime/arena_core.cpp)
blutmond_warnings(blutmond_scene_cpu)
target_include_directories(blutmond_scene_cpu PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(blutmond_scene_cpu PUBLIC blutmond_core)

# scene: CPU/GPU scene loading, the scene collection and its ray tracing / lights data.
file(GLOB BLUTMOND_SCENE_SOURCES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/scene/*.cpp)
add_library(blutmond_scene STATIC ${BLUTMOND_SCENE_SOURCES} ${BLUTMOND_BC7ENC_SOURCES})
blutmond_warnings(blutmond_scene)
blutmond_pch(blutmond_scene)
set_source_files_properties(${BLUTMOND_BC7ENC_SOURCES} PROPERTIES COMPILE_OPTIONS "-w")
target_include_directories(blutmond_scene SYSTEM PUBLIC
    ${cgltf_SOURCE_DIR} ${stb_SOURCE_DIR} ${bc7enc_rdo_SOURCE_DIR})
target_link_libraries(blutmond_scene PUBLIC
    blutmond_renderer meshoptimizer fastgltf blutmond_scene_cpu ufbx)

add_library(blutmond_lib STATIC
    src/blutmond.cpp
    src/device.cpp
    src/renderer.cpp
    src/settings.cpp
    src/ui/theme.cpp
    src/view.cpp)
blutmond_warnings(blutmond_lib)
blutmond_pch(blutmond_lib)
target_include_directories(blutmond_lib SYSTEM PRIVATE ${stb_SOURCE_DIR})
target_link_libraries(blutmond_lib PUBLIC blutmond_scene blutmond_frames imgui)

option(BLUTMOND_BUILD_APP "Build the standalone blutmond executable" ${PROJECT_IS_TOP_LEVEL})
if(BLUTMOND_BUILD_APP)
    # app: the CLI, the frame loop and the diagnostics of the standalone binary.
    set(_host_device_src "")
    if(_blutmond_backend STREQUAL "vulkan")
        set(_host_device_src src/gfx/backend/vulkan/host_device.cpp)
    endif()
    add_executable(blutmond
        src/main.cpp
        src/app.cpp
        src/app_flicker.cpp
        ${_host_device_src})
    blutmond_warnings(blutmond)
    target_include_directories(blutmond SYSTEM PRIVATE ${stb_SOURCE_DIR})
    target_link_libraries(blutmond PRIVATE blutmond_lib)
endif()

file(GLOB BLUTMOND_SHADER_SOURCES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.slang)
file(GLOB_RECURSE BLUTMOND_SHADER_INCLUDES CONFIGURE_DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/common/*.slang ${CMAKE_CURRENT_SOURCE_DIR}/src/shared/*.inl
    ${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_layout.py)
# SPIR-V Tools are optional: they only check shaders at build time.
foreach(tool spirv-val spirv-dis)
    string(TOUPPER ${tool} var)
    string(REPLACE "-" "_" var ${var})
    find_program(${var} ${tool})
endforeach()
if(NOT SPIRV_VAL OR NOT SPIRV_DIS)
    message(WARNING "SPIR-V Tools not found: shader validation and the C++/Slang layout check are disabled. "
                    "Install them to reenable.")
endif()

# SPIRV-Tools v2025.4 (#6313); distro packages lag (Fedora 42/43 ship 2025.3). 
set(BLUTMOND_SPIRV_VAL_MIN "2025.4")
set(BLUTMOND_SPIRV_VAL_OK OFF)
if(SPIRV_VAL)
    execute_process(COMMAND ${SPIRV_VAL} --version
                    OUTPUT_VARIABLE _spirv_val_ver
                    ERROR_VARIABLE _spirv_val_ver
                    RESULT_VARIABLE _spirv_val_rc)
    string(REGEX MATCH "SPIRV-Tools v([0-9]+)\\.([0-9]+)" _m "${_spirv_val_ver}")
    set(_spirv_val_major "${CMAKE_MATCH_1}")
    set(_spirv_val_minor "${CMAKE_MATCH_2}")
    if(NOT _spirv_val_rc EQUAL 0 OR NOT _spirv_val_major)
        message(WARNING "Could not read the ${SPIRV_VAL} version: validating shaders is disabled.")
    elseif(_spirv_val_major LESS 2025 OR (_spirv_val_major EQUAL 2025 AND _spirv_val_minor LESS 4))
        message(WARNING "spirv-val v${_spirv_val_major}.${_spirv_val_minor} is older than "
                        "v${BLUTMOND_SPIRV_VAL_MIN}: validating shaders is disabled. That version reports "
                        "VUID-PrimitiveTriangleIndicesEXT-PrimitiveTriangleIndicesEXT-07054 for valid mesh shader "
                        "modules that also contain fragment entry points (fixed in SPIRV-Tools v2025.4). Upgrade "
                        "SPIR-V Tools to re-enable validation.")
    else()
        set(BLUTMOND_SPIRV_VAL_OK ON)
        message(STATUS "spirv-val v${_spirv_val_major}.${_spirv_val_minor} (${SPIRV_VAL})")
    endif()
endif()

find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(BLUTMOND_SHADER_SPVS "")
foreach(src ${BLUTMOND_SHADER_SOURCES})
    get_filename_component(name ${src} NAME_WE)
    set(spv ${CMAKE_BINARY_DIR}/shaders/${name}.spv)
    set(spirv_val_cmd "")
    if(BLUTMOND_SPIRV_VAL_OK)
        set(spirv_val_cmd COMMAND ${SPIRV_VAL} --target-env vulkan1.3 --scalar-block-layout ${spv})
    endif()
    set(layout_check_cmd "")
    if(name STREQUAL "layout_check" AND SPIRV_DIS)
        set(layout_check_cmd COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_layout.py ${SPIRV_DIS} ${spv} ${CMAKE_CURRENT_SOURCE_DIR}/src/shared)
    endif()
    add_custom_command(
        OUTPUT ${spv}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/shaders
        COMMAND ${SLANGC} ${src} -target spirv -profile spirv_1_6
                -capability spvMeshShadingEXT -capability spvRayQueryKHR -capability spvInt64Atomics
                -fvk-use-entrypoint-name -fvk-use-scalar-layout -O2 -I ${CMAKE_CURRENT_SOURCE_DIR}/shaders -o ${spv}
        ${spirv_val_cmd}
        ${layout_check_cmd}
        DEPENDS ${src} ${BLUTMOND_SHADER_INCLUDES}
        COMMENT "slangc ${name}.slang"
        VERBATIM)
    list(APPEND BLUTMOND_SHADER_SPVS ${spv})
endforeach()

# Raster fallbacks. Shaders that contain ray query code also build without it (BLUTMOND_RASTER), so the pipelines can
# be created on GPUs without VK_KHR_ray_query (the loader picks these when the feature is absent).
set(BLUTMOND_RAY_TRACING_SHADERS shade_opaque reflection forward_glass volumetric_inject)
foreach(name ${BLUTMOND_RAY_TRACING_SHADERS})
    set(src ${CMAKE_CURRENT_SOURCE_DIR}/shaders/${name}.slang)
    set(spv ${CMAKE_BINARY_DIR}/shaders/${name}.raster.spv)
    set(spirv_val_cmd "")
    if(BLUTMOND_SPIRV_VAL_OK)
        set(spirv_val_cmd COMMAND ${SPIRV_VAL} --target-env vulkan1.3 --scalar-block-layout ${spv})
    endif()
    add_custom_command(
        OUTPUT ${spv}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/shaders
        COMMAND ${SLANGC} ${src} -target spirv -profile spirv_1_6
                -capability spvMeshShadingEXT -capability spvInt64Atomics -DBLUTMOND_RASTER=1
                -fvk-use-entrypoint-name -fvk-use-scalar-layout -O2 -I ${CMAKE_CURRENT_SOURCE_DIR}/shaders -o ${spv}
        ${spirv_val_cmd}
        DEPENDS ${src} ${BLUTMOND_SHADER_INCLUDES}
        COMMENT "slangc ${name}.slang (raster variant)"
        VERBATIM)
    list(APPEND BLUTMOND_SHADER_SPVS ${spv})
endforeach()
# The visibility buffer normally draws meshlets with a mesh shader; this variant is a plain vertex/fragment pipeline.
set(spirv_val_cmd_draw "")
if(BLUTMOND_SPIRV_VAL_OK)
    set(spirv_val_cmd_draw COMMAND ${SPIRV_VAL} --target-env vulkan1.3 --scalar-block-layout
            ${CMAKE_BINARY_DIR}/shaders/draw_visbuffer_raster.spv)
endif()
add_custom_command(
    OUTPUT ${CMAKE_BINARY_DIR}/shaders/draw_visbuffer_raster.spv
    COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/shaders
    COMMAND ${SLANGC} ${CMAKE_CURRENT_SOURCE_DIR}/shaders/draw_visbuffer.slang -target spirv -profile spirv_1_6
            -capability spvInt64Atomics -DBLUTMOND_RASTER=1
            -fvk-use-entrypoint-name -fvk-use-scalar-layout -O2 -I ${CMAKE_CURRENT_SOURCE_DIR}/shaders
            -o ${CMAKE_BINARY_DIR}/shaders/draw_visbuffer_raster.spv
    ${spirv_val_cmd_draw}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/shaders/draw_visbuffer.slang ${BLUTMOND_SHADER_INCLUDES}
    COMMENT "slangc draw_visbuffer.slang (raster variant)"
    VERBATIM)
list(APPEND BLUTMOND_SHADER_SPVS ${CMAKE_BINARY_DIR}/shaders/draw_visbuffer_raster.spv)
set(spirv_val_cmd_depth "")
if(BLUTMOND_SPIRV_VAL_OK)
    set(spirv_val_cmd_depth COMMAND ${SPIRV_VAL} --target-env vulkan1.3 --scalar-block-layout
            ${CMAKE_BINARY_DIR}/shaders/draw_shadow_depth_raster.spv)
endif()
add_custom_command(
    OUTPUT ${CMAKE_BINARY_DIR}/shaders/draw_shadow_depth_raster.spv
    COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/shaders
    COMMAND ${SLANGC} ${CMAKE_CURRENT_SOURCE_DIR}/shaders/draw_shadow_depth.slang -target spirv -profile spirv_1_6
            -capability spvInt64Atomics -DBLUTMOND_RASTER=1
            -fvk-use-entrypoint-name -fvk-use-scalar-layout -O2 -I ${CMAKE_CURRENT_SOURCE_DIR}/shaders
            -o ${CMAKE_BINARY_DIR}/shaders/draw_shadow_depth_raster.spv
    ${spirv_val_cmd_depth}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/shaders/draw_shadow_depth.slang ${BLUTMOND_SHADER_INCLUDES}
    COMMENT "slangc draw_shadow_depth.slang (raster variant)"
    VERBATIM)
list(APPEND BLUTMOND_SHADER_SPVS ${CMAKE_BINARY_DIR}/shaders/draw_shadow_depth_raster.spv)

if(_blutmond_backend STREQUAL "metal")
    find_program(SPIRV_CROSS_EXECUTABLE spirv-cross REQUIRED HINTS /opt/homebrew/bin /usr/local/bin)
    find_program(XCRUN_EXECUTABLE xcrun REQUIRED)
    set(_metal_stamps "")
    foreach(spv IN LISTS BLUTMOND_SHADER_SPVS)
        get_filename_component(_stem ${spv} NAME)
        string(REGEX REPLACE "\\.spv$" "" _stem ${_stem})
        set(_stamp ${CMAKE_BINARY_DIR}/shaders/${_stem}.metal.stamp)
        add_custom_command(
            OUTPUT ${_stamp}
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/scripts/metal_shaders.py
                    --spv ${spv} --outdir ${CMAKE_BINARY_DIR}/shaders
                    --spirv-cross ${SPIRV_CROSS_EXECUTABLE} --xcrun ${XCRUN_EXECUTABLE}
            COMMAND ${CMAKE_COMMAND} -E touch ${_stamp}
            DEPENDS ${spv} ${CMAKE_CURRENT_SOURCE_DIR}/scripts/metal_shaders.py
            COMMENT "spirv-cross(metal) ${_stem}"
            VERBATIM)
        list(APPEND _metal_stamps ${_stamp})
    endforeach()
    add_custom_command(
        OUTPUT ${CMAKE_BINARY_DIR}/shaders/metal_layouts.hpp
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/scripts/metal_layout.py
                --shaders-dir ${CMAKE_BINARY_DIR}/shaders
                --shader-src ${CMAKE_CURRENT_SOURCE_DIR}/shaders
                --output ${CMAKE_BINARY_DIR}/shaders/metal_layouts.hpp
        DEPENDS ${_metal_stamps} ${CMAKE_CURRENT_SOURCE_DIR}/scripts/metal_layout.py
        COMMENT "metal_layouts.hpp"
        VERBATIM)
    add_custom_target(blutmond_metal_shaders DEPENDS ${CMAKE_BINARY_DIR}/shaders/metal_layouts.hpp)
    add_dependencies(blutmond_gfx blutmond_metal_shaders)
endif()
add_custom_target(blutmond_shaders DEPENDS ${BLUTMOND_SHADER_SPVS})
if(BLUTMOND_BUILD_APP)
    add_dependencies(blutmond blutmond_shaders)
endif()


find_program(CARGO_EXECUTABLE cargo)
if(CARGO_EXECUTABLE)
    file(GLOB_RECURSE BLUTMOND_SHADERC_SOURCES CONFIGURE_DEPENDS
        ${CMAKE_CURRENT_SOURCE_DIR}/tools/shaderc/src/*.rs)
    set(BLUTMOND_SHADERC_MANIFEST ${CMAKE_CURRENT_SOURCE_DIR}/tools/shaderc/Cargo.toml)
    set(BLUTMOND_SHADERC_BIN ${CMAKE_BINARY_DIR}/shaderc/shaderc)
    add_custom_command(
        OUTPUT ${BLUTMOND_SHADERC_BIN}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/shaderc
        COMMAND ${CMAKE_COMMAND} -E env CARGO_TARGET_DIR=${CMAKE_BINARY_DIR}/shaderc-target
                ${CARGO_EXECUTABLE} build --release --manifest-path ${BLUTMOND_SHADERC_MANIFEST}
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                ${CMAKE_BINARY_DIR}/shaderc-target/release/shaderc ${BLUTMOND_SHADERC_BIN}
        DEPENDS ${BLUTMOND_SHADERC_SOURCES} ${BLUTMOND_SHADERC_MANIFEST}
        COMMENT "cargo build shaderc"
        VERBATIM)
    add_custom_target(blutmond_shaderc ALL DEPENDS ${BLUTMOND_SHADERC_BIN})
    target_compile_definitions(blutmond_renderer PRIVATE BLUTMOND_SHADERC_EXE="${BLUTMOND_SHADERC_BIN}")
else()
    message(WARNING "cargo not found: tools/shaderc is not built (install Rust to build the shader tools)")
endif()
