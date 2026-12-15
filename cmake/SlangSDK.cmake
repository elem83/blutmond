set(SLANG_VERSION "2026.23" CACHE STRING "Slang release pin")
set(SLANG_SDK_DIR "" CACHE PATH "Slang SDK to use instead of the pinned release")
set(SLANG_TARBALL "" CACHE FILEPATH "Slang release tarball to use instead of downloading it")
option(SLANG_OFFLINE "Never download the pinned Slang release" OFF)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
    set(_slang_arch x86_64)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
    set(_slang_arch aarch64)
else()
    message(FATAL_ERROR "No pinned Slang release for '${CMAKE_SYSTEM_PROCESSOR}': pass -DSLANG_SDK_DIR=<dir>")
endif()

if(CMAKE_SYSTEM_NAME STREQUAL "Darwin")
    set(_slang_os macos)
elseif(CMAKE_SYSTEM_NAME STREQUAL "Windows")
    set(_slang_os windows)
else()
    set(_slang_os linux)
endif()

set(_slang_sha256_2026.23_linux_x86_64 "04b9bb43ec35431dac1d2edf3579885cdc2275be10b5d4e5f9581274f9243331")
set(_slang_sha256_2026.23_linux_aarch64 "a1c0e8acaf3fe41eb3d4decec4148b7ed9192ee321e75b4bf505ac3af0233aea")
set(_slang_sha256_2026.23_macos_aarch64 "74cf600026e89e714540d07e200d59c9496be773b95fc39fe2495e8684216d88")
set(_slang_sha256_2026.23_macos_x86_64 "117c88cdaf397fe1971a9d34c7358fa5defb054de1e42017ad6f179d8a134291")
set(_slang_sha256_2026.23_windows_x86_64 "27c4cd0f28f93e08e83aa6d454a6fa31feaf4a68bc01fa975373baa295d9331b")
set(_slang_sha256_2026.23_windows_aarch64 "aa54115fb083f27cc745c50cf3a868fcd0a610010a0be258a812cd85ecd776be")
set(_slang_sha256 "${_slang_sha256_${SLANG_VERSION}_${_slang_os}_${_slang_arch}}")

set(_slang_asset "slang-${SLANG_VERSION}-${_slang_os}-${_slang_arch}.tar.gz")
set(_slang_url "https://github.com/shader-slang/slang/releases/download/v${SLANG_VERSION}/${_slang_asset}")
set(_slang_cache "${CMAKE_BINARY_DIR}/_tools/slang-${SLANG_VERSION}-${_slang_os}-${_slang_arch}")

set(_slang_pinned FALSE)
if(NOT SLANG_SDK_DIR AND EXISTS "${_slang_cache}/bin/slangc")
    set(SLANG_SDK_DIR "${_slang_cache}")
    set(_slang_pinned TRUE)
endif()

if(NOT SLANG_SDK_DIR)
    if(SLANG_OFFLINE)
        message(FATAL_ERROR "SLANG_OFFLINE=ON and no Slang ${SLANG_VERSION} SDK in ${_slang_cache}")
    endif()
    if(SLANG_TARBALL)
        set(_slang_archive "${SLANG_TARBALL}")
    else()
        set(_slang_archive "${CMAKE_BINARY_DIR}/_tools/${_slang_asset}")
        message(STATUS "Downloading Slang ${SLANG_VERSION} (${_slang_arch})")
        set(_slang_hash_arg "")
        if(_slang_sha256)
            set(_slang_hash_arg EXPECTED_HASH "SHA256=${_slang_sha256}")
        endif()
        file(DOWNLOAD "${_slang_url}" "${_slang_archive}"
             ${_slang_hash_arg}
             SHOW_PROGRESS
             STATUS _slang_dl
             TLS_VERIFY ON)
        list(GET _slang_dl 0 _slang_dl_code)
        if(NOT _slang_dl_code EQUAL 0)
            list(GET _slang_dl 1 _slang_dl_msg)
            message(FATAL_ERROR "Could not download ${_slang_url}: ${_slang_dl_msg}")
        endif()
    endif()
    file(MAKE_DIRECTORY "${_slang_cache}")
    file(ARCHIVE_EXTRACT INPUT "${_slang_archive}" DESTINATION "${_slang_cache}")
    set(SLANG_SDK_DIR "${_slang_cache}")
    set(_slang_pinned TRUE)
endif()

set(SLANGC "${SLANG_SDK_DIR}/bin/slangc" CACHE FILEPATH "slangc used to compile shaders" FORCE)
if(NOT EXISTS "${SLANGC}")
    message(FATAL_ERROR "No slangc in SLANG_SDK_DIR=${SLANG_SDK_DIR}")
endif()

execute_process(COMMAND "${SLANGC}" -v
                OUTPUT_VARIABLE _slang_ver
                ERROR_VARIABLE _slang_ver
                OUTPUT_STRIP_TRAILING_WHITESPACE
                ERROR_STRIP_TRAILING_WHITESPACE
                RESULT_VARIABLE _slang_rc)
if(NOT _slang_rc EQUAL 0)
    message(FATAL_ERROR "${SLANGC} -v failed (${_slang_rc}): ${_slang_ver}")
endif()

string(REGEX MATCH "[0-9]+\\.[0-9]+(\\.[0-9]+)?" _slang_ver_num "${_slang_ver}")
if(NOT "${_slang_ver_num}" STREQUAL "${SLANG_VERSION}")
    if(_slang_pinned)
        message(FATAL_ERROR "Cached slangc is ${_slang_ver_num}, expected ${SLANG_VERSION}: remove ${_slang_cache}")
    endif()
    message(WARNING "slangc ${_slang_ver_num} does not match the pin ${SLANG_VERSION}")
endif()
message(STATUS "Slang ${_slang_ver_num} (${SLANGC})")
