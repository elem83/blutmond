#include "core/platform_paths.hpp"

#if defined(__APPLE__)
#include <mach-o/dyld.h>
#elif defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <Windows.h>
#else
#include <limits.h>
#include <unistd.h>
#endif

#include <array>
#include <system_error>

auto executablePath() -> std::filesystem::path {
#if defined(__APPLE__)
    std::array<char, 4096> buf{};
    uint32_t size = static_cast<uint32_t>(buf.size());
    if (_NSGetExecutablePath(buf.data(), &size) != 0) {
        return {};
    }
    return std::filesystem::path(buf.data());
#elif defined(_WIN32)
    std::array<wchar_t, 4096> buf{};
    const DWORD len = GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
    if (len == 0 || len >= buf.size()) {
        return {};
    }
    return std::filesystem::path(buf.data());
#else
    std::array<char, 4096> buf{};
    const ssize_t len = ::readlink("/proc/self/exe", buf.data(), buf.size() - 1);
    if (len <= 0) {
        return {};
    }
    buf[static_cast<size_t>(len)] = '\0';
    return std::filesystem::path(buf.data());
#endif
}
