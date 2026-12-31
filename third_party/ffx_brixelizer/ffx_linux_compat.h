#pragma once
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <locale>

#define sprintf_s snprintf
#define _countof(arr) (sizeof(arr) / sizeof((arr)[0]))
#define FFX_UNUSED(x) ((void)(x))

inline int strcpy_s(char* dst, size_t dstSize, const char* src) {
    if (!dst || dstSize == 0) return -1;
    std::strncpy(dst, src ? src : "", dstSize - 1);
    dst[dstSize - 1] = '\0';
    return 0;
}

template <size_t N>
inline int strcpy_s(char (&dst)[N], const char* src) {
    return strcpy_s(dst, N, src);
}

inline int wcscpy_s(wchar_t* dst, size_t dstSize, const wchar_t* src) {
    if (!dst || dstSize == 0) return -1;
    std::wcsncpy(dst, src ? src : L"", dstSize - 1);
    dst[dstSize - 1] = L'\0';
    return 0;
}

template <size_t N>
inline int wcscpy_s(wchar_t (&dst)[N], const wchar_t* src) {
    return wcscpy_s(dst, N, src);
}

inline int wcstombs_s(size_t* converted, char* dst, size_t dstSize, const wchar_t* src, size_t maxCount) {
    if (!dst || dstSize == 0) return -1;
    const size_t limit = maxCount < dstSize ? maxCount : dstSize - 1;
    const size_t n = std::wcstombs(dst, src ? src : L"", limit);
    if (n == static_cast<size_t>(-1)) {
        dst[0] = '\0';
        if (converted) *converted = 0;
        return -1;
    }
    dst[n < dstSize ? n : dstSize - 1] = '\0';
    if (converted) *converted = n + 1;
    return 0;
}
