#pragma once

#include <chrono>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace fs_slam {

// Monotonic sub-microsecond timer.
// Uses QueryPerformanceCounter on Windows (avoids coarse ~15.6 ms system tick on older MinGW libstdc++)
// and std::chrono::steady_clock on POSIX platforms.
class HighResTimer {
public:
    HighResTimer() {
#ifdef _WIN32
        LARGE_INTEGER freq;
        QueryPerformanceFrequency(&freq);
        inv_freq_us_ = 1e6 / static_cast<double>(freq.QuadPart);
#endif
        reset();
    }

    void reset() {
#ifdef _WIN32
        QueryPerformanceCounter(&start_);
#else
        start_ = std::chrono::steady_clock::now();
#endif
    }

    double elapsed_us() const {
#ifdef _WIN32
        LARGE_INTEGER now;
        QueryPerformanceCounter(&now);
        return static_cast<double>(now.QuadPart - start_.QuadPart) * inv_freq_us_;
#else
        const auto now = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::micro>(now - start_).count();
#endif
    }

private:
#ifdef _WIN32
    LARGE_INTEGER start_{};
    double inv_freq_us_ = 0.0;
#else
    std::chrono::steady_clock::time_point start_;
#endif
};

}  // namespace fs_slam
