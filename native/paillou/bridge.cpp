// C ABI for the Paillou axes exported by OpenCV contrib.
#include <opencv2/core.hpp>
#include <opencv2/ximgproc/paillou_filter.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <string>

#ifdef _WIN32
#define OCVDF_EXPORT extern "C" __declspec(dllexport)
#else
#define OCVDF_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {
thread_local char last_error[512];

void error(const char* message) noexcept
{
    std::snprintf(last_error, sizeof(last_error), "%s", message);
}
} // namespace

OCVDF_EXPORT int ocvdf_paillou_abi() noexcept { return 1; }

OCVDF_EXPORT const char* ocvdf_paillou_opencv_version() noexcept
{
    try {
        static const std::string version = cv::getVersionString();
        return version.c_str();
    } catch (...) {
        return nullptr;
    }
}

OCVDF_EXPORT const char* ocvdf_paillou_error() noexcept { return last_error; }

OCVDF_EXPORT int ocvdf_paillou_run(
    const float* pixels, float* dx, float* dy, int rows, int cols, int channels,
    double alpha, double omega
) noexcept
{
    if (!pixels || !dx || !dy || rows < 2 || cols < 2 ||
        static_cast<std::int64_t>(rows) * cols > 4194304 ||
        (channels != 1 && channels != 3) || !std::isfinite(alpha) ||
        !std::isfinite(omega) || omega <= 0 || alpha <= omega) {
        error("Invalid Paillou raster dimensions or parameters");
        return 0;
    }
    try {
        const int type = CV_MAKETYPE(CV_32F, channels);
        const cv::Mat source(rows, cols, type, const_cast<float*>(pixels));
        cv::Mat horizontal(rows, cols, type, dx);
        cv::Mat vertical(rows, cols, type, dy);
        cv::ximgproc::GradientPaillouX(source, horizontal, alpha, omega);
        cv::ximgproc::GradientPaillouY(source, vertical, alpha, omega);
        if (horizontal.ptr<float>() != dx || vertical.ptr<float>() != dy) {
            error("OpenCV changed the destination of the Paillou gradients");
            return 0;
        }
        return 1;
    } catch (const std::exception& exc) {
        error(exc.what());
    } catch (...) {
        error("Unknown native Paillou error");
    }
    return 0;
}
