// C ABI for immutable CPU pyramids owned by the tracker.
#include <opencv2/core.hpp>
#include <opencv2/video/tracking.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <memory>
#include <string>
#include <vector>

#ifdef _WIN32
#define OCVDF_EXPORT extern "C" __declspec(dllexport)
#else
#define OCVDF_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {
struct Pyramid {
    cv::Size size;
    int window;
    int level;
    std::vector<cv::Mat> levels;
};

thread_local char last_error[512];

void error(const char* message) noexcept
{
    std::snprintf(last_error, sizeof(last_error), "%s", message);
}
} // namespace

OCVDF_EXPORT int ocvdf_lk_abi() noexcept { return 1; }

OCVDF_EXPORT const char* ocvdf_lk_opencv_version() noexcept
{
    try {
        static const std::string version = cv::getVersionString();
        return version.c_str();
    } catch (...) {
        return nullptr;
    }
}

OCVDF_EXPORT const char* ocvdf_lk_error() noexcept { return last_error; }

OCVDF_EXPORT Pyramid* ocvdf_lk_build(
    const std::uint8_t* pixels, int rows, int cols, int window, int level
) noexcept
{
    if (!pixels || rows < 1 || cols < 1 || window < 3 || window > 255 || level < 0 || level > 8) {
        error("Invalid pyramid dimensions, window or level");
        return nullptr;
    }
    try {
        auto result = std::make_unique<Pyramid>();
        result->size = cv::Size(cols, rows);
        result->window = window;
        const cv::Mat image(rows, cols, CV_8UC1, const_cast<std::uint8_t*>(pixels));
        result->level = cv::buildOpticalFlowPyramid(
            image, result->levels, cv::Size(window, window), level, true,
            cv::BORDER_REFLECT_101, cv::BORDER_CONSTANT, false
        );
        return result.release();
    } catch (const std::exception& exc) {
        error(exc.what());
    } catch (...) {
        error("Unknown pyramid construction error");
    }
    return nullptr;
}

OCVDF_EXPORT void ocvdf_lk_release(Pyramid* pyramid) noexcept { delete pyramid; }

OCVDF_EXPORT int ocvdf_lk_track(
    const Pyramid* previous, const Pyramid* current, const float* points, int count,
    float* result, std::uint8_t* status, float* errors, int iterations,
    double epsilon, double min_eigenvalue, int flags
) noexcept
{
    if (!previous || !current || previous->size != current->size ||
        previous->window != current->window || previous->level != current->level ||
        !points || count < 1 || count > 5000 || !result || !status || !errors ||
        iterations < 1 || iterations > 1000 || !std::isfinite(epsilon) || epsilon <= 0 ||
        !std::isfinite(min_eigenvalue) || min_eigenvalue < 0 ||
        (flags != 0 && flags != cv::OPTFLOW_LK_GET_MIN_EIGENVALS)) {
        error("Incompatible pyramids or invalid tracking options");
        return 0;
    }
    try {
        const cv::Mat input(count, 1, CV_32FC2, const_cast<float*>(points));
        cv::Mat found(count, 1, CV_32FC2, result);
        cv::Mat valid(count, 1, CV_8UC1, status);
        cv::Mat residual(count, 1, CV_32FC1, errors);
        const cv::TermCriteria criteria(
            cv::TermCriteria::COUNT | cv::TermCriteria::EPS, iterations, epsilon
        );
        const cv::Size window(previous->window, previous->window);
        cv::calcOpticalFlowPyrLK(
            previous->levels, current->levels, input, found, valid, residual, window,
            previous->level, criteria, flags, min_eigenvalue
        );
        return 1;
    } catch (const std::exception& exc) {
        error(exc.what());
    } catch (...) {
        error("Unknown pyramid tracking error");
    }
    return 0;
}
