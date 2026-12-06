#include "canny_pipeline.h"
#include "gaussian_sobel/pipeline.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>

CannyWorkspace::CannyWorkspace(cv::Size size, int threads)
    : src_cols(size.width), src_rows(size.height),
      stride((src_cols + 32 + 1 + 31) / 32 * 32),
      pitch((src_cols + 63) / 64 + 2),
      bands(std::min(src_rows, std::max(1, threads))),
      dx(src_rows, stride, CV_16S), dy(src_rows, stride, CV_16S),
      scratch(3 * bands, stride, CV_16S),
      map(std::size_t(src_rows + 2) * pitch)
{
    for (const auto *m : {&dx, &dy, &scratch})
        if (reinterpret_cast<std::uintptr_t>(m->data) % 32 ||
            m->step1() != std::size_t(stride))
            throw std::runtime_error("Unexpected Canny buffer alignment or stride");
    pending.reserve(pitch);
}

CannyTimings CannyWorkspace::run(const cv::Mat &gray, int low_thresh, int high_thresh,
                                cv::Mat &result, bool stages)
{
    using Clock = std::chrono::steady_clock;
    using Seconds = std::chrono::duration<double>;
    if (gray.type() != CV_8UC1 || gray.cols != src_cols || gray.rows != src_rows)
        throw std::invalid_argument("Expected grayscale input matching workspace dimensions");
    if (low_thresh > high_thresh) std::swap(low_thresh, high_thresh);
    // All reachable L1 magnitudes fit in 0..2040.
    low_thresh = std::max(-1, std::min(2040, low_thresh));
    high_thresh = std::max(-1, std::min(2040, high_thresh));
    short *gx = dx.ptr<short>(), *gy = dy.ptr<short>();
    const auto start = Clock::now();
    gaussian_sobel_panels(gray.data, gray.step[0], src_cols, src_rows,
                          gx, stride, gy, stride);
    const auto gradients_done = stages ? Clock::now() : start;
    #pragma omp parallel for schedule(static) if(bands > 1)
    for (int b = 0; b < bands; ++b) {
        int top = int(std::int64_t(src_rows) * b / bands);
        int bottom = int(std::int64_t(src_rows) * (b + 1) / bands);
        nonmax(top, bottom, src_cols, src_rows, stride, gx, gy, map.data(),
               pitch, low_thresh, high_thresh, scratch.ptr<short>(3 * b));
    }
    const auto nonmax_done = stages ? Clock::now() : start;
    hysteresis(map.data(), pitch, src_rows, pending);
    const auto hysteresis_done = stages ? Clock::now() : start;
    result.create(src_rows, src_cols, CV_8UC1);
    #pragma omp parallel for schedule(static) if(bands > 1 && src_rows * std::size_t(src_cols) >= 65536)
    for (int y = 0; y < src_rows; ++y)
        unpack_edges(map.data() + std::size_t(y + 1) * pitch + 1,
                     src_cols, result.ptr<unsigned char>(y));
    const auto finish = Clock::now();
    return {Seconds(gradients_done-start).count(),
            Seconds(nonmax_done-gradients_done).count(),
            Seconds(hysteresis_done-nonmax_done).count(),
            stages ? Seconds(finish-hysteresis_done).count() : 0.,
            Seconds(finish-start).count()};
}
