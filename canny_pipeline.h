#pragma once
#include "canny_stages.h"
#include <opencv2/core.hpp>

struct CannyTimings {
    double gradient, nonmax, hysteresis, output, total;
};

class CannyWorkspace {
public:
    explicit CannyWorkspace(cv::Size size, int threads);
    CannyTimings run(const cv::Mat &gray, int low_thresh, int high_thresh,
                     cv::Mat &result, bool stages = true);

private:
    const int src_cols, src_rows, stride, pitch, bands;
    cv::Mat dx, dy, scratch;
    std::vector<EdgeWord> map;
    std::vector<std::size_t> pending;
};
