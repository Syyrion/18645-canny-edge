#include "canny_pipeline.h"
#include <algorithm>
#include <omp.h>
#include <opencv2/opencv.hpp>
#include <iostream>

int main(int argc, char *argv[])
{
    if (argc < 5)
    {
        std::cerr << "Usage: canny <low_thresh> <high_thresh> <image-path> <output-path>\n";
        return 1;
    }

    int low_thresh, high_thresh;

    try
    {
        low_thresh = std::stoi(argv[1]);
    }
    catch (const std::exception &)
    {
        std::cerr << "invalid low threshold\n";
        return 1;
    }
    try
    {
        high_thresh = std::stoi(argv[2]);
    }
    catch (const std::exception &)
    {
        std::cerr << "invalid high threshold\n";
        return 1;
    }

    if (high_thresh < low_thresh)
        std::swap(low_thresh, high_thresh);

    cv::Mat image = cv::imread(argv[3], cv::IMREAD_COLOR);
    if (image.empty())
    {
        std::cerr << "Could not load image: " << argv[3] << '\n';
        return 1;
    }

    cv::Mat gray, result;
    cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    CannyWorkspace workspace(gray.size(), omp_get_max_threads());
    const CannyTimings times = workspace.run(gray, low_thresh, high_thresh, result);
    std::cerr << "gradient " << times.gradient << " nonmax " << times.nonmax
              << " hysteresis " << times.hysteresis << " output " << times.output << " total "
              << times.total << " seconds\n";
    return cv::imwrite(argv[4], result) ? 0 : 1;
}
