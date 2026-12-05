#include "gaussian_sobel/pipeline.h"
#include "canny_stages.h"
#include <chrono>
#include <opencv2/opencv.hpp>
#include <iostream>

bool is_aligned_64(const void *ptr)
{
    return ptr != nullptr &&
           (reinterpret_cast<std::uintptr_t>(ptr) % 64) == 0;
}

int main(int argc, char *argv[])
{
    using Clock = std::chrono::steady_clock;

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

    cv::Mat gray;
    int src_rows = image.size[0];
    int src_cols = image.size[1];

    // setup
    cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);      // gray is CV_8U
    constexpr int left_pad = 32;
    const int pmap_step = (src_cols + left_pad + 1 + 31) / 32 * 32;
    cv::Mat dx(src_rows, pmap_step, CV_16S), dy(src_rows, pmap_step, CV_16S);
    cv::Mat pmap = cv::Mat::zeros(cv::Size(pmap_step, src_rows + 2), CV_8U); // +2 for borders

    // make sure opencv hasn't added any padding without our knowledge
    if (!dx.isContinuous())
    {
        std::cerr << "error: dx contains padding" << "\n";
        return 1;
    }
    if (!dy.isContinuous())
    {
        std::cerr << "error: dx contains padding" << "\n";
        return 1;
    }
    if (!pmap.isContinuous())
    {
        std::cerr << "error: pmap contains padding" << "\n";
        return 1;
    }

    // get pointers to matrix data
    short *dx_p = dx.ptr<short>(0);
    short *dy_p = dy.ptr<short>(0);
    uchar *pmap_p = pmap.ptr<uchar>(0);

    // check aligment
    if (!is_aligned_64(dx_p))
    {
        std::cerr << "error: dx is not aligned to 64b" << "\n";
        return 1;
    }
    if (!is_aligned_64(dy_p))
    {
        std::cerr << "error: dy is not aligned to 64b" << "\n";
        return 1;
    }
    if (!is_aligned_64(pmap_p))
    {
        std::cerr << "error: pmap is not aligned to 64b" << "\n";
        return 1;
    }

    std::cerr << "src_cols: " << src_cols << "\n";
    std::cerr << "src_rows: " << src_rows << "\n";
    std::cerr << "pmap_step: " << pmap_step << "\n";

    cv::Mat result;
    std::vector<uchar *> stack;
    stack.reserve((size_t)src_cols * src_rows / 8);

    uchar *pmap_origin = pmap_p + pmap_step + left_pad; // pixel (0,0): 1 zero row above, 32 zero cols left

    auto start = Clock::now();
    gaussian_sobel_panels(gray.data, gray.step[0], src_cols, src_rows,
                          dx_p, dx.step1(), dy_p, dy.step1());
    auto gradients_done = Clock::now();
    nonmax(0, src_rows, src_cols, src_rows, pmap_step, dx_p, dy_p, pmap_origin, low_thresh, high_thresh, stack);
    auto nonmax_done = Clock::now();
    hysteresis(pmap_origin, pmap_step, stack);
    auto hysteresis_done = Clock::now();
    cv::Mat roi(pmap, cv::Rect(left_pad, 1, src_cols, src_rows));
    cv::compare(roi, 2, result, cv::CMP_EQ);
    auto finish = Clock::now();
    using Seconds = std::chrono::duration<double>;
    std::cerr << "gradient " << Seconds(gradients_done-start).count()
              << " nonmax " << Seconds(nonmax_done-gradients_done).count()
              << " hysteresis " << Seconds(hysteresis_done-nonmax_done).count()
              << " total " << Seconds(finish-start).count() << " seconds\n";
    cv::imwrite(argv[4], result);

    return 0;
}
