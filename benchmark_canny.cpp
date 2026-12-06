#include "canny_pipeline.h"

#include <omp.h>
#include <opencv2/opencv.hpp>

#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
constexpr int low = 40;
constexpr int high = 90;

void benchmark(const char *path, int threads, int trials, bool stages, bool ours_only)
{
    const cv::Mat gray = cv::imread(path, cv::IMREAD_GRAYSCALE);
    if (gray.empty())
        throw std::runtime_error(std::string("Cannot read ") + path);

    omp_set_num_threads(threads);
    cv::setNumThreads(threads);
    CannyWorkspace workspace(gray.size(), threads);

    const float coefficients[] = {0.25f, 0.5f, 0.25f};
    cv::Mat weights(1, 3, CV_32F);
    for (int i = 0; i < 3; ++i)
        weights.at<float>(0, i) = coefficients[i];

    cv::Mat blur, fx, fy, dx, dy, outputs[3];
    const char *names[] = {"ours", "opencv-matched", "opencv-canny"};
    using Clock = std::chrono::steady_clock;
    using Milliseconds = std::chrono::duration<double, std::milli>;
    CannyTimings times{};
    double matched_gradient = 0;
    auto run = [&](int method) {
        if (method == 0) {
            times = workspace.run(gray, low, high, outputs[0], stages);
            return times.total * 1000;
        }

        const auto start = Clock::now();
        if (method == 1) {
            cv::sepFilter2D(gray, blur, CV_32F, weights, weights, cv::Point(-1, -1),
                            0, cv::BORDER_REPLICATE);
            cv::Sobel(blur, fx, CV_32F, 1, 0, 3, 1, 0, cv::BORDER_REPLICATE);
            cv::Sobel(blur, fy, CV_32F, 0, 1, 3, 1, 0, cv::BORDER_REPLICATE);
            fx.convertTo(dx, CV_16S);
            fy.convertTo(dy, CV_16S);
            if (stages) matched_gradient = Milliseconds(Clock::now() - start).count();
            cv::Canny(dx, dy, outputs[1], low, high, false);
        } else {
            cv::Canny(gray, outputs[2], low, high, 3, false);
        }
        return Milliseconds(Clock::now() - start).count();
    };

    const int methods = ours_only ? 1 : 3;
    // Always run the matched oracle once, even for an ours-only sweep.
    for (int method = 0; method < (ours_only ? 2 : 3); ++method)
        run(method);

    for (int trial = 0; trial < trials; ++trial) {
        for (int offset = 0; offset < methods; ++offset) {
            const int method = (trial + offset) % methods;
            const double elapsed = run(method);
            std::cout << path << '\t' << gray.cols << '\t' << gray.rows << '\t'
                      << threads << '\t' << trial + 1 << '\t' << names[method]
                      << '\t' << elapsed;
            if (stages) {
                if (method == 0)
                    std::cout << '\t' << times.gradient * 1000 << '\t' << times.nonmax * 1000
                              << '\t' << times.hysteresis * 1000 << '\t' << times.output * 1000
                              << "\tNA";
                else if (method == 1)
                    std::cout << '\t' << matched_gradient << "\tNA\tNA\tNA\t"
                              << elapsed - matched_gradient;
                else
                    std::cout << "\tNA\tNA\tNA\tNA\tNA";
            }
            std::cout << '\n';
        }
    }

    cv::Mat differences;
    cv::compare(outputs[0], outputs[1], differences, cv::CMP_NE);
    std::cout.flush();
    const int mismatches = cv::countNonZero(differences);
    std::cerr << path << " threads=" << threads
              << " OpenCV thread setting=" << cv::getNumThreads()
              << " matched edge mismatches=" << mismatches << '\n';
    if (mismatches) throw std::runtime_error("Matched OpenCV validation failed");
}
} // namespace

int main(int argc, char **argv)
{
    if (argc < 4) {
        std::cerr << "Usage: benchmark_canny THREADS TRIALS [--stages] [--ours-only] IMAGE [IMAGE ...]\n";
        return 1;
    }

    try {
        const int threads = std::stoi(argv[1]);
        const int trials = std::stoi(argv[2]);
        if (threads < 1 || trials < 1)
            throw std::runtime_error("Threads and trials must both be positive");
        omp_set_dynamic(0);
        std::cerr << "OpenCV " << CV_VERSION << '\n';
        int first = 3;
        bool stages = false, ours_only = false;
        for (; first < argc; ++first) {
            const std::string arg(argv[first]);
            if (arg == "--stages") stages = true;
            else if (arg == "--ours-only") ours_only = true;
            else break;
        }
        if (first == argc) throw std::runtime_error("No images supplied");
        std::cout << "image\twidth\theight\tthreads\ttrial\timplementation\tms";
        if (stages)
            std::cout << "\tgradient_ms\tnonmax_ms\thysteresis_ms\toutput_ms\topencv_derivative_canny_ms";
        std::cout << '\n' << std::fixed << std::setprecision(6);
        for (int i = first; i < argc; ++i)
            benchmark(argv[i], threads, trials, stages, ours_only);
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
