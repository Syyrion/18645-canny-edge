#include <opencv2/opencv.hpp>

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <sys/wait.h>
#include <unistd.h>

namespace {
constexpr int low_threshold = 40;
constexpr int high_threshold = 90;

cv::Mat reference_edges(const cv::Mat &image)
{
    cv::Mat weights(1, 3, CV_32F);
    weights.at<float>(0, 0) = 0.25f;
    weights.at<float>(0, 1) = 0.5f;
    weights.at<float>(0, 2) = 0.25f;
    cv::Mat blur, gradients[2];
    cv::sepFilter2D(image, blur, CV_32F, weights, weights, cv::Point(-1, -1),
                    0, cv::BORDER_REPLICATE);

    for (int axis = 0; axis < 2; ++axis) {
        cv::Mat derivative;
        cv::Sobel(blur, derivative, CV_32F, axis == 0, axis == 1, 3,
                  1, 0, cv::BORDER_REPLICATE);
        gradients[axis].create(image.size(), CV_16S);
        for (int y = 0; y < image.rows; ++y) {
            const float *src = derivative.ptr<float>(y);
            short *dst = gradients[axis].ptr<short>(y);
            for (int x = 0; x < image.cols; ++x)
                dst[x] = static_cast<short>(std::nearbyint(src[x]));
        }
    }

    cv::Mat edges;
    cv::Canny(gradients[0], gradients[1], edges, low_threshold, high_threshold, false);
    return edges;
}

void run_cli(const char *executable, const std::string &source, const std::string &output)
{
    const std::string low = std::to_string(low_threshold);
    const std::string high = std::to_string(high_threshold);
    const pid_t child = fork();
    if (child < 0)
        throw std::runtime_error("Could not start the Canny executable");
    if (child == 0) {
        execl(executable, executable, low.c_str(), high.c_str(), source.c_str(),
              output.c_str(), static_cast<char *>(nullptr));
        std::perror(executable);
        _exit(127);
    }

    int status;
    pid_t waited;
    do {
        waited = waitpid(child, &status, 0);
    } while (waited < 0 && errno == EINTR);
    if (waited < 0 || !WIFEXITED(status) || WEXITSTATUS(status) != 0)
        throw std::runtime_error("Canny executable failed on " + source);
}
} // namespace

int main(int argc, char **argv)
{
    if (argc != 2) {
        std::cerr << "Usage: check_edges /path/to/baseline\n";
        return 1;
    }

    char directory[] = "check-edges-XXXXXX";
    if (!mkdtemp(directory)) {
        std::perror("mkdtemp");
        return 1;
    }

    const std::string source = std::string(directory) + "/source.png";
    const std::string output = std::string(directory) + "/edges.png";
    int result = 0;

    try {
        cv::RNG rng(18645);
        const cv::Size sizes[] = {{1, 1}, {65, 1}, {1, 41}, {128, 20}, {259, 41}};
        for (const auto &size : sizes) {
            cv::Mat image(size, CV_8UC1);
            rng.fill(image, cv::RNG::UNIFORM, 0, 256);
            if (!cv::imwrite(source, image))
                throw std::runtime_error("Could not write the test image");
            run_cli(argv[1], source, output);

            const cv::Mat actual = cv::imread(output, cv::IMREAD_GRAYSCALE);
            if (actual.size() != size)
                throw std::runtime_error("Missing or incorrectly sized edge map");
            const cv::Mat expected = reference_edges(image);
            cv::Mat differences;
            cv::compare(actual, expected, differences, cv::CMP_NE);
            const int mismatches = cv::countNonZero(differences);
            if (mismatches != 0) {
                std::cerr << size.width << 'x' << size.height << ": " << mismatches
                          << " pixels differ from OpenCV\n";
                result = 1;
            }
            std::remove(output.c_str());
        }
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        result = 1;
    }

    std::remove(source.c_str());
    std::remove(output.c_str());
    rmdir(directory);
    if (result == 0)
        std::cout << "PASS: edge maps match OpenCV for all five input sizes\n";
    return result;
}
