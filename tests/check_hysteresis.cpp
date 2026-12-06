#include "canny_stages.h"
#include <algorithm>
#include <iostream>
#include <random>

// Independent byte-by-byte 8-connected flood fill, including partial words.
static bool check(int width, int height, std::vector<unsigned char> pixels)
{
    const int pitch = (width + 63) / 64 + 2;
    std::vector<EdgeWord> map((height + 2) * pitch);
    std::vector<int> queue;
    for (int i = 0; i < width * height; ++i) {
        const int x = i % width;
        EdgeWord &w = map[(1 + i / width) * pitch + 1 + x / 64];
        const auto bit = std::uint64_t(1) << (x % 64);
        if (pixels[i] == 2) {
            w.strong |= bit;
            queue.push_back(i);
        } else if (pixels[i] == 1) {
            w.weak |= bit;
        }
    }
    for (std::size_t k = 0; k < queue.size(); ++k) {
        const int x = queue[k] % width, y = queue[k] / width;
        for (int j = std::max(0, y-1); j <= std::min(height-1, y+1); ++j)
            for (int i = std::max(0, x-1); i <= std::min(width-1, x+1); ++i)
                if (pixels[j * width + i] == 1) {
                    pixels[j * width + i] = 2;
                    queue.push_back(j * width + i);
                }
    }
    std::vector<std::size_t> pending;
    hysteresis(map.data(), pitch, height, pending);
    std::vector<unsigned char> output(width);
    for (int y = 0; y < height; ++y) {
        unpack_edges(map.data() + (y + 1) * pitch + 1, width, output.data());
        for (int x = 0; x < width; ++x)
            if (output[x] != (pixels[y * width + x] == 2 ? 255 : 0)) {
                std::cerr << "Mismatch at " << x << ',' << y << " width=" << width << '\n';
                return false;
            }
    }
    return pending.empty();
}

int main()
{
    std::mt19937 rng(18645);
    for (int w : {1, 15, 16, 31, 32, 63, 64, 65, 127, 128, 129, 259, 2040}) {
        const int h = 31;
        std::vector<unsigned char> pixels(w * h);
        // A single bottom-right seed must propagate backwards across the map.
        for (int x = 0; x < w; ++x)
            pixels[(h-1 - ((w-1-x) % 2)) * w + x] = 1;
        pixels.back() = 2;
        if (!check(w, h, pixels)) return 1;
        for (int trial = 0; trial < 30; ++trial) {
            for (auto &v : pixels)
                v = rng() % 100 < unsigned(trial * 3) ? 1 : rng() % 20 == 0 ? 2 : 0;
            if (!check(w, h, pixels)) return 1;
        }
    }
    std::cout << "PASS: serial hysteresis matches byte flood fill\n";
}
