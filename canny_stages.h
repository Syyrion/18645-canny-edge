#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

// Bit k represents column 64 * word + k. The outer rows and columns
// of words and the unused bits of the last word are always zero.
struct EdgeWord {
    std::uint64_t strong, weak;
};

void nonmax(int top, int bottom, int width, int height, int stride,
            const short *dx, const short *dy, EdgeWord *map, int pitch,
            int low, int high, short *scratch);
void hysteresis(EdgeWord *map, int pitch, int height,
                std::vector<std::size_t> &pending);
void unpack_edges(const EdgeWord *row, int width, unsigned char *out);
