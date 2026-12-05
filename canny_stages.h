#pragma once
#include <vector>

void nonmax(const int boundary_top,
            const int boundary_bottom,
            const int src_cols,
            const int src_rows,
            const int pmap_step,
            const short *const dx,
            const short *const dy,
            unsigned char *const pmap,
            const short low_thresh,
            const short high_thresh,
            std::vector<unsigned char *> &stack);
void hysteresis(unsigned char *pmap, int pmap_step, std::vector<unsigned char *> &stack);
