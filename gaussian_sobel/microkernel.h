#ifndef GRADIENT_MICROKERNEL_H
#define GRADIENT_MICROKERNEL_H

#include <stddef.h>

enum {
    MICRO_COLS = 16,
    MICRO_ROWS = 5
};

/* input points to the top-left halo pixel of a 7x18 row-major region.
 * gx and gy point to the first output pixel of their 5x16 tiles.
 * Strides are independent and measured in floats. Alignment is unrestricted.
 * The input and output regions must not overlap.
 */
void gradient_microkernel(const float *restrict input, size_t input_stride,
                          float *restrict gx, size_t gx_stride,
                          float *restrict gy, size_t gy_stride);
#endif
