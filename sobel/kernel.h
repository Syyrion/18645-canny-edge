#ifndef SOBEL_KERNEL_H
#define SOBEL_KERNEL_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Compute signed 3x3 Sobel gradients on a row-major float image. All
 * strides are in floats and must be at least width. The source and two
 * output images must not overlap. Output padding is left untouched.
 * Borders use reflect-101, with singleton axes mapped to index zero.
 * If either dimension is zero, the function does not access any buffer.
 */
void sobel_gradients(size_t width, size_t height,
                     const float *src, size_t src_stride,
                     float *gx, size_t gx_stride,
                     float *gy, size_t gy_stride);

#ifdef __cplusplus
}
#endif

#endif
