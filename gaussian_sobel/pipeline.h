#ifndef GAUSSIAN_SOBEL_PIPELINE_H
#define GAUSSIAN_SOBEL_PIPELINE_H
#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { PANEL_WIDTH = 128, PANEL_HEIGHT = 20 };
/* Row-major grayscale bytes, stride >= w. Gx and Gy are disjoint row-major
 * signed gradients. Each output stride is in elements and must be >= w.
 * Round final gradients to nearest-even; padding is untouched. */
void gaussian_sobel_panels(const uint8_t *src, size_t stride, int w, int h, int16_t *gx, size_t gx_stride, int16_t *gy, size_t gy_stride);
#ifdef __cplusplus
}
#endif
#endif
