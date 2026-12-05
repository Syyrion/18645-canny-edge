#ifndef GAUSSIAN_SOBEL_PIPELINE_H
#define GAUSSIAN_SOBEL_PIPELINE_H
#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { STRIP = 64, BLUR_PITCH = 80 };
/* Positive width divisible by 16, height divisible by 5. Input is row-major uint8 grayscale, stride in bytes (>= w). Each output is ceil(width/64) strips of height x 64 floats.
 * Arrays are disjoint. Unused lanes in the final strip are unspecified. */
void gaussian_sobel(const uint8_t *src, size_t stride, int w, int h, float *gx, float *gy);
enum { PANEL_WIDTH = 128, PANEL_HEIGHT = 20 };
/* Row-major uint8 grayscale input, byte stride >= w, any positive width and height, disjoint arrays. Each output contains w*h floats. Panels
 * are in raster order, with tightly packed 5x16 tiles in raster order
 * within each panel with edge tiles clipped to their actual width and height. */
void gaussian_sobel_panels(const uint8_t *src, size_t stride, int w, int h, float *gx, float *gy);
#ifdef __cplusplus
}
#endif
#endif
