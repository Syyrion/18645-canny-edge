#ifndef CANNY_EDGE_GAUSSIAN3X3_H
#define CANNY_EDGE_GAUSSIAN3X3_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
#define GAUSSIAN_RESTRICT __restrict
extern "C" {
#else
#define GAUSSIAN_RESTRICT restrict
#endif

/*
 * Interior-only scalar reference. Dimensions must be width = 32*n + 2 and
 * height = 4*m + 2, with n,m >= 1. The outermost pixels are not written.
 */
int gaussian3x3_scalar_u16(const uint16_t *GAUSSIAN_RESTRICT src,
                           size_t src_stride_elements,
                           uint16_t *GAUSSIAN_RESTRICT dst,
                           size_t dst_stride_elements, int width, int height);

/*
 * Interior-only four-row by 32-column tiled direct AVX2 Gaussian blur.
 *
 * Pixels are uint16_t elements whose values are constrained to 0..255. Both
 * strides are measured in uint16_t elements, not bytes. Horizontal [1 2 1]
 * values remain in registers and are shared by four neighboring output rows.
 * Dimensions must be width = 32*n+2 and height = 4*m+2, with n,m >= 1.
 * The outermost pixels are not written. src and dst must not overlap.
 */
int gaussian3x3_direct_4x32_avx2_u16(
    const uint16_t *GAUSSIAN_RESTRICT src, size_t src_stride_elements,
    uint16_t *GAUSSIAN_RESTRICT dst, size_t dst_stride_elements, int width,
    int height);

#ifdef __cplusplus
}
#endif

#undef GAUSSIAN_RESTRICT

#endif
