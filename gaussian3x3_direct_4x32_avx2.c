#include "gaussian3x3.h"

#include <immintrin.h>

static inline __m256i gaussian_load_u16(const uint16_t *src) {
  return _mm256_loadu_si256((const __m256i *)(const void *)src);
}

static inline __m256i gaussian_horizontal_16(const uint16_t *center) {
  __m256i left = gaussian_load_u16(center - 1);
  const __m256i middle = gaussian_load_u16(center);
  const __m256i right = gaussian_load_u16(center + 1);
  left = _mm256_add_epi16(left, right);
  return _mm256_add_epi16(left, _mm256_slli_epi16(middle, 1));
}

static inline __m256i gaussian_finish_16(__m256i sum,
                                         __m256i rounding_bias) {
  return _mm256_srli_epi16(_mm256_add_epi16(sum, rounding_bias), 4);
}

static inline void gaussian_store_32(uint16_t *dst, __m256i low,
                                     __m256i high) {
  _mm256_storeu_si256((__m256i *)(void *)dst, low);
  _mm256_storeu_si256((__m256i *)(void *)(dst + 16), high);
}

/* Produce four rows by 32 columns from six input rows. */
static inline void gaussian_direct_4x32_tile(
    const uint16_t *src, size_t src_stride, uint16_t *dst,
    size_t dst_stride, int x, __m256i rounding_bias) {
  const uint16_t *row = src + (size_t)x;
  __m256i h0 = gaussian_horizontal_16(row);
  __m256i acc00 = h0;
  __m256i h1 = gaussian_horizontal_16(row + 16);
  __m256i acc01 = h1;

  row += src_stride;
  h0 = gaussian_horizontal_16(row);
  acc00 = _mm256_add_epi16(acc00, _mm256_slli_epi16(h0, 1));
  __m256i acc10 = h0;
  h1 = gaussian_horizontal_16(row + 16);
  acc01 = _mm256_add_epi16(acc01, _mm256_slli_epi16(h1, 1));
  __m256i acc11 = h1;

  row += src_stride;
  h0 = gaussian_horizontal_16(row);
  acc00 = _mm256_add_epi16(acc00, h0);
  acc10 = _mm256_add_epi16(acc10, _mm256_slli_epi16(h0, 1));
  __m256i acc20 = h0;
  h1 = gaussian_horizontal_16(row + 16);
  acc01 = _mm256_add_epi16(acc01, h1);
  acc11 = _mm256_add_epi16(acc11, _mm256_slli_epi16(h1, 1));
  __m256i acc21 = h1;

  gaussian_store_32(dst + (size_t)x,
                    gaussian_finish_16(acc00, rounding_bias),
                    gaussian_finish_16(acc01, rounding_bias));

  row += src_stride;
  h0 = gaussian_horizontal_16(row);
  acc10 = _mm256_add_epi16(acc10, h0);
  acc20 = _mm256_add_epi16(acc20, _mm256_slli_epi16(h0, 1));
  __m256i acc30 = h0;
  h1 = gaussian_horizontal_16(row + 16);
  acc11 = _mm256_add_epi16(acc11, h1);
  acc21 = _mm256_add_epi16(acc21, _mm256_slli_epi16(h1, 1));
  __m256i acc31 = h1;

  gaussian_store_32(dst + dst_stride + (size_t)x,
                    gaussian_finish_16(acc10, rounding_bias),
                    gaussian_finish_16(acc11, rounding_bias));

  row += src_stride;
  h0 = gaussian_horizontal_16(row);
  acc20 = _mm256_add_epi16(acc20, h0);
  acc30 = _mm256_add_epi16(acc30, _mm256_slli_epi16(h0, 1));
  h1 = gaussian_horizontal_16(row + 16);
  acc21 = _mm256_add_epi16(acc21, h1);
  acc31 = _mm256_add_epi16(acc31, _mm256_slli_epi16(h1, 1));

  gaussian_store_32(dst + 2U * dst_stride + (size_t)x,
                    gaussian_finish_16(acc20, rounding_bias),
                    gaussian_finish_16(acc21, rounding_bias));

  row += src_stride;
  h0 = gaussian_horizontal_16(row);
  acc30 = _mm256_add_epi16(acc30, h0);
  h1 = gaussian_horizontal_16(row + 16);
  acc31 = _mm256_add_epi16(acc31, h1);

  gaussian_store_32(dst + 3U * dst_stride + (size_t)x,
                    gaussian_finish_16(acc30, rounding_bias),
                    gaussian_finish_16(acc31, rounding_bias));
}

int gaussian3x3_direct_4x32_avx2_u16(
    const uint16_t *restrict src, size_t src_stride, uint16_t *restrict dst,
    size_t dst_stride, int width, int height) {
  if (src == NULL || dst == NULL || width < 34 || height < 6 ||
      src_stride < (size_t)width || dst_stride < (size_t)width ||
      ((width - 2) & 31) != 0 || ((height - 2) & 3) != 0) {
    return -1;
  }

  const __m256i rounding_bias = _mm256_set1_epi16(8);
  for (int y = 1; y < height - 1; y += 4) {
    const uint16_t *tile_src = src + (size_t)(y - 1) * src_stride;
    uint16_t *tile_dst = dst + (size_t)y * dst_stride;
    for (int x = 1; x < width - 1; x += 32) {
      gaussian_direct_4x32_tile(tile_src, src_stride, tile_dst, dst_stride, x,
                                rounding_bias);
    }
  }
  return 0;
}
