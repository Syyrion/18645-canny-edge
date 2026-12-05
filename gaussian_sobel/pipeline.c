#include "pipeline.h"
#include "microkernel.h"
#include <immintrin.h>
#include <string.h>

static inline __m256 load_pixels(const uint8_t *p)
{
    return _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)p)));
}

static inline __m256 smooth(__m256 a, __m256 b, __m256 c)
{
    return _mm256_mul_ps(_mm256_add_ps(_mm256_fmadd_ps(_mm256_set1_ps(2), b, a), c),
                         _mm256_set1_ps(0.25f));
}

static inline float edge_value(const uint8_t *row, int x, int width)
{
    if (x < 0) x = 0;
    if (x >= width) x = width - 1;
    return (row[x > 0 ? x-1 : x] + 2*row[x] +
            row[x+1 < width ? x+1 : x]) * 0.25f;
}

/* Include the two horizontally blurred columns needed by the Sobel halo. */
static void horizontal_row(const uint8_t *row, int width, int left, int cols, float *dst)
{
    int i = 0;
    if (left == 0) {
        dst[0] = dst[1] = edge_value(row, 0, width);
        i = 2;
    }
    const int end = width-left < cols+2 ? width-left : cols+2;
    for (; i + 8 <= end; i += 8) {
        const uint8_t *p = row + (left + i - 2);
        _mm256_storeu_ps(dst+i, smooth(load_pixels(p), load_pixels(p+1),
                                       load_pixels(p+2)));
    }
    for (; i < cols + 2; ++i)
        dst[i] = edge_value(row, left+i-1, width);
}

static void vertical_row(const float *a, const float *b, const float *c,
                         int cols, float *dst)
{
    int i = 0;
    for (; i + 8 <= cols; i += 8)
        _mm256_store_ps(dst+i, smooth(_mm256_load_ps(a+i), _mm256_load_ps(b+i),
                                      _mm256_load_ps(c+i)));
    for (; i < cols+2; ++i)
        dst[i] = (a[i] + 2*b[i] + c[i]) * 0.25f;
}

enum { PANEL_PITCH = 144 };

/* p points to the first of 132 consecutive source pixels. Each interior
 * row produces 128 horizontal sums plus two halo sums, all before scaling. */
static inline void horizontal_full(const uint8_t *p, float *dst)
{
    const __m256 two = _mm256_set1_ps(2.0f);
    #pragma GCC unroll 16
    for (int i = 0; i < PANEL_WIDTH; i += 8) {
        __m256 sum = _mm256_fmadd_ps(two, load_pixels(p+i+1), load_pixels(p+i));
        _mm256_store_ps(dst+i, _mm256_add_ps(sum, load_pixels(p+i+2)));
    }
    for (int i = PANEL_WIDTH; i < PANEL_WIDTH+2; ++i)
        dst[i] = (p[i] + 2*p[i+1]) + p[i+2];
}

static inline void vertical_full(const float *a, const float *b, const float *c, float *dst)
{
    const __m256 two = _mm256_set1_ps(2.0f);
    const __m256 scale = _mm256_set1_ps(1.0f/16.0f);
    #pragma GCC unroll 16
    for (int i = 0; i < PANEL_WIDTH; i += 8) {
        __m256 sum = _mm256_fmadd_ps(two, _mm256_load_ps(b+i), _mm256_load_ps(a+i));
        sum = _mm256_add_ps(sum, _mm256_load_ps(c+i));
        _mm256_store_ps(dst+i, _mm256_mul_ps(sum, scale));
    }
    for (int i = PANEL_WIDTH; i < PANEL_WIDTH+2; ++i)
        dst[i] = ((a[i] + 2*b[i]) + c[i]) * (1.0f/16.0f);
}

/* Produce the complete blurred halo before starting this panel's Sobel calls. */
static inline __attribute__((always_inline)) void process_panel(const uint8_t *src, size_t stride, int w, int h, int left, int top,
                          int cols, int rows, int16_t *gx, size_t gx_stride, int16_t *gy, size_t gy_stride, int full)
{
    _Alignas(64) float horizontal[3][PANEL_PITCH];
    _Alignas(64) float blurred[(PANEL_HEIGHT+2)*PANEL_PITCH];
    int first = top > 0 ? top-1 : 0;
    int last = top+rows < h ? top+rows : h-1;
    int above = first > 0 ? first-1 : 0;
    float *a = horizontal[0], *b = horizontal[1], *c = horizontal[2];
    if (full) {
        horizontal_full(src+(size_t)above*stride+(left-2), a);
        horizontal_full(src+(size_t)first*stride+(left-2), b);
    } else {
        horizontal_row(src+(size_t)above*stride, w, left, cols, a);
        horizontal_row(src+(size_t)first*stride, w, left, cols, b);
    }
    for (int y = first; y <= last; ++y) {
        int below = y+1 < h ? y+1 : y;
        float *dst = blurred+(y-top+1)*PANEL_PITCH;
        if (full) {
            horizontal_full(src+(size_t)below*stride+(left-2), c);
            vertical_full(a, b, c, dst);
        } else {
            horizontal_row(src+(size_t)below*stride, w, left, cols, c);
            vertical_row(a, b, c, cols, dst);
        }
        float *oldest = a;
        a = b;
        b = c;
        c = oldest;
    }
    size_t halo_bytes = (cols+2)*sizeof(float);
    if (top == 0)
        memcpy(blurred, blurred+PANEL_PITCH, halo_bytes);
    if (top+rows == h)
        memcpy(blurred+(rows+1)*PANEL_PITCH, blurred+rows*PANEL_PITCH, halo_bytes);

    for (int y = 0; y < rows; y += MICRO_ROWS) {
        int nr = rows-y < MICRO_ROWS ? rows-y : MICRO_ROWS;
        for (int x = 0; x < cols; x += MICRO_COLS) {
            int nc = cols-x < MICRO_COLS ? cols-x : MICRO_COLS;
            int16_t *out_x = gx+(size_t)y*gx_stride+x;
            int16_t *out_y = gy+(size_t)y*gy_stride+x;
            const float *p = blurred+y*PANEL_PITCH+x;
            if (nr == MICRO_ROWS && nc == MICRO_COLS) {
                gradient_microkernel(p, PANEL_PITCH, out_x, gx_stride, out_y, gy_stride);
            } else {
                for (int j = 0; j < nr; ++j) {
                    const float *a = p+j*PANEL_PITCH;
                    const float *b = a+PANEL_PITCH;
                    const float *c = b+PANEL_PITCH;
                    for (int k = 0; k < nc; ++k) {
                        out_x[j*gx_stride+k] = (int16_t)_mm_cvtss_si32(_mm_round_ss(_mm_setzero_ps(), _mm_set_ss((a[k+2]-a[k]) + 2*(b[k+2]-b[k]) + (c[k+2]-c[k])), _MM_FROUND_TO_NEAREST_INT));
                        out_y[j*gy_stride+k] = (int16_t)_mm_cvtss_si32(_mm_round_ss(_mm_setzero_ps(), _mm_set_ss((c[k]+2*c[k+1]+c[k+2]) - (a[k]+2*a[k+1]+a[k+2])), _MM_FROUND_TO_NEAREST_INT));
                    }
                }
            }
        }
    }
}

void gaussian_sobel_panels(const uint8_t *src, size_t stride, int w, int h, int16_t *gx, size_t gx_stride, int16_t *gy, size_t gy_stride)
{
    if (w <= 0 || h <= 0) return;
    const int panel_rows = 1+(h-1)/PANEL_HEIGHT;
    const int panel_cols = 1+(w-1)/PANEL_WIDTH;
    #pragma omp parallel for collapse(2) schedule(static) if (panel_rows > 1 || panel_cols > 1)
    for (int py = 0; py < panel_rows; ++py) {
        for (int px = 0; px < panel_cols; ++px) {
            int top = py*PANEL_HEIGHT;
            int left = px*PANEL_WIDTH;
            int rows = h-top < PANEL_HEIGHT ? h-top : PANEL_HEIGHT;
            int cols = w-left < PANEL_WIDTH ? w-left : PANEL_WIDTH;
            int16_t *out_x = gx+(size_t)top*gx_stride+left;
            int16_t *out_y = gy+(size_t)top*gy_stride+left;
            if (left >= 2 && w-left >= PANEL_WIDTH+2)
                process_panel(src, stride, w, h, left, top, PANEL_WIDTH, rows, out_x, gx_stride, out_y, gy_stride, 1);
            else
                process_panel(src, stride, w, h, left, top, cols, rows, out_x, gx_stride, out_y, gy_stride, 0);
        }
    }
}
