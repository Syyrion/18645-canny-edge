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

void gaussian_sobel(const uint8_t *src, size_t stride, int w, int h, float *gx, float *gy)
{
    /* Each strip owns its scratch rows and output range. */
    for (int left = 0; left < w; left += STRIP) {
        _Alignas(64) float horizontal[3][BLUR_PITCH];
        _Alignas(64) float rows[7*BLUR_PITCH];
        const int cols = w-left < STRIP ? w-left : STRIP;
        const size_t row_bytes = (cols+2)*sizeof(float);
        horizontal_row(src, w, left, cols, horizontal[0]);
        int slot = 0;
        int y = 0;
        int filled = 1;  /* Reserve the first slot for the top Sobel halo. */
        for (int r = 0; r <= h; ++r) {
            if (r == h) {
                memcpy(rows+filled*BLUR_PITCH, rows+(filled-1)*BLUR_PITCH, row_bytes);
            } else {
                const int next = (slot+1)%3;
                if (r+1 < h)
                    horizontal_row(src+(size_t)(r+1)*stride, w, left, cols, horizontal[next]);
                vertical_row(horizontal[r ? (slot+2)%3 : slot], horizontal[slot],
                             horizontal[r+1 < h ? next : slot], cols, rows+filled*BLUR_PITCH);
                slot = next;
                if (r == 0) memcpy(rows, rows+BLUR_PITCH, row_bytes);
            }
            if (++filled == MICRO_ROWS+2) {
                const size_t base = (size_t)left*h + (size_t)y*STRIP;
                for (int x = 0; x < cols; x += MICRO_COLS)
                    gradient_microkernel(rows+x, BLUR_PITCH,
                                         gx+base+x, STRIP, gy+base+x, STRIP);
                y += MICRO_ROWS;
                if (y < h) {
                    memcpy(rows, rows+MICRO_ROWS*BLUR_PITCH, row_bytes);
                    memcpy(rows+BLUR_PITCH, rows+(MICRO_ROWS+1)*BLUR_PITCH, row_bytes);
                }
                filled = 2;
            }
        }
    }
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
                          int cols, int rows, float *gx, float *gy, int full)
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
            const float *p = blurred+y*PANEL_PITCH+x;
            if (nr == MICRO_ROWS && nc == MICRO_COLS) {
                gradient_microkernel(p, PANEL_PITCH, gx, MICRO_COLS, gy, MICRO_COLS);
            } else {
                for (int j = 0; j < nr; ++j) {
                    const float *a = p+j*PANEL_PITCH;
                    const float *b = a+PANEL_PITCH;
                    const float *c = b+PANEL_PITCH;
                    for (int k = 0; k < nc; ++k) {
                        gx[j*nc+k] = (a[k+2]-a[k]) + 2*(b[k+2]-b[k]) + (c[k+2]-c[k]);
                        gy[j*nc+k] = (c[k]+2*c[k+1]+c[k+2]) - (a[k]+2*a[k+1]+a[k+2]);
                    }
                }
            }
            gx += nr*nc;
            gy += nr*nc;
        }
    }
}

void gaussian_sobel_panels(const uint8_t *src, size_t stride, int w, int h, float *gx, float *gy)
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
            size_t offset = (size_t)top*w + (size_t)left*rows;
            if (left >= 2 && w-left >= PANEL_WIDTH+2)
                process_panel(src, stride, w, h, left, top, PANEL_WIDTH, rows, gx+offset, gy+offset, 1);
            else
                process_panel(src, stride, w, h, left, top, cols, rows, gx+offset, gy+offset, 0);
        }
    }
}
