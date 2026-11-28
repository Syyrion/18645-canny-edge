#include "kernel.h"
#include "microkernel.h"

static inline void sobel_pixel(const float *top, const float *middle,
                               const float *bottom, size_t left, size_t x,
                               size_t right, float *gx, float *gy)
{
    const float top_diff = top[right] - top[left];
    const float middle_diff = middle[right] - middle[left];
    const float bottom_diff = bottom[right] - bottom[left];
    const float top_sum = (top[left] + top[right]) + 2.0f * top[x];
    const float bottom_sum = (bottom[left] + bottom[right]) + 2.0f * bottom[x];

    *gx = (top_diff + bottom_diff) + 2.0f * middle_diff;
    *gy = bottom_sum - top_sum;
}

static void scalar_interior(const float *src, size_t src_stride,
                            float *gx, size_t gx_stride,
                            float *gy, size_t gy_stride,
                            size_t y_begin, size_t y_end,
                            size_t x_begin, size_t x_end)
{
    for (size_t y = y_begin; y < y_end; ++y) {
        const float *middle = src + y * src_stride;
        const float *top = middle - src_stride;
        const float *bottom = middle + src_stride;
        float *gx_row = gx + y * gx_stride;
        float *gy_row = gy + y * gy_stride;

        for (size_t x = x_begin; x < x_end; ++x)
            sobel_pixel(top, middle, bottom, x - 1, x, x + 1,
                        gx_row + x, gy_row + x);
    }
}

static void sobel_border_row(const float *top, const float *middle,
                             const float *bottom, size_t width,
                             float *gx, float *gy)
{
    const size_t first_neighbor = width > 1 ? 1 : 0;
    sobel_pixel(top, middle, bottom, first_neighbor, 0, first_neighbor,
                gx, gy);

    for (size_t x = 1; x + 1 < width; ++x)
        sobel_pixel(top, middle, bottom, x - 1, x, x + 1, gx + x, gy + x);

    if (width > 1)
        sobel_pixel(top, middle, bottom, width - 2, width - 1, width - 2,
                    gx + width - 1, gy + width - 1);
}

void sobel_gradients(size_t width, size_t height,
                     const float *restrict src, size_t src_stride,
                     float *restrict gx, size_t gx_stride,
                     float *restrict gy, size_t gy_stride)
{
    if (width == 0 || height == 0)
        return;

    if (width > 2 && height > 2) {
        const size_t interior_right = width - 1;
        const size_t interior_bottom = height - 1;
        const size_t tiled_right = 1 + (width - 2) / MICRO_COLS * MICRO_COLS;
        const size_t tiled_bottom = 1 + (height - 2) / MICRO_ROWS * MICRO_ROWS;
        for (size_t y = 1; y < tiled_bottom; y += MICRO_ROWS) {
            for (size_t x = 1; x < tiled_right; x += MICRO_COLS) {
                gradient_microkernel(src + (y - 1) * src_stride + x - 1, src_stride,
                                     gx + y * gx_stride + x, gx_stride,
                                     gy + y * gy_stride + x, gy_stride);
            }
            scalar_interior(src, src_stride, gx, gx_stride, gy, gy_stride,
                            y, y + MICRO_ROWS, tiled_right, interior_right);
        }
        scalar_interior(src, src_stride, gx, gx_stride, gy, gy_stride,
                        tiled_bottom, interior_bottom, 1, interior_right);
    }

    const float *first_neighbor = height > 1 ? src + src_stride : src;
    sobel_border_row(first_neighbor, src, first_neighbor, width, gx, gy);

    const size_t first_column_neighbor = width > 1 ? 1 : 0;
    for (size_t y = 1; y + 1 < height; ++y) {
        const float *middle = src + y * src_stride;
        const float *top = middle - src_stride;
        const float *bottom = middle + src_stride;
        float *gx_row = gx + y * gx_stride;
        float *gy_row = gy + y * gy_stride;

        sobel_pixel(top, middle, bottom, first_column_neighbor, 0,
                    first_column_neighbor, gx_row, gy_row);
        if (width > 1)
            sobel_pixel(top, middle, bottom, width - 2, width - 1, width - 2,
                        gx_row + width - 1, gy_row + width - 1);
    }

    if (height > 1) {
        const size_t last = height - 1;
        const float *middle = src + last * src_stride;
        const float *neighbor = middle - src_stride;
        sobel_border_row(neighbor, middle, neighbor, width,
                         gx + last * gx_stride, gy + last * gy_stride);
    }
}
