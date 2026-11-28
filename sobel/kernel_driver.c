#include "kernel.h"

#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <x86intrin.h>

static size_t reflect(size_t x, int offset, size_t length)
{
    if (length == 1)
        return 0;
    if (offset < 0)
        return x == 0 ? 1 : x - 1;
    if (offset > 0)
        return x == length - 1 ? x - 1 : x + 1;
    return x;
}

static void reference(const float *src, size_t stride, size_t width,
                      size_t height, size_t x, size_t y, double *gx, double *gy)
{
    static const int smooth[] = {1, 2, 1};
    *gx = 0.0;
    *gy = 0.0;
    for (int dy = -1; dy <= 1; ++dy) {
        const float *row = src + reflect(y, dy, height) * stride;
        for (int dx = -1; dx <= 1; ++dx) {
            const double pixel = row[reflect(x, dx, width)];
            *gx += (dx * smooth[dy + 1]) * pixel;
            *gy += (dy * smooth[dx + 1]) * pixel;
        }
    }
}

static void fill_random(float *src, size_t stride, size_t width, size_t height)
{
    uint32_t state = 812;
    for (size_t y = 0; y < height; ++y) {
        for (size_t x = 0; x < width; ++x) {
            state = state * 1664525u + 1013904223u;
            src[y * stride + x] = (float)(state >> 8) * (255.0f / 16777216.0f);
        }
    }
}

static int check_image(size_t width, size_t height, size_t padding)
{
    enum { MAX_WIDTH = 67, MAX_HEIGHT = 23, MAX_PADDING = 9 };
    const size_t src_stride = width + padding;
    const size_t gx_stride = width + 2 * padding;
    const size_t gy_stride = width + 3 * padding;
    float src[(MAX_WIDTH + MAX_PADDING) * MAX_HEIGHT];
    float gx_storage[(MAX_WIDTH + MAX_PADDING) * MAX_HEIGHT + 2];
    float gy_storage[(MAX_WIDTH + MAX_PADDING) * MAX_HEIGHT + 2];
    float *gx = gx_storage + 1;
    float *gy = gy_storage + 1;
    const float guard = -123456.0f;
    const size_t impulse_x[] = {0, width - 1, width > 17 ? 16 : width / 2,
                                width > 17 ? 17 : width / 2};
    const size_t impulse_y[] = {0, height - 1, height > 6 ? 5 : height / 2,
                                height > 6 ? 6 : height / 2};

    for (size_t fixture = 0; fixture < 7; ++fixture) {
        for (size_t y = 0; y < height; ++y) {
            for (size_t x = 0; x < width; ++x) {
                if (fixture == 0)
                    src[y * src_stride + x] = 3.0f;
                else if (fixture == 1)
                    src[y * src_stride + x] = (float)x - 2.0f * (float)y;
                else if (fixture < 6)
                    src[y * src_stride + x] =
                        x == impulse_x[fixture - 2] && y == impulse_y[fixture - 2]
                            ? 255.0f : 0.0f;
            }
            for (size_t x = width; x < src_stride; ++x)
                src[y * src_stride + x] = guard;
        }
        if (fixture == 6)
            fill_random(src, src_stride, width, height);

        for (size_t i = 0; i < height * gx_stride + 2; ++i)
            gx_storage[i] = guard;
        for (size_t i = 0; i < height * gy_stride + 2; ++i)
            gy_storage[i] = guard;

        sobel_gradients(width, height, src, src_stride, gx, gx_stride, gy, gy_stride);

        for (size_t y = 0; y < height; ++y) {
            for (size_t x = 0; x < width; ++x) {
                double rx, ry;
                reference(src, src_stride, width, height, x, y, &rx, &ry);
                const double ex = fabs(gx[y * gx_stride + x] - rx);
                const double ey = fabs(gy[y * gy_stride + x] - ry);
                if (!(ex <= 1e-3 && ey <= 1e-3)) {
                    fprintf(stderr, "%zux%zu fixture %zu pixel (%zu,%zu): Gx error %g, Gy error %g\n",
                            width, height, fixture, x, y, ex, ey);
                    return 0;
                }
            }
            for (size_t x = width; x < gx_stride; ++x)
                if (gx[y * gx_stride + x] != guard)
                    return 0;
            for (size_t x = width; x < gy_stride; ++x)
                if (gy[y * gy_stride + x] != guard)
                    return 0;
        }
        if (gx[-1] != guard || gy[-1] != guard ||
            gx[height * gx_stride] != guard || gy[height * gy_stride] != guard)
            return 0;
    }
    return 1;
}

static int check(void)
{
    const size_t widths[] = {1, 2, 3, 16, 17, 18, 19, 33, 34, 35, 67};
    const size_t heights[] = {1, 2, 3, 5, 6, 7, 8, 11, 12, 13, 23};
    size_t layouts = 0;

    sobel_gradients(0, 8, NULL, 0, NULL, 0, NULL, 0);
    sobel_gradients(8, 0, NULL, 0, NULL, 0, NULL, 0);

    for (size_t y = 0; y < sizeof heights / sizeof heights[0]; ++y) {
        for (size_t x = 0; x < sizeof widths / sizeof widths[0]; ++x) {
            for (size_t padding = 0; padding <= 3; padding += 3) {
                if (!check_image(widths[x], heights[y], padding)) {
                    fprintf(stderr, "Check failed for %zux%zu, source padding %zu\n",
                            widths[x], heights[y], padding);
                    return EXIT_FAILURE;
                }
                ++layouts;
            }
        }
    }
    printf("PASS: %zu image layouts, seven fixtures per layout, and empty images\n",
           layouts);
    return EXIT_SUCCESS;
}

static size_t positive_number(const char *arg)
{
    char *end;
    errno = 0;
    const unsigned long long value = strtoull(arg, &end, 10);
    if (arg[0] < '0' || arg[0] > '9' || *end || errno || value > SIZE_MAX)
        return 0;
    return (size_t)value;
}

static int benchmark(size_t width, size_t height, size_t repetitions)
{
    if (!width || !height || !repetitions ||
        width > SIZE_MAX / sizeof(float) / height) {
        fprintf(stderr, "Invalid benchmark dimensions or repetitions\n");
        return EXIT_FAILURE;
    }

    const size_t count = width * height;
    float *src = malloc(count * sizeof(float));
    float *gx = malloc(count * sizeof(float));
    float *gy = malloc(count * sizeof(float));
    if (!src || !gx || !gy) {
        fprintf(stderr, "Could not allocate benchmark images\n");
        free(src);
        free(gx);
        free(gy);
        return EXIT_FAILURE;
    }

    fill_random(src, width, width, height);
    for (int w = 0; w < 5; ++w)
        sobel_gradients(width, height, src, width, gx, width, gy, width);

    _mm_lfence();
    const uint64_t start = __rdtsc();
    _mm_lfence();
    for (size_t r = 0; r < repetitions; ++r)
        sobel_gradients(width, height, src, width, gx, width, gy, width);
    unsigned aux;
    const uint64_t end = __rdtscp(&aux);
    _mm_lfence();

    double checksum = 0.0;
    for (size_t i = 0; i < count; ++i)
        checksum += fabs((double)gx[i]) + fabs((double)gy[i]);
    printf("width\theight\trepetitions\tTSC_ticks\tchecksum\n"
           "%zu\t%zu\t%zu\t%llu\t%.9g\n",
           width, height, repetitions, (unsigned long long)(end - start), checksum);

    free(src);
    free(gx);
    free(gy);
    return EXIT_SUCCESS;
}

int main(int argc, char **argv)
{
    if (argc == 1 || (argc == 2 && strcmp(argv[1], "check") == 0))
        return check();
    if (argc == 5 && strcmp(argv[1], "bench") == 0)
        return benchmark(positive_number(argv[2]), positive_number(argv[3]),
                         positive_number(argv[4]));

    fprintf(stderr, "Usage: %s [check | bench WIDTH HEIGHT REPETITIONS]\n", argv[0]);
    return EXIT_FAILURE;
}
