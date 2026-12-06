#include <immintrin.h>
#include "microkernel.h"

/* Produces:
 *   DIFF_A = RIGHT_A - LEFT_A
 *   DIFF_B = RIGHT_B - LEFT_B
 *   LEFT_A = LEFT_A * ONE + RIGHT_A
 *   LEFT_B = LEFT_B * ONE + RIGHT_B
 *
 * LEFT_A and LEFT_B are overwritten with partial smoothing sums.
 */
#define HORIZONTAL_PAIR_REG(LEFT_A, RIGHT_A, LEFT_B, RIGHT_B, \
                            ONE, DIFF_A, DIFF_B) do {        \
    __asm__ __volatile__(                                   \
        "vsubps %[sum_a], %[right_a], %[difference_a]\n\t"    \
        "vsubps %[sum_b], %[right_b], %[difference_b]\n\t"    \
        "vfmadd132ps %[one], %[right_a], %[sum_a]\n\t"        \
        "vfmadd132ps %[one], %[right_b], %[sum_b]\n\t"        \
        : [difference_a] "=&x" (DIFF_A),                     \
          [difference_b] "=&x" (DIFF_B),                     \
          [sum_a] "+&x" (LEFT_A),                            \
          [sum_b] "+&x" (LEFT_B)                             \
        : [right_a] "x" (RIGHT_A),                           \
          [right_b] "x" (RIGHT_B),                           \
          [one] "x" (ONE)                                   \
    );                                                      \
} while (0)


static inline void horizontal_pair(
    const float *input, __m256 one, __m256 two,
    __m256 *da, __m256 *sa,
    __m256 *db, __m256 *sb)
{
    __m256 left_a  = _mm256_loadu_ps(input);
    __m256 left_b  = _mm256_loadu_ps(input + 8);
    __m256 right_a = _mm256_loadu_ps(input + 2);
    __m256 right_b = _mm256_loadu_ps(input + 10);

    HORIZONTAL_PAIR_REG(left_a, right_a, left_b, right_b, one, *da, *db);

    *sa = _mm256_fmadd_ps(_mm256_loadu_ps(input + 1), two, left_a);
    *sb = _mm256_fmadd_ps(_mm256_loadu_ps(input + 9), two, left_b);
}


/* Compiler scheduling boundary only: no instruction or hardware fence.
 * The memory clobber keeps loads for the next row behind the preceding
 * output stores. Otherwise the scheduler can start later rows early and
 * extend the live ranges enough to spill the 12-vector ring.
 */
static inline void finish_output_row(void) {
#if defined(__GNUC__) || defined(__clang__)
    __asm__ __volatile__("" ::: "memory");
#endif
}

/* One independent, fully unrolled 5x16 Sobel tile. The two initial
 * horizontal rows are constructed on every call, not supplied as hidden
 * register state by a surrounding streaming loop. Five output rows times
 * two eight-lane halves expose ten Gx FMA chains. Reusing row slots does
 * not introduce a recurrence between output accumulators; the CPU can
 * rename registers across rows. finish_output_row is no hardware fence. */
static inline void store_gradient(int16_t *dst, __m256 value)
{
    __m256 rounded = _mm256_round_ps(value, _MM_FROUND_TO_NEAREST_INT);
    __m256i v = _mm256_cvttps_epi32(rounded);
    _mm_storeu_si128((__m128i *)dst, _mm_packs_epi32(_mm256_castsi256_si128(v),
                                                    _mm256_extracti128_si256(v, 1)));
}

void gradient_microkernel(const float *restrict input, size_t input_stride,
                          int16_t *restrict gx, size_t gx_stride,
                          int16_t *restrict gy, size_t gy_stride) {
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 two = _mm256_set1_ps(2.0f);
    
    __m256 da0, sa0, db0, sb0;
    __m256 da1, sa1, db1, sb1;
    __m256 da2, sa2, db2, sb2;


    horizontal_pair(input, one, two, &da0, &sa0, &db0, &sb0);
    input += input_stride;

    horizontal_pair(input, one, two, &da1, &sa1, &db1, &sb1);
    input += input_stride;

    /* Phase 0: slots [0,1,2] = oldest, middle, newest. */
    horizontal_pair(input, one, two, &da2, &sa2, &db2, &sb2);

    store_gradient(gx, _mm256_fmadd_ps(da1, two, _mm256_fmadd_ps(da0, one, da2)));
    store_gradient(gy, _mm256_sub_ps(sa2, sa0));
    store_gradient(gx + 8, _mm256_fmadd_ps(db1, two, _mm256_fmadd_ps(db0, one, db2)));
    store_gradient(gy + 8, _mm256_sub_ps(sb2, sb0));

    // finish_output_row();
    input += input_stride;
    gx += gx_stride;
    gy += gy_stride;

    /* Phase 1: refill slot 0. Roles become [1,2,0]. */
    horizontal_pair(input, one, two, &da0, &sa0, &db0, &sb0);

    store_gradient(gx, _mm256_fmadd_ps(da2, two, _mm256_fmadd_ps(da1, one, da0)));
    store_gradient(gy, _mm256_sub_ps(sa0, sa1));
    store_gradient(gx + 8, _mm256_fmadd_ps(db2, two, _mm256_fmadd_ps(db1, one, db0)));
    store_gradient(gy + 8, _mm256_sub_ps(sb0, sb1));

    // finish_output_row();
    input += input_stride;
    gx += gx_stride;
    gy += gy_stride;

    /* Phase 2: refill slot 1. Roles become [2,0,1]. */
    horizontal_pair(input, one, two, &da1, &sa1, &db1, &sb1);

    store_gradient(gx, _mm256_fmadd_ps(da0, two, _mm256_fmadd_ps(da2, one, da1)));
    store_gradient(gy, _mm256_sub_ps(sa1, sa2));
    store_gradient(gx + 8, _mm256_fmadd_ps(db0, two, _mm256_fmadd_ps(db2, one, db1)));
    store_gradient(gy + 8, _mm256_sub_ps(sb1, sb2));

    // finish_output_row();
    input += input_stride;
    gx += gx_stride;
    gy += gy_stride;

    /* Phase 3: refill slot 2. Roles return to [0,1,2]. */
    horizontal_pair(input, one, two, &da2, &sa2, &db2, &sb2);

    store_gradient(gx, _mm256_fmadd_ps(da1, two, _mm256_fmadd_ps(da0, one, da2)));
    store_gradient(gy, _mm256_sub_ps(sa2, sa0));
    store_gradient(gx + 8, _mm256_fmadd_ps(db1, two, _mm256_fmadd_ps(db0, one, db2)));
    store_gradient(gy + 8, _mm256_sub_ps(sb2, sb0));

    // finish_output_row();
    input += input_stride;
    gx += gx_stride;
    gy += gy_stride;

    /* Phase 4: refill slot 0. Roles become [1,2,0]. */
    horizontal_pair(input, one, two, &da0, &sa0, &db0, &sb0);

    store_gradient(gx, _mm256_fmadd_ps(da2, two, _mm256_fmadd_ps(da1, one, da0)));
    store_gradient(gy, _mm256_sub_ps(sa0, sa1));
    store_gradient(gx + 8, _mm256_fmadd_ps(db2, two, _mm256_fmadd_ps(db1, one, db0)));
    store_gradient(gy + 8, _mm256_sub_ps(sb0, sb1));

}