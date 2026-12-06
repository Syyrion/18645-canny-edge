#include "canny_stages.h"
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
using uchar = unsigned char;
using std::size_t;

const int TG22 = 13573; // tan(22.5 deg) * 2^15

// Each band owns three aligned magnitude rows with a one-pixel halo.
void nonmax(int boundary_top, int boundary_bottom, int src_cols, int src_rows,
            int stride, const short *dx, const short *dy,
            EdgeWord *map, int pitch, int low_thresh, int high_thresh, short *buffer)
{
    const int row_start = std::max(0, boundary_top - 1);
    const int row_end = std::min(src_rows, boundary_bottom + 1);
    short *mag_prev = buffer + 16;
    short *mag_act = mag_prev + stride;
    short *mag_next = mag_act + stride;
    int j;

    // initial magnitude values
    if (row_start == boundary_top)
        // zero the magnitudes if we're at the top boundary
        memset(mag_next - 1, 0, (src_cols + 2) * sizeof(short));
    else
        mag_next[-1] = mag_next[src_cols] = 0;
    mag_act[-1] = mag_act[src_cols] = 0;
    mag_prev[-1] = mag_prev[src_cols] = 0;

    // constants in registers
    const __m256i v_low = _mm256_set1_epi16(low_thresh);
    const __m256i v_high = _mm256_set1_epi16(high_thresh);
    const __m256i v_ones = _mm256_set1_epi16(-1);
    const __m256i v_tg22 = _mm256_set1_epi16(TG22);

    for (int i = row_start; i <= boundary_bottom; ++i)
    {
        // scroll ring buffer
        std::swap(mag_next, mag_act);
        std::swap(mag_next, mag_prev);

        if (i < row_end)
        {
            // calculate next row magnitudes

            const short *row_dx = dx + (size_t)i * stride;
            const short *row_dy = dy + (size_t)i * stride;

            j = 0;

            for (; j <= src_cols - 16; j += 16) {
                const auto x = _mm256_load_si256((const __m256i *)(row_dx + j));
                const auto y = _mm256_load_si256((const __m256i *)(row_dy + j));
                _mm256_store_si256((__m256i *)(mag_next + j),
                    _mm256_add_epi16(_mm256_abs_epi16(x), _mm256_abs_epi16(y)));
            }
            // scalar for remaining columns
            for (; j < src_cols; ++j)
                mag_next[j] = std::abs((int)row_dx[j]) + std::abs((int)row_dy[j]);

            // at the very beginning we do not have a complete ring
            // buffer of 3 magnitude rows for non-maxima suppression
            if (i <= boundary_top)
                continue;
        }
        else
        {
            // zero the magnitudes if we're at the bottom boundary
            // we don't need to re-zero the value at -1 or src_cols since they never change
            memset(mag_next, 0, src_cols * sizeof(short));
        }

        EdgeWord *row = map + (size_t)i * pitch + 1;
        std::fill_n(row, pitch - 2, EdgeWord{});

        const short *curr_dx = dx + (size_t)(i - 1) * stride;
        const short *curr_dy = dy + (size_t)(i - 1) * stride;

        j = 0;


        for (; j <= src_cols - 16; j += 16)
        {
            const __m256i v_m = _mm256_loadu_si256((const __m256i *)(mag_act + j));
            const __m256i v_cand = _mm256_cmpgt_epi16(v_m, v_low);

            // sparse fast path: most 16-pixel blocks have nothing above the low threshold
            if (_mm256_testz_si256(v_cand, v_cand))
                continue;

            // ---- direction classification (16 lanes) ----
            const __m256i v_dx = _mm256_load_si256((const __m256i *)(curr_dx + j));
            const __m256i v_dy = _mm256_load_si256((const __m256i *)(curr_dy + j));
            const __m256i v_ax = _mm256_abs_epi16(v_dx);
            const __m256i v_ay = _mm256_abs_epi16(v_dy);

            // Sobel on 8-bit input bounds |dx| and |dy| by 1020.
            // mulhi(2*x, TG22) gives floor(x*TG22/32768) exactly.
            // TG22 is odd, so for 0 < x <= 1020 the product cannot be
            // integral after division. At x=y=0 a strict max is impossible.
            const auto twice_x = _mm256_add_epi16(v_ax, v_ax);
            const auto t = _mm256_mulhi_epu16(twice_x, v_tg22);
            const auto is_h = _mm256_xor_si256(_mm256_cmpgt_epi16(v_ay, t), v_ones);
            const auto is_v = _mm256_cmpgt_epi16(v_ay, _mm256_add_epi16(t, twice_x));
            // diagonal sign: all-ones where (dx ^ dy) < 0, i.e. s == -1
            const __m256i neg = _mm256_srai_epi16(_mm256_xor_si256(v_dx, v_dy), 15);

            // ---- neighbour loads (unaligned, +-1 element) ----
            const __m256i act_l = _mm256_loadu_si256((const __m256i *)(mag_act + j - 1));
            const __m256i act_r = _mm256_loadu_si256((const __m256i *)(mag_act + j + 1));
            const __m256i prev_c = _mm256_loadu_si256((const __m256i *)(mag_prev + j));
            const __m256i prev_l = _mm256_loadu_si256((const __m256i *)(mag_prev + j - 1));
            const __m256i prev_r = _mm256_loadu_si256((const __m256i *)(mag_prev + j + 1));
            const __m256i next_c = _mm256_loadu_si256((const __m256i *)(mag_next + j));
            const __m256i next_l = _mm256_loadu_si256((const __m256i *)(mag_next + j - 1));
            const __m256i next_r = _mm256_loadu_si256((const __m256i *)(mag_next + j + 1));

            // horizontal: m > act[k-1] && m >= act[k+1]   (m >= r  <=>  !(r > m))
            const __m256i c_h = _mm256_andnot_si256(_mm256_cmpgt_epi16(act_r, v_m),
                                                    _mm256_cmpgt_epi16(v_m, act_l));
            // vertical: m > prev[k] && m >= next[k]
            const __m256i c_v = _mm256_andnot_si256(_mm256_cmpgt_epi16(next_c, v_m),
                                                    _mm256_cmpgt_epi16(v_m, prev_c));
            // diagonal: m > prev[k-s] && m > next[k+s]
            //   s = +1: prev_l, next_r      s = -1: prev_r, next_l
            const __m256i p_d = _mm256_blendv_epi8(prev_l, prev_r, neg);
            const __m256i n_d = _mm256_blendv_epi8(next_r, next_l, neg);
            const __m256i c_d = _mm256_and_si256(_mm256_cmpgt_epi16(v_m, p_d),
                                                 _mm256_cmpgt_epi16(v_m, n_d));

            // select the condition matching each lane's direction
            const __m256i is_d = _mm256_xor_si256(_mm256_or_si256(is_h, is_v), v_ones);
            __m256i is_max = _mm256_or_si256(_mm256_and_si256(is_h, c_h),
                                             _mm256_or_si256(_mm256_and_si256(is_v, c_v),
                                                             _mm256_and_si256(is_d, c_d)));
            is_max = _mm256_and_si256(is_max, v_cand); // m > low

            const __m256i is_strong = _mm256_and_si256(is_max, _mm256_cmpgt_epi16(v_m, v_high));

            const auto mask = [](const __m256i v) -> std::uint64_t {
                return _pext_u32(_mm256_movemask_epi8(v), 0x55555555u);
            };
            const auto strong = mask(is_strong);
            row[j / 64].strong |= strong << (j % 64);
            row[j / 64].weak |= (mask(is_max) ^ strong) << (j % 64);
        }

        for (; j < src_cols; ++j) {
            const int m = mag_act[j];
            if (m <= low_thresh) continue;
            const int x = std::abs((int)curr_dx[j]);
            const int y = std::abs((int)curr_dy[j]) << 15;
            const int s = (curr_dx[j] ^ curr_dy[j]) < 0 ? -1 : 1;
            const bool peak = y < x * TG22 ? m > mag_act[j-1] && m >= mag_act[j+1]
                : y > x * (TG22 + 65536) ? m > mag_prev[j] && m >= mag_next[j]
                : m > mag_prev[j-s] && m > mag_next[j+s];
            if (peak) {
                EdgeWord &word = row[j / 64];
                (m > high_thresh ? word.strong : word.weak) |= std::uint64_t(1) << (j % 64);
            }
        }
    }
}

// Serial eight-connected flood fill. Later words get their turn in the
// raster scan. Only previously visited words need an explicit revisit.
void hysteresis(EdgeWord *map, int pitch, int height, std::vector<size_t> &pending)
{
    using U = std::uint64_t;
    for (size_t scan = pitch + 1, end = size_t(height + 1) * pitch; scan < end; ++scan) {
        if (!map[scan].strong) continue;
        size_t i = scan;
        for (;;) {
            EdgeWord &w = map[i];
            U edges = w.strong;
            U spread = edges | (edges << 1) | (edges >> 1);
            while (U added = w.weak & spread) {
                w.weak ^= added;
                edges |= added;
                spread |= (added << 1) | (added >> 1);
            }
            w.strong = edges;
            auto promote = [&](size_t j, U mask) {
                const U added = map[j].weak & mask;
                if (added) {
                    map[j].weak ^= added;
                    map[j].strong |= added;
                    if (j <= scan) pending.push_back(j);
                }
            };
            promote(i - pitch, spread);
            promote(i + pitch, spread);
            // The two shifts above cannot carry across a 64-pixel seam.
            if (edges & 1) {
                promote(i - pitch - 1, U(1) << 63);
                promote(i - 1, U(1) << 63);
                promote(i + pitch - 1, U(1) << 63);
            }
            if (edges >> 63) {
                promote(i - pitch + 1, 1);
                promote(i + 1, 1);
                promote(i + pitch + 1, 1);
            }
            if (pending.empty()) break;
            i = pending.back();
            pending.pop_back();
        }
    }
}

void unpack_edges(const EdgeWord *row, int width, uchar *out)
{
    const auto bytes = _mm256_setr_epi64x(0, 0x0101010101010101LL,
                                          0x0202020202020202LL, 0x0303030303030303LL);
    const auto bits = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ULL)); // 80 40 20 10 08 04 02 01
    int x = 0;
    for (; x <= width - 32; x += 32) {
        const auto mask = _mm256_set1_epi32(int(row[x / 64].strong >> (x % 64)));
        const auto expanded = _mm256_shuffle_epi8(mask, bytes);
        _mm256_storeu_si256((__m256i *)(out + x),
            _mm256_cmpeq_epi8(_mm256_and_si256(expanded, bits), bits));
    }
    for (; x < width; ++x)
        out[x] = (row[x / 64].strong >> (x % 64)) & 1 ? 255 : 0;
}
