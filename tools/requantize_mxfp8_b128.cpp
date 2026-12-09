#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace {
constexpr int kGroup = 32;
constexpr int kBlock = 128;
constexpr int kLargestScale = 254;
using Byte = uint8_t;

double magnitude(int code) {
    int exponent = code >> 3;
    int fraction = code & 7;
    return exponent ? std::ldexp(8.0 + fraction, exponent - 10) : std::ldexp(fraction, -9);
}

struct Tables {
    std::array<int, 127> min_scale_shift{};
    std::array<std::array<Byte, 256>, 509> encode{};

    Tables() {
        std::array<double, 127> values{};
        for (int code = 0; code < 127; ++code) {
            values[code] = magnitude(code);
            if (code) {
                int shift = 0;
                while (std::ldexp(448.0, shift - 1) >= values[code]) --shift;
                min_scale_shift[code] = shift;
            }
        }
        for (int shift = -kLargestScale; shift <= kLargestScale; ++shift) {
            auto& table = encode[shift + kLargestScale];
            for (int code = 0; code < 127; ++code) {
                const double x = std::ldexp(values[code], shift);
                const auto it = std::lower_bound(values.begin(), values.end(), x);
                int upper = static_cast<int>(it - values.begin());
                int result = std::min(upper, 126);
                if (upper > 0 && upper < 127) {
                    const double lower_error = x - values[upper - 1];
                    const double upper_error = values[upper] - x;
                    if (lower_error < upper_error || (lower_error == upper_error && (upper & 1))) {
                        result = upper - 1;
                    }
                }
                table[code] = static_cast<Byte>(result);
                table[128 + code] = static_cast<Byte>(result | 128);
            }
        }
    }
};
}

extern "C" int requantize_b128(const Byte* weights, const Byte* scales, size_t rows, size_t cols,
                                Byte* output, Byte* output_scales) {
    static const Tables tables;
    if (cols == 0 || rows == 0 || cols % kGroup) return 1;
    const auto src_stride = cols / kGroup;
    const auto dst_stride = (cols + kBlock - 1) / kBlock;
    for (size_t r = 0; r < rows; r += kBlock) {
        const auto r_end = std::min(rows, r + kBlock);
        for (size_t c = 0; c < cols; c += kBlock) {
            const auto c_end = std::min(cols, c + kBlock);
            int shared_scale = -1;
            for (size_t i = r; i < r_end; ++i) {
                for (size_t j = c; j < c_end; j += kGroup) {
                    const int scale = scales[i * src_stride + j / kGroup];
                    if (scale > kLargestScale) return 2;
                    const Byte* group = weights + i * cols + j;
                    int peak = 0;
                    for (int k = 0; k < kGroup; ++k) {
                        peak = std::max(peak, group[k] & 127);
                    }
                    if (peak == 127) return 3;
                    if (peak) shared_scale = std::max(shared_scale, scale + tables.min_scale_shift[peak]);
                }
            }
            if (shared_scale < 0) shared_scale = 0;
            output_scales[(r / kBlock) * dst_stride + c / kBlock] = static_cast<Byte>(shared_scale);
            for (size_t i = r; i < r_end; ++i) {
                for (size_t j = c; j < c_end; j += kGroup) {
                    const auto shift = scales[i * src_stride + j / kGroup] - shared_scale;
                    const auto& table = tables.encode[shift + kLargestScale];
                    const auto offset = i * cols + j;
                    for (int k = 0; k < kGroup; ++k) output[offset + k] = table[weights[offset + k]];
                }
            }
        }
    }
    return 0;
}
