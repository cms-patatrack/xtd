/*
 * Copyright 2026 European Organization for Nuclear Research (CERN)
 * Authors: Andrea Bocci <andrea.bocci@cern.ch>, Aurora Perego <aurora.perego@cern.ch>, Simone Balducci <simone.balducci@cern.ch>, Patrick Kopper <patrick.kopper@cern.ch>
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include <concepts>
#include <cmath>

#include <cstdint>   // For uint16_t
#include <type_traits>
#include <bit>       // For std::bit_cast
#include <ostream>

#include "xtd/internal/defines.h"
#include "xtd/internal/float16_impl.h"

#if defined(XTD_TARGET_CUDA)
#include <cuda_fp16.h>
#elif defined(XTD_TARGET_HIP)
#include <hip/hip_fp16.h>
// HIP does not provide __double2half() (checked up to ROCm 10.2), so define it here.
// The check below only detects a macro: if a future version provides it as a function, it will clash.
#if defined(__HIP_PLATFORM_AMD__) && !defined(__double2half)
__device__ inline __half __double2half(double d) {
  return static_cast<__half>(d);
}
#endif
#elif defined(XTD_TARGET_SYCL)
#include <sycl/sycl.hpp>
#endif

namespace xtd {
  class float16_t {
  public:
    constexpr float16_t() noexcept = default;
    constexpr float16_t(const float16_t&) noexcept = default;
    constexpr float16_t(float16_t&&) noexcept = default;
    constexpr float16_t& operator=(const float16_t&) noexcept = default;
    constexpr float16_t& operator=(float16_t&&) noexcept = default;
    ~float16_t() noexcept = default;

    /* ========================================================================
       * CONSTRUCTOR
       *
       * The conversions from float, double and the other arithmetic types are implicit, so that
       * xtd::float16_t can be used in place of float in existing code. Note that this differs from
       * the C++23 std::float16_t, where the conversion from float or double must be explicit.
       * ===================================================================== */
    XTD_DEVICE_FUNCTION constexpr inline float16_t(float f) noexcept
#if defined(XTD_TARGET_CUDA)
        // CUDA device code
        : bits_(__half_as_ushort(__float2half(f))){}
#elif defined(XTD_TARGET_HIP)
        // HIP/ROCm device code
        : bits_(__half_as_ushort(__float2half(f))){}
#elif defined(XTD_TARGET_SYCL)
        // SYCL device code
        : bits_(sycl::bit_cast<uint16_t>(static_cast<sycl::half>(f))){}
#else
#if defined(XTD_HAS_STDFLOAT16)
        // standard C/C++ code
        : bits_(std::bit_cast<uint16_t>(static_cast<xtd::detail::float16_t>(f))){}
#else
        // c++20 and below fallback
        : bits_(xtd::detail::float_to_half(std::bit_cast<std::uint32_t>(f))) {
    }
#endif
#endif

          XTD_DEVICE_FUNCTION constexpr inline float16_t(double d) noexcept
#if defined(XTD_TARGET_CUDA)
        // CUDA device code
        : bits_(__half_as_ushort(__double2half(d))){}
#elif defined(XTD_TARGET_HIP)
        // HIP/ROCm device code
        : bits_(__half_as_ushort(__double2half(d))){}
#elif defined(XTD_TARGET_SYCL)
        // SYCL device code
        : bits_(sycl::bit_cast<uint16_t>(static_cast<sycl::half>(d))){}
#else
#if defined(XTD_HAS_STDFLOAT16)
        // standard C/C++ code
        : bits_(std::bit_cast<uint16_t>(static_cast<xtd::detail::float16_t>(d))){}
#elif defined(__FLT16_MANT_DIG__)
        : bits_(std::bit_cast<uint16_t>(static_cast<_Float16>(d))){}
#else
        // c++20 and below fallback
        : bits_(double_to_half(std::bit_cast<std::uint64_t>(d))) {
    }
#endif
#endif

          template <typename T>
            requires std::convertible_to<T, float> && (!std::same_as<std::decay_t<T>, float>) &&
                     (!std::same_as<std::decay_t<T>, float16_t>)
          XTD_DEVICE_FUNCTION constexpr inline float16_t(T val) noexcept
        : float16_t(static_cast<float>(val)) {
    }

    /* ========================================================================
       * CONVERTOR
       * ===================================================================== */
    XTD_DEVICE_FUNCTION constexpr inline operator float() const noexcept {
#if defined(XTD_TARGET_CUDA)
      // CUDA device code
      return __half2float(__ushort_as_half(bits_));
#elif defined(XTD_TARGET_HIP)
      // HIP/ROCm device code
      return __half2float(__ushort_as_half(bits_));
#elif defined(XTD_TARGET_SYCL)
      // SYCL device code
      return static_cast<float>(sycl::bit_cast<sycl::half>(bits_));
#else
#if defined(XTD_HAS_STDFLOAT16)
      // standard C/C++ code
      return static_cast<float>(std::bit_cast<xtd::detail::float16_t>(bits_));
#else
      // c++20 and below fallback
      return std::bit_cast<float>(xtd::detail::half_to_float(bits_));
#endif
#endif
    }

    /* ========================================================================
       * COMPATIBILITY CONSTRUCTOR FROM VENDOR
       *
       * The conversions from and to the vendor types (__half for CUDA and HIP, sycl::half for SYCL)
       * are available only in device code.
       * ===================================================================== */
    // NON-EXPLICIT constructor allows implicit conversion from xtd::detail::float16_t (_Float16)
#if defined(XTD_TARGET_CUDA)
    // CUDA device code
    XTD_DEVICE_FUNCTION constexpr inline float16_t(::__half f) noexcept : bits_(__half_as_ushort(f)) {
    }
#elif defined(XTD_TARGET_HIP)
    // HIP/ROCm device code
    XTD_DEVICE_FUNCTION constexpr inline float16_t(::__half f) noexcept : bits_(__half_as_ushort(f)) {
    }
#elif defined(XTD_TARGET_SYCL)
    // SYCL device code
    XTD_DEVICE_FUNCTION constexpr inline float16_t(sycl::half f) noexcept : bits_(sycl::bit_cast<std::uint16_t>(f)) {
    }
#endif

#if defined(XTD_HAS_STDFLOAT16)
    // C++23 standard float16_t
    XTD_DEVICE_FUNCTION constexpr inline float16_t(xtd::detail::float16_t f) noexcept
        : bits_(std::bit_cast<std::uint16_t>(f)) {
    }
#elif defined(__FLT16_MANT_DIG__) && !defined(__NVCC__)
    // Core C23 / GNU extension native _Float16
    XTD_DEVICE_FUNCTION constexpr inline float16_t(_Float16 f) noexcept : bits_(std::bit_cast<std::uint16_t>(f)) {
    }
#endif

    /* ========================================================================
       * COMPATIBILITY CONVERTER TO VENDOR
       * ===================================================================== */
#if defined(XTD_TARGET_CUDA)
    // CUDA device code
    XTD_DEVICE_FUNCTION constexpr inline operator ::__half() const noexcept {
      return __ushort_as_half(bits_);
    }
#elif defined(XTD_TARGET_HIP)
    // HIP/ROCm device code
    XTD_DEVICE_FUNCTION constexpr inline operator ::__half() const noexcept {
      return __ushort_as_half(bits_);
    }
#elif defined(XTD_TARGET_SYCL)
    // SYCL device code
    XTD_DEVICE_FUNCTION constexpr inline operator sycl::half() const noexcept {
      return sycl::bit_cast<sycl::half>(bits_);
    }
#endif
#if defined(XTD_HAS_STDFLOAT16)
    // standard C/C++ code
    XTD_DEVICE_FUNCTION constexpr inline operator xtd::detail::float16_t() const noexcept {
      return std::bit_cast<xtd::detail::float16_t>(bits_);
    }
#endif

    /* ========================================================================
       * UNARY OPERATORS
       * ===================================================================== */
    XTD_DEVICE_FUNCTION constexpr inline float16_t operator+() const noexcept {
      return *this;
    }
    XTD_DEVICE_FUNCTION constexpr inline float16_t operator-() const noexcept {
      float16_t res = *this;
      res.bits_ ^= 0x8000;
      return res;
    }

    /* ========================================================================
       * ARITHMETIC OPERATORS
       * ===================================================================== */
    XTD_DEVICE_FUNCTION constexpr inline float16_t operator+(float16_t rhs) const noexcept {
#if defined(XTD_TARGET_CUDA)
      return __hadd(static_cast<::__half>(*this), static_cast<::__half>(rhs));
#elif defined(XTD_TARGET_HIP)
      return __hadd(static_cast<::__half>(*this), static_cast<::__half>(rhs));
#elif defined(XTD_TARGET_SYCL)
      return static_cast<sycl::half>(*this) + static_cast<sycl::half>(rhs);
#else
#if defined(XTD_HAS_STDFLOAT16)
      return static_cast<xtd::detail::float16_t>(*this) + static_cast<xtd::detail::float16_t>(rhs);
#else
      return static_cast<float>(*this) + static_cast<float>(rhs);
#endif
#endif
    }

    XTD_DEVICE_FUNCTION constexpr inline float16_t operator-(float16_t rhs) const noexcept {
#if defined(XTD_TARGET_CUDA)
      return __hsub(static_cast<::__half>(*this), static_cast<::__half>(rhs));
#elif defined(XTD_TARGET_HIP)
      return __hsub(static_cast<::__half>(*this), static_cast<::__half>(rhs));
#elif defined(XTD_TARGET_SYCL)
      return static_cast<sycl::half>(*this) - static_cast<sycl::half>(rhs);
#else
#if defined(XTD_HAS_STDFLOAT16)
      return static_cast<xtd::detail::float16_t>(*this) - static_cast<xtd::detail::float16_t>(rhs);
#else
      return static_cast<float>(*this) - static_cast<float>(rhs);
#endif
#endif
    }

    XTD_DEVICE_FUNCTION constexpr inline float16_t operator*(float16_t rhs) const noexcept {
#if defined(XTD_TARGET_CUDA)
      return __hmul(static_cast<::__half>(*this), static_cast<::__half>(rhs));
#elif defined(XTD_TARGET_HIP)
      return __hmul(static_cast<::__half>(*this), static_cast<::__half>(rhs));
#elif defined(XTD_TARGET_SYCL)
      return static_cast<sycl::half>(*this) * static_cast<sycl::half>(rhs);
#else
#if defined(XTD_HAS_STDFLOAT16)
      return static_cast<xtd::detail::float16_t>(*this) * static_cast<xtd::detail::float16_t>(rhs);
#else
      return static_cast<float>(*this) * static_cast<float>(rhs);
#endif
#endif
    }

    XTD_DEVICE_FUNCTION constexpr inline float16_t operator/(float16_t rhs) const noexcept {
#if defined(XTD_TARGET_CUDA)
      return __hdiv(static_cast<::__half>(*this), static_cast<::__half>(rhs));
#elif defined(XTD_TARGET_HIP)
      return __hdiv(static_cast<::__half>(*this), static_cast<::__half>(rhs));
#elif defined(XTD_TARGET_SYCL)
      return static_cast<sycl::half>(*this) / static_cast<sycl::half>(rhs);
#else
#if defined(XTD_HAS_STDFLOAT16)
      return static_cast<xtd::detail::float16_t>(*this) / static_cast<xtd::detail::float16_t>(rhs);
#else
      return static_cast<float>(*this) / static_cast<float>(rhs);
#endif
#endif
    }

    XTD_DEVICE_FUNCTION constexpr inline float16_t& operator+=(float16_t rhs) noexcept {
      *this = *this + rhs;
      return *this;
    }
    XTD_DEVICE_FUNCTION constexpr inline float16_t& operator-=(float16_t rhs) noexcept {
      *this = *this - rhs;
      return *this;
    }
    XTD_DEVICE_FUNCTION constexpr inline float16_t& operator*=(float16_t rhs) noexcept {
      *this = *this * rhs;
      return *this;
    }
    XTD_DEVICE_FUNCTION constexpr inline float16_t& operator/=(float16_t rhs) noexcept {
      *this = *this / rhs;
      return *this;
    }

    /* ========================================================================
       * TEMPLATED ARITHMETIC OPERATORS
       * ===================================================================== */
    template <typename L, typename R>
      requires(std::is_same_v<L, float16_t> && std::is_arithmetic_v<R>) ||
              (std::is_arithmetic_v<L> && std::is_same_v<R, float16_t>)
    XTD_DEVICE_FUNCTION friend constexpr inline auto operator+(L lhs, R rhs) noexcept {
      using T = mixed_type_t<L, R>;
      return convert<T>(lhs) + convert<T>(rhs);
    }

    template <typename L, typename R>
      requires(std::is_same_v<L, float16_t> && std::is_arithmetic_v<R>) ||
              (std::is_arithmetic_v<L> && std::is_same_v<R, float16_t>)
    XTD_DEVICE_FUNCTION friend constexpr inline auto operator*(L lhs, R rhs) noexcept {
      using T = mixed_type_t<L, R>;
      return convert<T>(lhs) * convert<T>(rhs);
    }

    template <typename L, typename R>
      requires(std::is_same_v<L, float16_t> && std::is_arithmetic_v<R>) ||
              (std::is_arithmetic_v<L> && std::is_same_v<R, float16_t>)
    XTD_DEVICE_FUNCTION friend constexpr inline auto operator-(L lhs, R rhs) noexcept {
      using T = mixed_type_t<L, R>;
      return convert<T>(lhs) - convert<T>(rhs);
    }

    template <typename L, typename R>
      requires(std::is_same_v<L, float16_t> && std::is_arithmetic_v<R>) ||
              (std::is_arithmetic_v<L> && std::is_same_v<R, float16_t>)
    XTD_DEVICE_FUNCTION friend constexpr inline auto operator/(L lhs, R rhs) noexcept {
      using T = mixed_type_t<L, R>;
      return convert<T>(lhs) / convert<T>(rhs);
    }

    /* ========================================================================
       * COMPARISON OPERATORS
       * ===================================================================== */
    XTD_DEVICE_FUNCTION constexpr inline bool operator==(const float16_t& rhs) const noexcept {
      return not is_nan(bits_) and not is_nan(rhs.bits_) and to_ordered_int(bits_) == to_ordered_int(rhs.bits_);
    }
    XTD_DEVICE_FUNCTION constexpr inline bool operator!=(const float16_t& rhs) const noexcept {
      return not(*this == rhs);
    }
    XTD_DEVICE_FUNCTION constexpr inline bool operator<(const float16_t& rhs) const noexcept {
      return not is_nan(bits_) and not is_nan(rhs.bits_) and to_ordered_int(bits_) < to_ordered_int(rhs.bits_);
    }
    XTD_DEVICE_FUNCTION constexpr inline bool operator<=(const float16_t& rhs) const noexcept {
      return not is_nan(bits_) and not is_nan(rhs.bits_) and to_ordered_int(bits_) <= to_ordered_int(rhs.bits_);
    }
    XTD_DEVICE_FUNCTION constexpr inline bool operator>(const float16_t& rhs) const noexcept {
      return rhs < *this;
    }
    XTD_DEVICE_FUNCTION constexpr inline bool operator>=(const float16_t& rhs) const noexcept {
      return rhs <= *this;
    }

    /* ========================================================================
       * TEMPLATED COMPARISON OPERATORS
       *
       * Mixed-type operations follow the usual arithmetic conversions of the C++23 std::float16_t.
       *   - with an integer operand, the integer is converted to float16_t, and the result is a float16_t
       *   - with a floating-point operand (float, double, long double), the float16_t value is converted
       *     to that type, and the result has that type
       * ===================================================================== */
    template <typename L, typename R>
      requires(std::is_same_v<L, float16_t> && std::is_arithmetic_v<R>) ||
              (std::is_arithmetic_v<L> && std::is_same_v<R, float16_t>)
    XTD_DEVICE_FUNCTION friend constexpr inline bool operator==(L lhs, R rhs) noexcept {
      using T = mixed_type_t<L, R>;
      return convert<T>(lhs) == convert<T>(rhs);
    }

    template <typename L, typename R>
      requires(std::is_same_v<L, float16_t> && std::is_arithmetic_v<R>) ||
              (std::is_arithmetic_v<L> && std::is_same_v<R, float16_t>)
    XTD_DEVICE_FUNCTION friend constexpr inline bool operator!=(L lhs, R rhs) noexcept {
      using T = mixed_type_t<L, R>;
      return convert<T>(lhs) != convert<T>(rhs);
    }

    template <typename L, typename R>
      requires(std::is_same_v<L, float16_t> && std::is_arithmetic_v<R>) ||
              (std::is_arithmetic_v<L> && std::is_same_v<R, float16_t>)
    XTD_DEVICE_FUNCTION friend constexpr inline bool operator<(L lhs, R rhs) noexcept {
      using T = mixed_type_t<L, R>;
      return convert<T>(lhs) < convert<T>(rhs);
    }

    template <typename L, typename R>
      requires(std::is_same_v<L, float16_t> && std::is_arithmetic_v<R>) ||
              (std::is_arithmetic_v<L> && std::is_same_v<R, float16_t>)
    XTD_DEVICE_FUNCTION friend constexpr inline bool operator>(L lhs, R rhs) noexcept {
      using T = mixed_type_t<L, R>;
      return convert<T>(lhs) > convert<T>(rhs);
    }

    template <typename L, typename R>
      requires(std::is_same_v<L, float16_t> && std::is_arithmetic_v<R>) ||
              (std::is_arithmetic_v<L> && std::is_same_v<R, float16_t>)
    XTD_DEVICE_FUNCTION friend constexpr inline bool operator<=(L lhs, R rhs) noexcept {
      using T = mixed_type_t<L, R>;
      return convert<T>(lhs) <= convert<T>(rhs);
    }

    template <typename L, typename R>
      requires(std::is_same_v<L, float16_t> && std::is_arithmetic_v<R>) ||
              (std::is_arithmetic_v<L> && std::is_same_v<R, float16_t>)
    XTD_DEVICE_FUNCTION friend constexpr inline bool operator>=(L lhs, R rhs) noexcept {
      using T = mixed_type_t<L, R>;
      return convert<T>(lhs) >= convert<T>(rhs);
    }

    /* ========================================================================
       * UTILITIES
       * ===================================================================== */
    friend std::ostream& operator<<(std::ostream& os, float16_t const& c) {
      return os << static_cast<float>(c);
    }

  private:
    template <typename L, typename R>
    using mixed_type_t = std::conditional_t<std::is_same_v<L, float16_t>,
                                            std::conditional_t<std::is_integral_v<R>, float16_t, R>,
                                            std::conditional_t<std::is_integral_v<L>, float16_t, L>>;

    template <typename T, typename U>
    XTD_DEVICE_FUNCTION constexpr static inline T convert(U value) noexcept {
      if constexpr (std::is_same_v<U, float16_t> and not std::is_same_v<T, float16_t>) {
        return static_cast<T>(static_cast<float>(value));
      } else {
        return static_cast<T>(value);
      }
    }

    XTD_DEVICE_FUNCTION constexpr static inline bool is_nan(std::uint16_t u) noexcept {
      return (u & 0x7fff) > 0x7c00;
    }

    // Left uninitialised by the default constructor
    uint16_t bits_;

    XTD_DEVICE_FUNCTION constexpr static inline std::int16_t to_ordered_int(std::uint16_t u) noexcept {
      u = (u == 0x8000) ? 0 : u;  // Handling signed zero
      return (0x8000 & u) ? static_cast<std::int16_t>(0x8000 - u)
                          : static_cast<std::int16_t>(u);  // Converting sign-magnitude to two's complement
    }

    XTD_DEVICE_FUNCTION constexpr inline std::uint16_t double_to_half(const std::uint64_t d) noexcept {
      using namespace xtd::detail;

      static_assert(sizeof(double) == sizeof(uint64_t));

      const std::uint64_t d_s_mask = 0x8000000000000000ULL;
      const std::uint64_t d_e_mask = 0x7ff0000000000000ULL;
      const std::uint64_t d_m_mask = 0x000fffffffffffffULL;
      const std::uint64_t d_m_hidden_bit = 0x0010000000000000ULL;
      const std::uint64_t d_snan_mask = 0x7ff8000000000000ULL;
      const std::uint32_t d_e_pos = 0x00000034;
      const std::uint32_t h_e_pos = 0x0000000a;
      const std::uint32_t h_e_mask = 0x00007c00;
      const std::uint32_t h_snan_mask = 0x00007e00;
      const std::uint32_t h_e_max_value = 0x0000001e;
      const std::uint32_t d_h_s_pos_offset = 0x00000030;
      const std::uint32_t d_h_bias_offset = 0x000003f0;
      const std::uint32_t d_h_m_pos_offset = 0x0000002a;
      const std::uint32_t h_nan_min = 0x00007c01;
      const std::uint32_t d_h_e_biased_flag = 0x0000040e;

      const std::uint64_t d_s = (d & d_s_mask);
      const std::uint64_t d_e = (d & d_e_mask);
      const std::uint16_t h_s = static_cast<std::uint16_t>(d_s >> d_h_s_pos_offset);
      const std::uint64_t d_m = (d & d_m_mask);
      const std::uint32_t d_e_amount = static_cast<std::uint32_t>(d_e >> d_e_pos);
      const std::uint32_t d_e_half_bias = (d_e_amount - d_h_bias_offset);
      const std::uint64_t d_snan = (d & d_snan_mask);

      // Denormal shift calculation capped to prevent shift overflow (round to nearest, ties to even)
      const std::uint32_t raw_denorm_sa = (1 - d_e_half_bias);
      const std::uint32_t is_sa_overflow_msb = (11 - raw_denorm_sa);
      // Clamp the shift to 11 also for normal values, where raw_denorm_sa wraps around: the denormal
      // result is discarded for them, but shifting by 32 or more bits is undefined behaviour.
      const std::uint32_t denorm_sa_clamped = (raw_denorm_sa > 11) ? 11 : raw_denorm_sa;

      const std::uint64_t d_m_with_hidden = (d_m | d_m_hidden_bit);
      const std::uint32_t denorm_total_shift = d_h_m_pos_offset + denorm_sa_clamped;
      const std::uint64_t denorm_bias = (1ULL << (denorm_total_shift - 1)) - 1ULL;
      const std::uint32_t denorm_lsb = static_cast<std::uint32_t>((d_m_with_hidden >> denorm_total_shift) & 1ULL);
      const std::uint32_t h_m_denorm_calc =
          static_cast<std::uint32_t>((d_m_with_hidden + denorm_bias + denorm_lsb) >> denorm_total_shift);
      const std::uint32_t h_m_denorm = _uint32_sels(is_sa_overflow_msb, 0, h_m_denorm_calc);

      // Normal rounding (round to nearest, ties to even)
      const std::uint64_t norm_lsb = (d_m >> d_h_m_pos_offset) & 1ULL;
      const std::uint64_t d_m_rounded = (d_m + 0x000001ffffffffffULL + norm_lsb);
      const std::uint64_t d_m_rounded_overflow = (d_m_rounded & d_m_hidden_bit);

      const std::uint32_t m_nan = static_cast<std::uint32_t>(d_m >> d_h_m_pos_offset);
      const std::uint32_t h_em_nan = (h_e_mask | m_nan);
      const std::uint32_t h_e_norm_overflow_offset = (d_e_half_bias + 1);
      const std::uint32_t h_e_norm_overflow = (h_e_norm_overflow_offset << h_e_pos);
      const std::uint32_t h_e_norm = (d_e_half_bias << h_e_pos);
      const std::uint32_t h_m_norm = static_cast<std::uint32_t>(d_m_rounded >> d_h_m_pos_offset);
      const std::uint32_t h_em_norm = (h_e_norm | h_m_norm);

      const std::uint32_t is_h_ndenorm_msb = (d_h_bias_offset - d_e_amount);
      const std::uint32_t is_d_e_flagged_msb = (d_h_e_biased_flag - d_e_half_bias);
      const std::uint32_t is_h_denorm_msb = (~is_h_ndenorm_msb);
      const std::uint32_t is_d_m_eqz_msb = static_cast<std::uint32_t>((d_m - 1ULL) >> 32);
      const std::uint32_t is_h_nan_eqz_msb = (m_nan - 1);
      const std::uint32_t is_d_inf_msb = (is_d_e_flagged_msb & is_d_m_eqz_msb);
      const std::uint32_t is_d_nan_underflow_msb = (is_d_e_flagged_msb & is_h_nan_eqz_msb);
      const std::uint32_t is_e_overflow_msb = (h_e_max_value - d_e_half_bias) & ~is_d_e_flagged_msb;
      const std::uint32_t is_h_inf_msb = (is_e_overflow_msb | is_d_inf_msb);
      const std::uint32_t is_d_nsnan_msb = static_cast<std::uint32_t>((d_snan - d_snan_mask) >> 32);
      const std::uint32_t is_m_norm_overflow_msb = static_cast<std::uint32_t>(-(d_m_rounded_overflow >> 52));
      const std::uint32_t is_d_snan_msb = (~is_d_nsnan_msb);

      const std::uint32_t h_em_overflow_result = _uint32_sels(is_m_norm_overflow_msb, h_e_norm_overflow, h_em_norm);
      const std::uint32_t h_em_nan_result = _uint32_sels(is_d_e_flagged_msb, h_em_nan, h_em_overflow_result);
      const std::uint32_t h_em_nan_underflow_result = _uint32_sels(is_d_nan_underflow_msb, h_nan_min, h_em_nan_result);
      const std::uint32_t h_em_inf_result = _uint32_sels(is_h_inf_msb, h_e_mask, h_em_nan_underflow_result);
      const std::uint32_t h_em_denorm_result = _uint32_sels(is_h_denorm_msb, h_m_denorm, h_em_inf_result);
      const std::uint32_t h_em_snan_result = _uint32_sels(is_d_snan_msb, h_snan_mask, h_em_denorm_result);
      const std::uint32_t h_result = (h_s | h_em_snan_result);
      return static_cast<std::uint16_t>(h_result);
    }
  };
}  // namespace xtd

// Make std::numeric_limits<xtd::float16_t> specialisation available wherever the type is
#include "xtd/internal/limits.h"
