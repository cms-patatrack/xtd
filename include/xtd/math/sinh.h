/*
 * Copyright 2026 European Organization for Nuclear Research (CERN)
 * Authors: Andrea Bocci <andrea.bocci@cern.ch>, Aurora Perego <aurora.perego@cern.ch>, Simone Balducci <simone.balducci@cern.ch>, Patrick Kopper <patrick.kopper@cern.ch>
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include <concepts>
#include <cmath>

#include "xtd/internal/concepts.h"
#include "xtd/internal/defines.h"

namespace xtd {

  /* Computes the hyperbolic sine of arg, in half precision.
   */
  XTD_DEVICE_FUNCTION inline constexpr float16_t sinh(float16_t arg) {
#if defined(XTD_TARGET_CUDA)
    // CUDA device code
    return __float2half(::sinhf(__half2float(arg)));
#elif defined(XTD_TARGET_HIP)
    // HIP/ROCm device code
    return __float2half(::sinhf(__half2float(arg)));
#elif defined(XTD_TARGET_SYCL)
    // SYCL device code
    return sycl::sinh(static_cast<sycl::half>(arg));
#else
    // standard C/C++ code
#if defined(XTD_HAS_STDFLOAT16)
    constexpr bool native = []<typename T>(T) { return requires(T v) { { std::sinh(v) } -> std::same_as<T>; }; }(xtd::detail::float16_t{});
    using math_t = std::conditional_t<native, xtd::detail::float16_t, float>;
#else
    using math_t = float;
#endif
    return std::sinh(static_cast<math_t>(arg));
#endif
  }

  /* Computes the hyperbolic sine of arg, in single precision.
   */
  XTD_DEVICE_FUNCTION inline constexpr float sinh(float arg) {
#if defined(XTD_TARGET_CUDA)
    // CUDA device code
    return ::sinhf(arg);
#elif defined(XTD_TARGET_HIP)
    // HIP/ROCm device code
    return ::sinhf(arg);
#elif defined(XTD_TARGET_SYCL)
    // SYCL device code
    return sycl::sinh(arg);
#else
    // standard C/C++ code
    return ::sinhf(arg);
#endif
  }

  /* Computes the hyperbolic sine of arg, in double precision.
   */
  XTD_DEVICE_FUNCTION inline constexpr double sinh(double arg) {
#if defined(XTD_TARGET_CUDA)
    // CUDA device code
    return ::sinh(arg);
#elif defined(XTD_TARGET_HIP)
    // HIP/ROCm device code
    return ::sinh(arg);
#elif defined(XTD_TARGET_SYCL)
    // SYCL device code
    return sycl::sinh(arg);
#else
    // standard C/C++ code
    return ::sinh(arg);
#endif
  }

  /* Computes the hyperbolic sine of arg, in double precision.
   */
  XTD_DEVICE_FUNCTION inline constexpr double sinh(std::integral auto arg) {
    return xtd::sinh(static_cast<double>(arg));
  }

  /* Computes the hyperbolic sine of arg, in single precision.
   */
  XTD_DEVICE_FUNCTION inline constexpr float sinhf(std::floating_point auto arg) {
    return xtd::sinh(static_cast<float>(arg));
  }
  XTD_DEVICE_FUNCTION inline constexpr float sinhf(std::integral auto arg) {
    return xtd::sinh(static_cast<float>(arg));
  }

  /* Computes the hyperbolic sine of arg, in half precision.
   */
  XTD_DEVICE_FUNCTION inline constexpr float16_t sinhf16(xtd::floating_point auto arg) {
    return xtd::sinh(static_cast<float16_t>(arg));
  }

}  // namespace xtd
