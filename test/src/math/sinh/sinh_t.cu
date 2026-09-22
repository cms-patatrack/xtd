/*
 * Copyright 2026 European Organization for Nuclear Research (CERN)
 * Authors: Andrea Bocci <andrea.bocci@cern.ch>, Aurora Perego <aurora.perego@cern.ch>
 * SPDX-License-Identifier: MPL-2.0
 */

// Catch2 headers
#define CATCH_CONFIG_NO_POSIX_SIGNALS
#include <catch.hpp>

// xtd headers
#include "xtd/math/sinh.h"

// test headers
#include "common/cuda/platform.h"
#include "common/cuda/validate.h"
#include "mpfr_sinh.h"

constexpr int ulps_half = 1;
constexpr int ulps_single = 3;
constexpr int ulps_double = 2;

TEST_CASE("xtd::sinh", "[sinh][cuda]") {
  const auto& platform = test::cuda::platform();
  DYNAMIC_SECTION("CUDA platform: " << platform.name()) {
    for (const auto& device : platform.devices()) {
      DYNAMIC_SECTION("CUDA device " << device.index() << ": " << device.name()) {
        SECTION("xtd::float16_t xtd::sinh(xtd::float16_t)") {
          validate<xtd::float16_t, xtd::float16_t, xtd::sinh, mpfr_sinhf16>(device, ulps_half);
        }

        SECTION("float xtd::sinh(float)") {
          validate<float, float, xtd::sinh, mpfr_sinhf>(device, ulps_single);
        }

        SECTION("double xtd::sinh(double)") {
          validate<double, double, xtd::sinh, mpfr_sinh>(device, ulps_double);
        }

        SECTION("double xtd::sinh(int)") {
          validate<double, int, xtd::sinh, mpfr_sinh>(device, ulps_double);
        }

        SECTION("xtd::float16_t xtd::sinhf16(xtd::float16_t)") {
          validate<xtd::float16_t, xtd::float16_t, xtd::sinhf16, mpfr_sinhf16>(device, ulps_half);
        }

        SECTION("float xtd::sinhf(float)") {
          validate<float, float, xtd::sinhf, mpfr_sinhf>(device, ulps_single);
        }

        SECTION("float xtd::sinhf(double)") {
          validate<float, double, xtd::sinhf, mpfr_sinhf>(device, ulps_single);
        }

        SECTION("float xtd::sinhf(int)") {
          validate<float, int, xtd::sinhf, mpfr_sinhf>(device, ulps_single);
        }
      }
    }
  }
}
