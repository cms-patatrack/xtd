/*
 * Copyright 2026 European Organization for Nuclear Research (CERN)
 * Authors: Andrea Bocci <andrea.bocci@cern.ch>, Aurora Perego <aurora.perego@cern.ch>
 * SPDX-License-Identifier: MPL-2.0
 */

// C++ standard headers
#include <cmath>
#include <vector>

// Catch2 headers
#include <catch.hpp>

// xtd headers
#include "xtd/math/expm1.h"

// test headers
#include "common/cpu/device.h"
#include "common/cpu/validate.h"
#include "mpfr_expm1.h"

constexpr int ulps_half = 1;
constexpr int ulps_single = 1;
constexpr int ulps_double = 1;

TEST_CASE("xtd::expm1", "[expm1][cpu]") {
  const auto& device = test::cpu::device();
  DYNAMIC_SECTION("CPU: " << device.name()) {
    SECTION("xtd::float16_t xtd::expm1(xtd::float16_t)") {
      validate<xtd::float16_t, xtd::float16_t, xtd::expm1, mpfr_expm1f16>(device, ulps_half);
    }

    SECTION("float xtd::expm1(float)") {
      validate<float, float, xtd::expm1, mpfr_expm1f>(device, ulps_single);
    }

    SECTION("double xtd::expm1(double)") {
      validate<double, double, xtd::expm1, mpfr_expm1>(device, ulps_double);
    }

    SECTION("double xtd::expm1(int)") {
      validate<double, int, xtd::expm1, mpfr_expm1>(device, ulps_double);
    }

    SECTION("xtd::float16_t xtd::expm1f16(xtd::float16_t)") {
      validate<xtd::float16_t, xtd::float16_t, xtd::expm1f16, mpfr_expm1f16>(device, ulps_half);
    }

    SECTION("float xtd::expm1f(float)") {
      validate<float, float, xtd::expm1f, mpfr_expm1f>(device, ulps_single);
    }

    SECTION("float xtd::expm1f(double)") {
      validate<float, double, xtd::expm1f, mpfr_expm1f>(device, ulps_single);
    }

    SECTION("float xtd::expm1f(int)") {
      validate<float, int, xtd::expm1f, mpfr_expm1f>(device, ulps_single);
    }
  }
}
