// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <ATen/core/Tensor.h>
#include <ATen/ops/bitwise_and.h>
#include <ATen/ops/index_select.h>
#include <ATen/ops/sort.h>

#include <cstdint>
#include <tuple>

namespace op_plugin::integer_argsort {

inline bool can_use(const at::Tensor& input, int64_t dim) {
    return (dim == 0 || dim == -1) && input.dim() == 1 &&
           input.layout() == at::kStrided && input.is_contiguous() &&
           input.numel() >= 32768 && input.numel() <= 262144 &&
           !input.has_names() &&
           (input.scalar_type() == at::kInt || input.scalar_type() == at::kLong);
}

inline at::Tensor sort_digit(const at::Tensor& digit, bool descending) {
    // Every radix digit is exactly representable in FP32. Stable passes keep
    // the ordering established by all less significant digits.
    return std::get<1>(at::sort(digit.to(at::kFloat), true, 0, descending));
}

inline at::Tensor sort_indices(const at::Tensor& input, bool descending) {
    const bool is_long = input.scalar_type() == at::kLong;
    const int64_t bits = is_long ? 22 : 16;
    const int64_t mask = (int64_t{1} << bits) - 1;
    at::Tensor order = sort_digit(at::bitwise_and(input, mask), descending);

    if (is_long) {
        const auto shifted = at::index_select(input, 0, order).__rshift__(bits);
        const auto middle = at::bitwise_and(shifted, mask);
        order = at::index_select(order, 0, sort_digit(middle, descending));
    }

    // The last digit remains signed. Masking it would sort negative integers
    // after nonnegative integers in ascending order.
    const int64_t high_shift = is_long ? 2 * bits : bits;
    const auto high = at::index_select(input, 0, order).__rshift__(high_shift);
    return at::index_select(order, 0, sort_digit(high, descending));
}

} // namespace op_plugin::integer_argsort
