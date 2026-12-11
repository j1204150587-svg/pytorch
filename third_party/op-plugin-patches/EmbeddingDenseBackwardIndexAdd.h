#pragma once

#include <ATen/Context.h>
#include <ATen/core/Tensor.h>
#include <ATen/ops/zeros.h>
#include <cstdio>
#include <cstdlib>
#include "torch_npu/csrc/core/npu/NpuVariables.h"

namespace op_plugin::embedding_index_add_trial {

inline bool enabled()
{
    static const bool value = [] {
        const char* env = std::getenv("TORCH_NPU_EXPERIMENT_EMBEDDING_GRAD_INDEX_ADD");
        return env != nullptr && env[0] == '1' && env[1] == '\0';
    }();
    return value;
}

inline bool supports(
    const at::Tensor& grad, const at::Tensor& indices, int64_t rows,
    int64_t padding_idx, bool scale_grad_by_freq)
{
    if (!enabled() || at::globalContext().deterministicAlgorithms() ||
        c10_npu::GetSocVersion() != c10_npu::SocVersion::Ascend910_9362 ||
        padding_idx != -1 || scale_grad_by_freq || rows < 1024 || rows > 131072 ||
        grad.scalar_type() != at::kBFloat16 || indices.scalar_type() != at::kLong ||
        grad.device() != indices.device() || grad.layout() != at::kStrided ||
        indices.layout() != at::kStrided || !grad.is_contiguous() || !indices.is_contiguous() ||
        grad.has_names() || indices.has_names() || grad.dim() < 2 ||
        grad.sizes().slice(0, grad.dim() - 1) != indices.sizes()) {
        return false;
    }
    const auto width = grad.size(-1);
    return width >= 8 && width <= 64 && width % 8 == 0 &&
           indices.numel() >= 262144 && grad.numel() <= 67108864;
}

inline at::Tensor accumulate(const at::Tensor& grad, const at::Tensor& indices, int64_t rows)
{
    static const bool audit = [] {
        const char* env = std::getenv("TORCH_NPU_EXPERIMENT_EMBEDDING_GRAD_AUDIT");
        return env != nullptr && env[0] == '1' && env[1] == '\0';
    }();
    const auto width = grad.size(-1);
    if (audit) {
        std::fprintf(stderr, "EMBEDDING_GRAD_INDEX_ADD_HIT rows=%lld indices=%lld width=%lld\n",
            static_cast<long long>(rows), static_cast<long long>(indices.numel()),
            static_cast<long long>(width));
    }
    auto result = at::zeros({rows, width}, grad.options().dtype(at::kFloat));
    result.index_add_(0, indices.reshape({-1}), grad.reshape({-1, width}).to(at::kFloat));
    return result.to(grad.scalar_type());
}

}  // namespace op_plugin::embedding_index_add_trial
