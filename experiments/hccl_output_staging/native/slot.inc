
// Optional scratch space for partitioned collective output. The original
// tensor remains the output of Work and the local source is never rebound.
namespace {
struct PartitionScratch {
    at::Tensor buffer;
    at::Tensor from;
    at::Tensor to;
};

bool nativePartition(const at::Tensor& t)
{
    if (!plainTransportStorage(t) || t.dim() != 1 || t.is_inference() || t.is_nested() ||
        t.is_sparse() || t.scalar_type() != at::kBFloat16 || t.has_names()) {
        return false;
    }
    const auto& ptr = t.storage().data_ptr();
    return t.storage().allocator() == c10_npu::NPUCachingAllocator::get() &&
        ptr.get() == ptr.get_context() && ptr.device() == t.device();
}

PartitionScratch preparePartitionScratch(const at::Tensor& original, const at::Tensor& source,
                                         const at::Tensor& target, int slot, int slots, bool excluded)
{
    static const bool enabled = stageEnvOn("TORCH_NPU_HCCL_STAGE_OUTPUT") &&
        stageEnvOn("TORCH_NPU_HCCL_STAGE_INPUT");
    static const bool audit = stageEnvOn("TORCH_NPU_HCCL_STAGE_AUDIT");
    if (!enabled || excluded || slots != 2 || slot < 0 || slot >= slots ||
        !source.is_same(original) || !nativePartition(source) || !nativePartition(target) ||
        source.device() != target.device() || target.storage_offset() != 0 ||
        (at::GradMode::is_enabled() && (source.requires_grad() || target.requires_grad())) ||
        c10::InferenceMode::is_enabled() || source.numel() <= 0 ||
        target.numel() % slots || target.numel() / slots != source.numel() ||
        target.storage().unsafeGetStorageImpl() != source.storage().unsafeGetStorageImpl() ||
        source.storage_offset() != slot * source.numel() ||
        target.storage().nbytes() < target.nbytes() ||
        getNumelForHCCL(source) != static_cast<uint64_t>(source.numel())) {
        return {};
    }
    const size_t bytes = source.nbytes();
    constexpr int64_t padding = 64;
    if (bytes < (1ULL << 30) || bytes % 128 != 80 || bytes > (SIZE_MAX - 4096) / 2 ||
        reinterpret_cast<uintptr_t>(target.data_ptr()) % 512 != 0 ||
        reinterpret_cast<uintptr_t>(source.data_ptr()) % 512 != 0 ||
        reinterpret_cast<uintptr_t>(source.data_ptr()) !=
            reinterpret_cast<uintptr_t>(target.data_ptr()) + slot * bytes) {
        return {};
    }
    auto* allocator = c10_npu::NPUCachingAllocator::get();
    if (!allocator || allocator->name() != "native" ||
        c10_npu::option::OptionsManager::CheckForceUncached() ||
        c10_npu::option::OptionsManager::GetMultiStreamMemoryReuse() != c10_npu::option::ERASE_RECORD_STREAM ||
        c10_npu::option::OptionsManager::IsHcclZeroCopyEnable() || nslb_path != nullptr ||
        c10_npu::option::OptionsManager::GetSilenceCheckFlag() != c10_npu::option::CHECK_CLOSE ||
        at_npu::native::env::CheckOpHookEnable() || c10_npu::current_device() != source.get_device() ||
        c10_npu::currentStreamCaptureStatusMayInitCtx() != c10_npu::CaptureStatus::None) {
        return {};
    }
    const auto caller = c10_npu::getCurrentNPUStream(source.get_device());
    if (caller != c10_npu::getDefaultNPUStream(source.get_device())) {
        return {};
    }
    size_t free = 0, total = 0;
    if (aclrtGetMemInfo(ACL_HBM_MEM, &free, &total) != ACL_SUCCESS || free < (512ULL << 20)) {
        return {};
    }
    const auto need = target.nbytes() + padding + 512;
    size_t largest = 0;
    if (free < need || free - need < (1ULL << 30)) {
        const auto snapshot = c10_npu::NPUCachingAllocator::snapshot();
        for (const auto& segment : snapshot.segments) {
            if (segment.device != source.get_device() || segment.stream != caller.stream(false) ||
                !segment.is_large || segment.is_expandable ||
                segment.owner_private_pool_id.first || segment.owner_private_pool_id.second) {
                continue;
            }
            for (const auto& block : segment.blocks) {
                if (!block.active && !block.allocated && block.size > 0) {
                    largest = std::max(largest, static_cast<size_t>(block.size));
                }
            }
        }
        if (largest < need) {
            if (audit) {
                std::fprintf(stderr, "NPU_OUTPUT_FALLBACK free=%zu largest=%zu need=%zu\n", free, largest, need);
            }
            return {};
        }
    }
    at::NoGradGuard guard;
    PartitionScratch result;
    try {
        const auto offset = padding / static_cast<int64_t>(target.element_size());
        auto base = at::empty({target.numel() + offset}, target.options().requires_grad(false));
        if (!nativePartition(base) || reinterpret_cast<uintptr_t>(base.data_ptr()) % 512 != 0) {
            return {};
        }
        result.buffer = base.narrow(0, offset, target.numel());
        const auto other = (slots - 1 - slot) * source.numel();
        result.from = result.buffer.narrow(0, other, source.numel());
        result.to = target.narrow(0, other, source.numel());
    } catch (const c10::OutOfMemoryError&) {
        return {};
    }
    if (audit) {
        std::fprintf(stderr, "NPU_OUTPUT_HIT device=%d bytes=%zu shift=%zu free=%zu largest=%zu slot=%d\n",
                     source.get_device(), bytes, reinterpret_cast<uintptr_t>(result.buffer.data_ptr()) % 512,
                     free, largest, slot);
    }
    return result;
}
} // namespace
