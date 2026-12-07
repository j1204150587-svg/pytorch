#pragma once

#include <c10/core/Allocator.h>
#include <acl/acl_rt.h>

namespace c10_npu {
namespace NPUCachingAllocator {

// The caller must keep the storage alive through publication of the copy.
bool ownsCopyAllocationOnStream(const c10::DataPtr& data, aclrtStream stream);

} // namespace NPUCachingAllocator
} // namespace c10_npu
