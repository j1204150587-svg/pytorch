#pragma once

#include <c10/core/Allocator.h>
#include <acl/acl_rt.h>

namespace c10_npu {
class NPUStream;
namespace NPUCachingAllocator {

enum class CopyAllocationStream { Invalid, Same, Other };
CopyAllocationStream copyAllocationStream(const c10::DataPtr& data, aclrtStream raw);
void recordOtherStreamCopySource(const c10::DataPtr& data, const c10_npu::NPUStream& stream);


// The caller must keep the storage alive through publication of the copy.
bool ownsCopyAllocationOnStream(const c10::DataPtr& data, aclrtStream stream);

} // namespace NPUCachingAllocator
} // namespace c10_npu
