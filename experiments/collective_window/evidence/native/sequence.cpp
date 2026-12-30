// Read only. Monotonic task-queue generation, not a completion fence.
// Valid for a single producer using the PTA shared queue. It cannot see
// direct calls to vendor libraries or writes that bypass the queue.
#include "torch_npu/csrc/core/npu/interface/AsyncTaskQueueInterface.h"

extern "C" __attribute__((visibility("default")))
uint64_t torch_npu_submission_generation() noexcept
{
    return c10_npu::queue::QueueParas::g_correlation_id.load(std::memory_order_acquire);
}
