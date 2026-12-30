"""Verify the v4 baseline and generate a scoped output-buffer patch."""
from pathlib import Path
import difflib
import hashlib

root=Path(__file__).resolve().parent
unit=Path('torch_npu/csrc/distributed/ProcessGroupHCCL.cpp')
base=(root/'v4.cpp').read_text()
assert hashlib.sha256(base.encode()).hexdigest()=='abd677bdc7f9d500f516a8e1ac60698ee3e9337d9610e888413632bc066a9ac3'
def once(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)

s=once(base,'#include <ATen/record_function.h>','#include <ATen/record_function.h>\n#include <ATen/core/LegacyTypeDispatch.h>')
marker='std::vector<at::Tensor> cast_to_origin_format('
s=once(s,marker,(root/'slot.inc').read_text()+'\n'+marker)
i=s.index('ProcessGroupHCCL::_allgather_base(')
j=s.index('\n}',i)
part=s[i:j]
part=once(part,'    return collective(','''    auto scratch = preparePartitionScratch(inputTensor, inputTensors_.front(), outputTensor, rank_, size_,
        staged || opts.asyncOp || coalescing_state_ != 0 || hcclActiveGroupCounter_ != 0);
    return collective(''')
part=once(part,'            auto outputDataPtr = output.data_ptr();',
'''            auto outputDataPtr = scratch.buffer.defined() ? scratch.buffer.data_ptr() : output.data_ptr();''')
part=once(part,'''        [&](std::vector<c10_npu::NPUStream>&, c10::intrusive_ptr<ProcessGroupHCCL::WorkHCCL>& work) {
            if (staged) {
                work->lazyDestroy(inputTensors_);
            }
        },
        [&](std::vector<c10_npu::NPUStream>&, c10::intrusive_ptr<ProcessGroupHCCL::WorkHCCL>&) {},''','''        [&](std::vector<c10_npu::NPUStream>& streams, c10::intrusive_ptr<ProcessGroupHCCL::WorkHCCL>& work) {
            if (staged) {
                work->lazyDestroy(inputTensors_);
            }
            if (scratch.buffer.defined()) {
                c10_npu::NPUCachingAllocator::recordStream(scratch.buffer.storage().data_ptr(), streams.front());
                work->recorded_outputs_.emplace_back(scratch.buffer.storage().getWeakStorageImpl(), streams.front());
                work->lazyDestroy({scratch.buffer});
            }
        },
        [&](std::vector<c10_npu::NPUStream>& streams, c10::intrusive_ptr<ProcessGroupHCCL::WorkHCCL>&) {
            if (scratch.buffer.defined()) {
                // The local slot is exactly the unmodified input. Finish the
                // peer slot on the communication stream before Work's end event.
                // This is internal storage movement within the original c10d
                // mutation. Leave version handling to the original operation.
                c10_npu::NPUStreamGuard guard(streams.front());
                at::NoGradGuard noGrad;
                at::AutoDispatchBelowADInplaceOrView belowAD;
                scratch.to.copy_(scratch.from, true);
            }
        },''')
s=s[:i]+part+s[j:]
dst=root/'active'/unit
dst.parent.mkdir(parents=True,exist_ok=True)
dst.write_bytes(s.encode())
(root/'output.patch').write_bytes(''.join(difflib.unified_diff(base.splitlines(True),s.splitlines(True),'a/'+unit.as_posix(),'b/'+unit.as_posix())).encode())
print(hashlib.sha256(s.encode()).hexdigest(),dst)
