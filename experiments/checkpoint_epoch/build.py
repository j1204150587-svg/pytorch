"""Create two independent opt-in PyTorch changes from the frozen S source."""
from pathlib import Path
import difflib
import hashlib
import sys

ROOT = Path(__file__).resolve().parent
S = Path(sys.argv[1]) if len(sys.argv)>1 else ROOT.parent/'Qwen3-MoE-Infra67-scratch/overlay/checkpoint_scratch.py'
src = S.read_bytes()
assert hashlib.sha256(src).hexdigest() == '01e9ff777eea58792da870f71902aaa567e3c27dd42f1fd09697ef9ee2a69e48'
text = src.decode('utf8')
def change(a, b):
    global text
    if text.count(a) != 1: raise ValueError(a)
    text = text.replace(a, b)

def save(name, data):
    p = ROOT/name
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.is_file():
        if p.read_bytes()!=data: raise RuntimeError('Unexpected output '+name)
    else: p.write_bytes(data)
    print(hashlib.sha256(data).hexdigest(), name)

def delta(old,new):
    return ''.join(difflib.unified_diff(old.splitlines(True), new.splitlines(True),
                       'a/overlay/checkpoint_scratch.py','b/overlay/checkpoint_scratch.py')).encode()

# Out arguments can resize their StorageImpl in place and change its allocation.
change('    def _take_write(self, schema, args, kw, read, keys):', '''    @staticmethod
    def _scratch_identity(t):
        st = t.untyped_storage()
        return (st._cdata, st.data_ptr(), st.nbytes(), t.dtype,
                tuple(t.size()), tuple(t.stride()), t.storage_offset())

    @staticmethod
    def _scratch_inplace(schema):
        # Never infer fixed storage from the alias annotation of an out argument.
        slots = [a for a in schema.arguments if a.alias_info and a.alias_info.is_write]
        if len(slots) != 1 or len(schema.returns) != 1:
            return False
        arg, ret = slots[0], schema.returns[0].alias_info
        return (not arg.is_out and not arg.kwarg_only and arg.name == "self"
                and schema.arguments[0].name == arg.name and ret is not None
                and ret.is_write and len(ret.before_set) == 1
                and ret.before_set == arg.alias_info.before_set)

    def _take_write(self, schema, args, kw, read, keys):''')
change('''        written = next(a for a in schema.arguments if a.alias_info and a.alias_info.is_write)
        if (not schema.returns[0].alias_info
                or schema.returns[0].alias_info.before_set != written.alias_info.before_set):''',
'''        if self._scratch_identity(target) != slot[2]:''')
change('''        self.side.wait_event(self.origin.record_event())
        _int_count("scratch_wait")''',
'''        identity = self._scratch_identity(target)
        self.side.wait_event(self.origin.record_event())
        _int_count("scratch_wait")''')
change('''            if not self._scratch_tensor(out) or not _int_same(out, target):
                self.side.synchronize()
                self.join()
                self.disabled = True
                _int_count("unexpected")
            return out
        except BaseException:
            self.side.synchronize()
            raise''','''            if (not self._scratch_tensor(out) or not _int_same(out, target)
                    or self._scratch_identity(out) != identity):
                self.disabled = True
                self.side.synchronize()
                target.record_stream(self.origin)
                if type(out) is torch.Tensor and out.device == self.origin.device:
                    out.record_stream(self.origin)
                self.join()
                _int_count("unexpected")
            return out
        except BaseException:
            self.disabled = True
            self.side.synchronize()
            target.record_stream(self.origin)
            self.join()
            raise''')
change('''            if (regular and mutable and alias is not None and alias.is_write
                    and torch.Tag.dynamic_output_shape not in func.tags''',
'''            if mutable and (not regular or not self._scratch_inplace(schema)):
                move = False
            elif (regular and mutable and alias is not None and alias.is_write
                    and torch.Tag.dynamic_output_shape not in func.tags''')
change('self.fresh[_int_key(out)] = (out.detach(), out._version)',
       'self.fresh[_int_key(out)] = (out.detach(), out._version, self._scratch_identity(out))')
safe = text
compile(safe, 'safe', 'exec')
save('safe.patch',delta(src.decode(),safe))
save('safety/checkpoint_scratch.py',safe.encode())

# The side stream only needs a readiness event if it has not already waited
# on the producer stream since this exact storage version was produced.
change('if _scratch:\n    if _int_enabled', '''_epoch = _ckpt_os.getenv("TORCH_NPU_CKPT_EPOCH", "0") == "1"
if _epoch and not _scratch:
    raise ValueError("Checkpoint epochs require the scratch policy")
if _scratch:
    if _int_enabled''')
change('        self.produced = {}  # StorageImpl -> retained tensor, version, ready event',
'''        self.produced = {}  # StorageImpl -> retained tensor, version, event or epoch, waited
        self.origin_epoch = 0  # local to this frame, its owner and one side stream''')
change('''        self.side.wait_event(self.origin.record_event())
        _int_count("scratch_wait")''',
'''        self.side.wait_event(self.origin.record_event())
        if _epoch:
            self.origin_epoch += 1
            _int_count("epoch_advance")
        _int_count("scratch_wait")''')
change('''                        self.produced[_int_key(x)] = (x, x._version, self.origin.record_event(), False)''',
'''                        mark = self.origin_epoch if _epoch else self.origin.record_event()
                        self.produced[_int_key(x)] = (x, x._version, mark, False)''')
change('''                if _reuse_ready and waited:''',
'''                if _epoch:
                    if event == self.origin_epoch:
                        # No prior transfer covers this version. Publish the
                        # current origin prefix before permitting any side read.
                        self.side.wait_event(self.origin.record_event())
                        self.origin_epoch += 1
                        _int_count("epoch_advance")
                        _int_count("wait")
                    else:
                        _int_count("epoch_covered")
                elif _reuse_ready and waited:''')
compile(text,'epoch','exec')
save('epoch.patch',delta(safe,text))
save('overlay/checkpoint_scratch.py',text.encode())
