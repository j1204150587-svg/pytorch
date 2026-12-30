"""Generate the isolated storage-registration fix, without touching the measured overlay."""
from difflib import unified_diff
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ORIGINAL = ROOT / "overlay/checkpoint_demand.py"
TARGET = HERE / "checkpoint_storage.py"
INPUT = "7a8bbf37f0f51064cebdfb4b1006f849817016dc398b539e67b1b97ff4e3f13a"


def digest(data):
    return sha256(data).hexdigest()


def render():
    data = ORIGINAL.read_bytes()
    if digest(data) != INPUT:
        raise ValueError("checkpoint_demand.py differs from the measured source")
    before = after = data.decode("utf-8")
    for old, new in (
        ("        self.private = {}   # only allocations on side, before publication",
         """        self.private = {}   # live aliases for the original layout/version guard
        # Never publish via a caller-visible TensorImpl. A same-layout alias
        # may later be rebound with .data, bypassing the dispatcher. Hold one
        # separate TensorImpl per private StorageImpl until join. This does
        # not make out-of-dispatch writes or raw pointer access safe.
        self._allocations = []"""),
        ("                for x in self.private.values():",
         "                for x in self._allocations:"),
        ("                self.private.clear()",
         """                self.private.clear()
                self._allocations.clear()"""),
        ("        self.private[_int_key(out)] = out",
         """        key = _int_key(out)
        if not mutable or key not in self.private:
            try:
                # No data copy. detach below ADInplaceOrView may have a
                # different version counter, so never use it in _int_same.
                self._allocations.append(out.detach())
            except BaseException:
                self.side.synchronize()
                raise
        self.private[key] = out"""),
    ):
        if after.count(old) != 1:
            raise ValueError(old)
        after = after.replace(old, new)
    compile(after, str(TARGET), "exec")
    return before, after


if __name__ == "__main__":
    original, fixed = render()
    TARGET.write_bytes(fixed.encode())
    patch = unified_diff(original.splitlines(True), fixed.splitlines(True),
                         "a/overlay/checkpoint_demand.py", "b/overlay/checkpoint_demand.py")
    (HERE / "storage.patch").write_bytes("".join(patch).encode())
    print(INPUT, ORIGINAL.name)
    print(digest(TARGET.read_bytes()), TARGET.name)
