"""Derive an independent guard run from hash-checked, frozen runner templates."""
from pathlib import Path
from build_storage import HERE, ROOT, TARGET, digest, render

MANIFEST = "a9ed11ef8b57bf26b4ae8b9a90a9a2222a936eb294dd7b99bb6f777d24db8980"
EXTRA = {
    "affinity.sh": "2f6ab5d28d74dea8cfa74d07bca18944f52e9ab3b2abdc7366d514c440c4218c",
    "verify.py": "f4fe092b18fb27830859c084bf227ae2e00503c6f302ceb4ef08f057544e8f91",
}
FALLBACK = ROOT.parent / "Qwen3-MoE-Infra67-overlap/evidence"


def build():
    file = ROOT / "dm.sha256"
    if digest(file.read_bytes()) != MANIFEST or TARGET.read_bytes() != render()[1].encode():
        raise ValueError("unexpected source manifest or overlay")
    sha = {name: value for value, name in (s.split() for s in file.read_text().splitlines())}
    sha.update(EXTRA)
    files = ["check.sh", "storage_cases.py", TARGET.name]

    def template(name):
        p = ROOT / name
        if not p.exists():
            p = FALLBACK / name
        data = p.read_bytes()
        if digest(data) != sha[name]:
            raise ValueError(f"unexpected runner template: {name}")
        return data.decode()

    def write(name, source, *edits):
        s = template(source)
        for old, new in edits:
            if old not in s:
                raise ValueError(f"missing {old} in {source}")
            s = s.replace(old, new)
        if name.endswith(".py"):
            compile(s, name, "exec")
        (HERE / name).write_bytes(s.encode())
        files.append(name)

    for name in EXTRA:
        template(name)
    write("wait.sh", "guard_wait.sh",
          ("name=$1", "name=safety_storage/$1"),
          ("exec bash guard_launch.sh", "exec bash safety_storage/launch.sh"))
    write("launch.sh", "guard_launch.sh",
          ('&& ! -e "$name" && ! -e "$name.exit" ]]',
           ']]\nname=safety_storage/$name\n[[ ! -e "$name" && ! -e "$name.exit" ]]'),
          ("printf 'bash launch.sh %q ' \"$name\"", "printf 'bash safety_storage/launch.sh %q ' \"$1\""),
          ("bash dev/guard_run.sh", "bash safety_storage/run.sh"))
    write("run.sh", "dev/guard_run.sh",
          ('"variant-$variant.sh"', '"safety_storage/variant-$variant.sh"'),
          ("$PWD/ascend-logs", "$PWD/safety_storage/ascend-logs"),
          ("affinity.sh dev/guard.py", "affinity.sh safety_storage/guard.py"),
          ("source /usr/local/Ascend", '[[ "$mode" = audit && "$variant" =~ ^dm[ce]$ ]]\nsource /usr/local/Ascend'))
    for name in ("variant-dmc.sh", "variant-dme.sh"):
        write(name, name, ("overlay/checkpoint_demand.py", "safety_storage/checkpoint_storage.py"))
    write("guard.py", "dev/guard_demand.py",
          ("from demand_cases import", 'import sys\nsys.path.insert(0, str(Path("dev").resolve()))\n'
           'from storage_cases import exercise_storage\nfrom demand_cases import'),
          ("overlay/checkpoint_demand.py", "safety_storage/checkpoint_storage.py"),
          ('print("DEMAND_SOURCE"', f'require(hashlib.sha256(source.read_bytes()).hexdigest() == "{digest(TARGET.read_bytes())}", "source digest")\n'
           'print("STORAGE_SOURCE"'),
          ('exercise(c, x, f"rank', 'exercise_storage(c, x, f"rank{rank}_demand{int(c._int_demand)}")\n'
           'torch.npu.synchronize()\nexercise(c, x, f"rank'),
          ("DEMAND_GUARD_OK", "STORAGE_GUARD_OK"))
    expected = dict(EXTRA, **{"dm.sha256": MANIFEST})
    expected.update({"safety_storage/" + name: digest((HERE / name).read_bytes()) for name in files})
    (HERE / "test.sha256").write_bytes("".join(f"{value}  {name}\n" for name, value in expected.items()).encode())


if __name__ == "__main__":
    build()
