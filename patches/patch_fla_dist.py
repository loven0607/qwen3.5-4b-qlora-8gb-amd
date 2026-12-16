"""Patch flash-linear-attention 0.5.x so it imports on torch builds that ship
without torch.distributed (e.g. the Windows ROCm PyTorch wheels: they lack
torch._C._distributed_c10d).

FLA's modules import DeviceMesh / Shard / ParallelStyle / DTensor at module
import time (for its tensor-parallel helpers). We don't use those, so:

  1. write fla/_dist_stub.py (dummy names)
  2. wrap the torch.distributed imports in 4 FLA modules with try/except that
     falls back to the stub
  3. guard FLA's torch.distributed attribute monkeypatch at import time

Idempotent: running twice does nothing.

Usage:  python patches/patch_fla_dist.py
"""
import os
import shutil

import fla

ROOT = os.path.dirname(os.path.abspath(fla.__file__))

STUB = '''"""Fallback stubs for torch.distributed symbols on torch builds without distributed support
(e.g. Windows ROCm wheels). Only import-time names are needed; distributed features are unused.
"""


class DeviceMesh:
    def __init__(self, *a, **k):
        raise RuntimeError("torch.distributed unavailable in this torch build")


class Placement:
    def __init__(self, *a, **k):
        pass


class Shard(Placement):
    pass


class Replicate(Placement):
    pass


class ParallelStyle:
    pass


def distribute_module(*a, **k):
    raise RuntimeError("torch.distributed unavailable in this torch build")


class DTensor:
    @staticmethod
    def from_local(*a, **k):
        raise RuntimeError("torch.distributed unavailable in this torch build")
'''

TRY_BLOCK = (
    "try:\n"
    "    from torch.distributed.device_mesh import DeviceMesh\n"
    "    from torch.distributed.tensor import Replicate, Shard, Placement, distribute_module, DTensor\n"
    "    from torch.distributed.tensor.parallel import ParallelStyle\n"
    "except Exception:\n"
    "    from fla._dist_stub import DeviceMesh, Replicate, Shard, Placement, distribute_module, ParallelStyle, DTensor\n"
)

FILES = [
    "modules/layernorm.py",
    "modules/mlp.py",
    "modules/parallel.py",
    "modules/fused_linear_cross_entropy.py",
]


def patch_file(path):
    with open(path, encoding="utf-8") as f:
        s = f.read()
    if "_dist_stub" in s:
        return False
    lines = s.splitlines(True)
    out = []
    i = 0
    replaced = False
    while i < len(lines):
        line = lines[i]
        if line.startswith("from torch.distributed"):
            out.append(TRY_BLOCK)
            replaced = True
            i += 1
            while i < len(lines) and lines[i].startswith("from torch.distributed"):
                i += 1
            continue
        out.append(line)
        i += 1
    if replaced:
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write("".join(out))
    return replaced


def main():
    st = os.path.join(ROOT, "_dist_stub.py")
    if not os.path.exists(st):
        with open(st, "w", encoding="utf-8", newline="\n") as f:
            f.write(STUB)
        print("wrote", st)

    for rel in FILES:
        p = os.path.join(ROOT, rel)
        if not os.path.exists(p):
            print("missing:", p)
            continue
        bak = p + ".orig"
        if not os.path.exists(bak):
            shutil.copyfile(p, bak)
        if patch_file(p):
            print("patched", rel)
        else:
            print("already patched / no import block:", rel)

    # guard the import-time monkeypatch in fused_cross_entropy.py
    p = os.path.join(ROOT, "modules", "fused_cross_entropy.py")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            s = f.read()
        old = ('if "all_gather_into_tensor" not in dir(torch.distributed):\n'
               '    torch.distributed.all_gather_into_tensor = torch.distributed._all_gather_base')
        new = ('if "all_gather_into_tensor" not in dir(torch.distributed):\n'
               '    if hasattr(torch.distributed, "_all_gather_base"):\n'
               '        torch.distributed.all_gather_into_tensor = torch.distributed._all_gather_base')
        if old in s:
            with open(p, "w", encoding="utf-8", newline="\n") as f:
                f.write(s.replace(old, new))
            print("patched fused_cross_entropy.py (all_gather guard)")
        else:
            print("fused_cross_entropy.py: guard not needed or already applied")


if __name__ == "__main__":
    main()
