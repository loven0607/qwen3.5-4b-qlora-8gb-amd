"""Patch triton (triton-windows 3.6.0.post25) runtime/build.py for AMD ROCm clang.

Why: triton's runtime JIT compiles its C launcher via `CC` (defaults to clang-cl on
Windows). AMD's compiler is called `amdclang-cl.exe` / `amdclang.exe`; triton's
`is_clang_cl()` / `is_clang()` don't recognize those names, so it adds GCC-only
flags (`-fPIC`, `-o`, ...) and the clang-cl link step fails with
"subsystem must be defined".

Changes (see triton_build.diff in this folder):
  * is_clang_cl() also accepts amdclang-cl(.exe)
  * is_clang()    also accepts amdclang(.exe)
  * MSVC-style link line gets /SUBSYSTEM:CONSOLE

Idempotent. Also make sure CC/CXX point to the REAL compilers, not the
venv\\Scripts\\amdclang-cl.exe shim (see README "Windows + ROCm gotchas").

Usage:  python patches/patch_triton_build.py
"""
import os
import shutil

import triton

def main():
    p = os.path.join(os.path.dirname(triton.__file__), "runtime", "build.py")
    with open(p, encoding="utf-8") as f:
        s = f.read()
    orig = s
    s = s.replace('return cc == "clang-cl" or cc == "clang-cl.exe"',
                  'return cc in ("clang-cl", "clang-cl.exe", "amdclang-cl", "amdclang-cl.exe")')
    s = s.replace('return cc == "clang" or cc == "clang.exe"',
                  'return cc in ("clang", "clang.exe", "amdclang", "amdclang.exe")')
    if '["/link", "/SUBSYSTEM:CONSOLE"]' not in s:
        s = s.replace('cc_cmd += ["/link"]', 'cc_cmd += ["/link", "/SUBSYSTEM:CONSOLE"]')
    if s == orig:
        print("nothing to change (already patched, or triton version differs)")
        return
    bak = p + ".orig"
    if not os.path.exists(bak):
        shutil.copyfile(p, bak)
        print("backup ->", bak)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        f.write(s)
    print("patched:", p)

if __name__ == "__main__":
    main()
