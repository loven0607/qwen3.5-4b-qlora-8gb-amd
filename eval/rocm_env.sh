#!/usr/bin/env bash
# Env for triton-windows + flash-linear-attention on Windows + ROCm.
# Usage (Git Bash, from repo root):
#     source eval/rocm_env.sh
#     "$PY" experiments/profile_probe.py
#
# Windows/ROCm gotchas:
#   1. CC/CXX must be the REAL compilers inside _rocm_sdk_devel\lib\llvm\bin.
#      `<venv>\Scripts\amdclang-cl.exe` is a pip shim and breaks triton's compile args
#      ("cannot specify /Fo ... multiple source files" / "no such file").
#   2. Linking a CPython extension needs MSVC + Windows SDK libs in LIB.
#      train_qlora.py auto-detects LIB. For standalone experiment scripts set
#      MSVC_LIB_DIR / WINSDK_LIB_DIR before sourcing (WINSDK_LIB_DIR = ...\Lib\<ver>\um\x64).
REPO=$(pwd -W 2>/dev/null || pwd)
ROCM="$REPO/.venv/Lib/site-packages/_rocm_sdk_devel"
if [ -d "$ROCM" ]; then
  export ROCM_HOME="$ROCM"
  export CC="$ROCM/lib/llvm/bin/amdclang-cl.exe"
  export CXX="$ROCM/lib/llvm/bin/amdclang++.exe"
  export DISTUTILS_USE_SDK=1
fi
export TMPDIR="${TMPDIR:-$REPO/tmp}"
export TEMP="$TMPDIR"
export TMP="$TMPDIR"
export PY="$REPO/.venv/Scripts/python.exe"

if [ -x "$PY" ] && [ -z "$LIB" ]; then
  PYLIB="$("$PY" -c "import sysconfig,os;print(os.path.join(sysconfig.get_config_var('installed_base') or '', 'libs'), end='')")"
  export LIB="$PYLIB"
  [ -n "$MSVC_LIB_DIR" ] && export LIB="$LIB;$MSVC_LIB_DIR"
  if [ -n "$WINSDK_LIB_DIR" ]; then
    export LIB="$LIB;$WINSDK_LIB_DIR;${WINSDK_LIB_DIR/\/um\/x64//ucrt/x64}"
  fi
fi
echo "rocm_env: REPO=$REPO ROCM_HOME=${ROCM_HOME:-<not found>}"
