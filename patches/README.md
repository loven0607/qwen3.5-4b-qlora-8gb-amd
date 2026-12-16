# patches

这些补丁是为了让 **Windows + AMD ROCm** 下的 triton / flash-linear-attention 能跑起来。
全部幂等，可重复运行；第一次运行会把原文件备份成 `*.orig`。

| 文件 | 作用 | 何时需要 |
|---|---|---|
| `patch_triton_build.py` | triton `runtime/build.py` 认 `amdclang-cl.exe` / `amdclang.exe`，MSVC 风格链接补 `/SUBSYSTEM:CONSOLE` | 只要用 `triton-windows` + ROCm 就需要（多次尝试都卡在这） |
| `triton_build.diff` | 上述改动的 unified diff（文档用） | — |
| `patch_fla_dist.py` | 给 `flash-linear-attention` 0.5.x 打补丁：无 `torch.distributed` 的 torch（Windows ROCm wheel 缺 `torch._C._distributed_c10d`）也能 import | 用 FLA 加速 Qwen3.5 的 Gated DeltaNet 时需要 |

另有 **不需要文件补丁** 的两项，写在 `train_qlora.py` 顶部：

1. 环境变量：`CC` / `CXX` 必须指向 `<venv>/Lib/site-packages/_rocm_sdk_devel/lib/llvm/bin/`
   里的**真实**编译器（`venv\Scripts\amdclang-cl.exe` 是 pip 的 shim，会搞坏参数），
   外加 `ROCM_HOME`、`DISTUTILS_USE_SDK=1`、`LIB`（MSVC+WinSDK 库）、短 `TMPDIR`。
   `train_qlora.py` 的 `_setup_rocm_windows_env()` 会自动检测并设置。
2. FLA autotune 截断：`triton.runtime.autotuner.Autotuner.__init__` 的 monkeypatch，
   只留 `(num_stages, num_warps)` 最小的一组配置（gfx1200 上逐 config 编译极慢，
   有的 config 20+ 分钟不结束，有的超 64KB LDS）。

## 使用顺序

```bash
pip install "triton-windows==3.6.0.post25" "flash-linear-attention==0.5.2"
python patches/patch_triton_build.py
python patches/patch_fla_dist.py
```

## 验证

```bash
# 1) triton kernel 能在 gfx1200 上编译运行
python eval/test_triton.py
#    -> TRITON KERNEL OK, max err: 0.0

# 2) FLA gated delta rule 能跑
python eval/test_fla.py
#    -> FLA chunk_gated_delta_rule OK
```

> 版本说明：以上在 `triton-windows 3.6.0.post25` + `flash-linear-attention 0.5.2` +
> `torch 2.9.1+rocmsdk20260116` 上实测通过。换了版本后如果上游修了这些问题，
> 对应脚本会打印 "nothing to change" / "already patched" 并安全跳过。
