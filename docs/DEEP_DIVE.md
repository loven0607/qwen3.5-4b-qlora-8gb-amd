# 深挖：从 20s/step 到 1.8s/step —— 8GB AMD 卡上 QLoRA 的 5 个坑

测试机：Windows 11 + AMD Radeon RX 9060 XT **8GB**（gfx1200，RDNA4），32GB 内存，
Adrenalin 26.7.1。软件：torch 2.9.1+rocmsdk20260116（ROCm 7.2）、
triton-windows 3.6.0.post25、transformers 5.27.1、peft 0.22.0、bitsandbytes 0.51.0、
flash-linear-attention（FLA）0.5.2。模型：Qwen3.5-4B（混合注意力：3/4 层 Gated
DeltaNet + 1/4 层全注意力），4bit NF4 QLoRA（r=16，all-linear），batch=1，
gradient checkpointing 开。

## 最终结果

| 配置 | 之前 | 之后 |
|---|---:|---:|
| seq=512 单步 | 20 s（~27 tok/s） | **1.8 s**（~285 tok/s） |
| seq=1024 单步 | — | ~3.1 s（配 bf16 CE） |
| 加载后显存 | 4.52 GB | 3.25 GB |
| 单步峰值显存 | 6.30 GB | **5.29 GB**（seq512）/ 5.38 GB（seq1024） |
| 步后空闲显存 | 0.50 GB | 1.75 GB / 1.52 GB |

伴随的 3 个 Windows/ROCm 兼容性问题（triton 编译失败、FLA 导入失败、autotune
卡死）也在 `patches/` 里修掉了，否则 Qwen3.5 的混合注意力层在 Windows 上只能走
PyTorch 参考实现（30-38 s/step，慢到没法训）。

---

## 坑 1：triton 在 Windows ROCm 上编译 C 扩展失败

**现象**：triton JIT 编译任何 kernel 都报

```
clang-cl: error: no such file or directory: 'D:\tmp\tmpXXXX\hip_utils.c'
clang-cl: error: cannot specify '/Fo...obj' when compiling multiple source files
```

**根因**：`PATH` 里命中的 `amdclang-cl.exe` 不是编译器，而是 pip 装进
`<venv>\Scripts\` 的 **shim**（Python 在 Windows 上搜索可执行文件时优先自己的
`Scripts` 目录，会抢在 `_rocm_sdk_devel\lib\llvm\bin\` 前面）。shim 转发参数时
把命令行搞坏了。

**解法**：
1. `CC` / `CXX` 用**绝对路径**指向真编译器（`_rocm_sdk_devel\lib\llvm\bin\amdclang-cl.exe` /
   `amdclang++.exe`），不靠 PATH（`train_qlora.py::_setup_rocm_windows_env()` 自动做）。
2. triton 的 `is_clang_cl()` / `is_clang()` 只认识 `clang-cl(.exe)` / `clang(.exe)`，
   不认识 `amdclang*` 前缀 → 会走 GCC 参数分支（`-fPIC`、`-o`）→ 失败。
   用 `patches/patch_triton_build.py` 让它们认 `amdclang*`，并给 MSVC 风格链接补
   `/SUBSYSTEM:CONSOLE`（不补就报 `subsystem must be defined`）。
3. 链接 CPython 扩展需要 `LIB` 里有 `python3xx.lib` + MSVC 运行时 + Windows SDK
   （um + ucrt），并设 `DISTUTILS_USE_SDK=1`。
4. Windows 用户名过长会让临时目录变成 `ADMINI~1` 这种 8.3 短名，amdclang 处理
   不了 → 把 `TMPDIR/TEMP/TMP` 指到一个短的路径（如 `D:\tmp`）。

修好后的验证：`python eval/test_triton.py` → `TRITON KERNEL OK, max err: 0.0`。

## 坑 2：flash-linear-attention 导入失败

**现象**：`from fla.ops.gated_delta_rule import chunk_gated_delta_rule` 报
`ImportError: cannot import name 'DeviceMesh' from 'torch.distributed'` 或
`ModuleNotFoundError: No module named 'torch._C._distributed_c10d'`。

**根因**：Windows 的 ROCm PyTorch wheel 没编 `torch.distributed`（无
`torch._C._distributed_c10d`），而 FLA 在模块 import 时就从 `torch.distributed`
拿 `DeviceMesh / Shard / Replicate / ParallelStyle / DTensor`（给张量并行用的，
单卡训练用不到）。FLA 0.6.1 需要更新的 torch（`from torch.distributed import
DeviceMesh`），所以这里 pin 0.5.2。

**解法**：`patches/patch_fla_dist.py` —— 给 4 个 FLA 模块的 distributed import
加 try/except 回退到 `fla/_dist_stub.py` 里的空桩，并给
`fused_cross_entropy.py` 导入时对 `torch.distributed.all_gather_into_tensor`
的赋值加 `hasattr` 保护。

修好后 Qwen3.5 的 transformers 实现会直接用 FLA 的
`chunk_gated_delta_rule`（日志里只有 `causal_conv1d_fn` fallback 警告，没有
`chunk_gated_delta_rule` 的 fallback 警告）。`causal_conv1d` 包没装，走 torch
参考实现，暂时不影响。

## 坑 3：FLA autotune 在 gfx1200 上编译卡死 / 超 LDS

**现象**：`speed_probe` 跑了 20 多分钟没到 step。py-spy 栈：

```
HIPBackend.make_amdgcn -> triton/backends/amd/compiler.py:470
-> triton.autotuner.Autotuner._bench -> fla chunk_gated_delta_rule
```

**根因**：
- FLA 的每个 kernel 用 `@fla_cache_autotune` 挂了一组 config（`num_warps × num_stages`，
  例：`prepare_wy_repr_bwd_kernel` 有 2×3=6 个），autotuner 会**逐个编译 + 测速**。
- 某些 config 在 gfx1200 上 LLVM 的 AMDGCN codegen 极慢（实测一个 config 2 分钟
  编完，另一个 20+ 分钟还没完）。
- 有的 config 直接超 LDS 上限：`shared memory Required: 73728, limit: 65536`。

**解法**：`train_qlora.py` 顶部 monkeypatch `triton.runtime.autotuner.Autotuner.__init__`，
只保留 `(num_stages, num_warps)` 最小的那 1 个 config。
注意不能简单取 `configs[0]`——在 gfx1200 上 `configs[0]` 正好就是超 LDS 的那个。

代价：没做调优，性能不是最优；换来的是能跑、且能预测的编译时间。首次换 dtype
（fp32→bf16）会重新编译 FLA 内核（实测 ~100 s，之后走 triton 磁盘缓存）。

## 坑 4（最大头）：单步 20s，GPU 没吃满 —— peft 把 lm_head 升成了 fp32

**现象**：Qwen3.5-4B QLoRA 单步 20 s，只有 ~27 tok/s，GPU 利用率很低。

**排查**：
1. `torch.profiler`：单步 25 s 里 `aten::mm` 占 15.5 s（61%），其中**单次**
   `mm [512,248320] × [248320,2560]` 就 11.47 s（这是 vocab=248320 的 lm_head 反向）。
   同样大小的 bf16 mm 单独 benchmark：4096³ 矩阵乘 55 TFLOPS，decode 形状 12-17 ms。
   也就是这个 GEMM 跑了 ~57 GFLOPS，比峰值慢 ~1000 倍。
2. 用 `TorchDispatchMode` 记录大 mm 的操作数：

   ```
   BIG OP aten.mm  A: float32 (512, 2560)  ×  B: float32 (2560, 248320)
   BIG OP aten.mm  A: float32 (512, 248320) × B: float32 (248320, 2560)
   ```

   ——**fp32**！前向和反向的 lm_head 都是 fp32 GEMM。
3. 顺着 fp32 找到源头：`peft.prepare_model_for_kbit_training` 里
   `for param in model.parameters(): if dtype in (fp16, bf16) ...: param.data = param.data.to(float32)`。
   它把**所有非 4bit 参数**（包括 tied 的 lm_head/embed，1.27 GB → 2.54 GB，以及
   norm、RoPE 等）全升成了 fp32。
4. 同时 Windows GPU 内存计数器显示：训练时专用显存只用了 ~5.3 GB，而
   **共享显存（system RAM over PCIe）被吃到 4.3 GB** —— 显存被顶满后权重被挤到
   系统内存，lm_head 的权重读取走 PCIe。单测：同一个 `mm(g, W)`，原 W 54 ms、
   clone 到新地址 14 ms。

**解法**（不调用 `prepare_model_for_kbit_training`，手动准备）：

```python
for p in model.parameters():
    p.requires_grad = False
model.gradient_checkpointing_enable()
model.enable_input_require_grads()
# 然后 get_peft_model(model, LoraConfig(..., target_modules="all-linear"))
```

权重保持 bf16 加载时的 dtype（4bit + bf16 的 lm_head/embed 等），fp32 的巨型
GEMM 消失，显存峰值 6.3 → 5.29 GB，步后空闲 0.5 → 1.75 GB，**20 s → 1.8 s**。

> 数值稳定性：RMSNorm 权重也回到 bf16（原始 checkpoint 就是 bf16）。
> 实测 loss 正常下降（11.98 → 11.4 → 11.1…）。如果担心，可只对 norm 单独
> 升 fp32 并配合 autocast，但那样 lm_head 输入又会变 fp32，需要把
> `torch.autocast('cuda', dtype=torch.bfloat16)` 包住 forward。

## 坑 5：`ForCausalLMLoss` 的 `logits.float()` 多花 ~1 GB 峰值

**现象**：即使修了坑 4，seq=1024 时默认 loss 的峰值 6.91 GB（reserved 8.37 GB，
空闲 0），而只把 loss 换成 bf16 CE 后峰值 5.38 GB（空闲 1.52 GB）。

**根因**：transformers 的 `ForCausalLMLoss` 第一行 `logits = logits.float()`：
254 MB 的 bf16 logits 复制成 508 MB fp32，fp32 cross-entropy 还要再算 log_softmax。
反向经过 `.float()` 又回到 fp32 grad 链（坑 4 的帮凶）。

**解法**：给 base model 设自定义 loss（`train_qlora.py` 里的 `bf16_ce`）：

```python
def bf16_ce(logits, labels, vocab_size=None, num_items_in_batch=None,
            ignore_index=-100, shift_labels=None, **kw):
    if shift_labels is None:
        labels = torch.nn.functional.pad(labels, (0, 1), value=ignore_index)
        shift_labels = labels[..., 1:].contiguous()
    logits = logits.reshape(-1, logits.size(-1))
    shift_labels = shift_labels.reshape(-1).to(logits.device)
    return torch.nn.functional.cross_entropy(logits, shift_labels, ignore_index=ignore_index)

base = model.get_base_model()   # 注意：PeftModel 外层那个 model.loss_function 不会被用到
base.loss_function = bf16_ce
```

注意设置对象要落在**内层** base model 上（PEFT 包一层后 forward 里用的是
inner model 的 `self.loss_function`）。

---

## 试过但没用的（省得你再踩）

| 尝试 | 结果 |
|---|---|
| `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` | 提速 ~0%（只加速 25% 的全注意力层） |
| 关 gradient checkpointing | 峰值 10 GB（溢出到共享显存），不提速 |
| `logits.float()` 换 bf16 CE 而不修坑 4 | 峰值降 1 GB 左右，但速度不变（fp32 GEMM 还在） |
| 把 lm_head 权重 clone 一份替换（想换“好”的显存位置） | 更慢（多一份 1.27 GB，显存更紧） |
| 只看显存「空闲多少」判断是否溢出 | 不可靠；要看 Windows `GPU Adapter Memory` 计数器的 Shared Usage |

## 诊断脚本对应关系（`experiments/`）

| 脚本 | 用途 |
|---|---|
| `profile_probe.py` / `profile5.py` | `torch.profiler` 看算子耗时表（之前：`aten::mm` 15.5s） |
| `dispatch_log.py` | `TorchDispatchMode` 打印大 mm 的 dtype / shape / stride（发现 fp32） |
| `bench_mm.py` | 4096³ 矩阵乘实测 55 TFLOPS（证明 GPU 本身不慢） |
| `bench_lmhead.py` | vocab 矩阵 in/out 与按 vocab 分块的基准 |
| `bench_pressure.py` | 人为占满显存看是否影响 mm 速度（排除纯“空闲少”假说） |
| `mem_probe.py` | 加载/前向/反向/优化器各阶段 allocated/peak/reserved |
| `speed_probe*.py` | 不同配置（FLA、AOTRITON、bf16 CE、等效）的单步计时 |
| `manual_probe.py` | 坑 4 修复前后的对照探针 |
| `inspect*.py` / `swap_probe.py` | 检查 lm_head 权重 dtype/位置、clone 替换实验 |
| `profile_probe4.py` | 想导出 chrome trace 找**内核名**（本机 kineto 不支持，失败，留作参考） |

## 数字是怎么算的（训练量估算）

修复后等效吞吐 ~285 tok/s（seq512：1.8 s / 512 tok）。
总时间 ≈ 总 token 数 × (1.8 / 512) 秒（线性外推；短样本有固定开销，实际略高）：

| 数据 | token 数 | 估算 |
|---|---:|---:|
| 首训 1000 条（moss≤1024 抽 500 + minimind 抽 500） | ~0.5 M | ~30 min |
| moss≤1024 子集全量 14,872 条 | 11.2 M | ~11 h |
| 全部 81,006 条 | 89.4 M | ~87 h |

数据长度分布（抽样 400 条，含 chat template）：
- moss-003-zh：median 1150 tokens（min 756，p90 1311）→ seq=1024 会截断大半；
- minimind-toolcall-zh：median 241 tokens（全部 ≤ 512）。
