# experiments/

排查 20s/step 问题时用的探针脚本（历史存档）。都是独立的单文件脚本，
`source eval/rocm_env.sh` 后在仓库根目录跑；模型路径默认 `models/Qwen3.5-4B`。

| 脚本 | 用途 |
|---|---|
| `profile_probe.py` / `profile_probe2.py` / `profile5.py` | `torch.profiler` 算子耗时；`profile_probe2` 带 `record_shapes=True` 找最慢 mm |
| `profile_probe3.py` | 尝试看慢 mm 的调用链 + 显存状态（本机 kineto 支持不全，输出有限） |
| `profile_probe4.py` | 尝试导出 chrome trace（本机 kineto 不支持，失败，存档） |
| `dispatch_log.py` | `TorchDispatchMode`：打印大 mm 的 dtype / shape / stride ← 发现 fp32 的关键 |
| `bench_mm.py` | 4096³ 矩阵乘实测（55 TFLOPS，证明 GPU 本身不慢） |
| `bench_lmhead.py` | vocab 248320 的 lm_head matmul 与“按 vocab 分块”基准 |
| `bench_pressure.py` | 人为占满显存看 mm 是否变慢（排除单纯“空闲少”假说） |
| `mem_probe.py` | load / forward / backward / opt 各阶段 allocated、peak、reserved |
| `speed_probe.py` | 早期单步计时（FLA + autotune 截断）；`speed_probe_min.py` 精简版 |
| `speed_probe_loss.py` | 测 bf16 CE 对峰值的影响 |
| `manual_probe.py` | 修复坑 4（手动 prep、不做 fp32 升档）的对照探针，支持 `SEQ` / `BF16_CE` / `GC` 环境变量 |
| `inspect_lmhead.py` | 看 lm_head 的类型 / dtype / stride |
| `inspect2.py` / `inspect3.py` | 对比模型权重 vs 新建张量的 mm 速度（发现“位置”影响） |
| `swap_probe.py` | 尝试 clone+替换 lm_head 权重（更慢，失败尝试） |

结论与数字见 [`docs/DEEP_DIVE.md`](../docs/DEEP_DIVE.md)。
