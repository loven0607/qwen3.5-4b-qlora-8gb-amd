# 8GB A 卡 + Windows ROCm：把 Qwen3.5-4B（混合注意力）QLoRA 从 20s/step 打到 1.8s/step

> 单卡 AMD RX 9060 XT **8GB** / Windows 11 / PyTorch ROCm 实测。
> 中文说明为主，English TL;DR 在文末。
>
> **背景**：Qwen3.5 是混合注意力架构（3/4 层 Gated DeltaNet + 1/4 层全注意力）。
> 在 Windows + ROCm 上，没有官方优化的线性注意力内核 → PyTorch 参考实现慢到没法训
> （30–38 s/step）。后来用 `triton-windows` + `flash-linear-attention (FLA)` 把内核
> 跑起来，又遇到 **peft 把 lm_head 升成 fp32** 的大坑（单步 20 s）。本文记录
> 全部 5 个坑的定位与修法，并附可复现脚本。

## 效果一览

| 指标（Qwen3.5-4B QLoRA, batch=1, gradient checkpointing on） | 修复前 | 修复后 |
|---|---:|---:|
| seq=512 单步 | 20 s（~27 tok/s） | **1.8 s**（~285 tok/s） |
| seq=1024 单步 | — | ~3.1 s（配 bf16 CE） |
| 加载后显存 | 4.52 GB | 3.25 GB |
| 单步峰值显存 | 6.30 GB | **5.29 GB**（seq512）/ 5.38 GB（seq1024） |
| 步后空闲显存 | 0.50 GB | 1.75 GB / 1.52 GB |

## 修了什么（5 个坑）

| # | 问题 | 根因 | 修复 |
|---|---|---|---|
| 1 | triton 在 Windows ROCm 上编译失败（multiple source files / no such file） | PATH 命中的 `venv\Scripts\amdclang-cl.exe` 是 pip **shim**；且 triton 的 `is_clang_cl()` 不认 `amdclang*` 名字、缺 `/SUBSYSTEM:CONSOLE` | `CC`/`CXX` 用绝对路径指向 `_rocm_sdk_devel\lib\llvm\bin\` 真编译器 + `patches/patch_triton_build.py` |
| 2 | FLA 导入失败（`DeviceMesh` / `_distributed_c10d`） | Windows ROCm 版 torch 没编 `torch.distributed`，FLA 在 import 时就引用了它 | `patches/patch_fla_dist.py`（import 回退到空桩） |
| 3 | FLA autotune 编译卡死 / 超 LDS | 逐 config 编译，gfx1200 上某些 config 20+ 分钟编不完；有的 config 超 64KB LDS | `train_qlora.py` 里截断 autotune config，只留 `(num_stages,num_warps)` 最小的 1 组 |
| 4 | **单步 20 s，GPU 没吃满** | `peft.prepare_model_for_kbit_training` 把**所有非 4bit 参数**（含 1.27 GB 的 tied lm_head/embed）**升成 fp32** → lm_head 巨型 fp32 GEMM（实测 57 GFLOPS，慢 ~1000 倍）；显存还顶满溢出到 Windows **共享显存**（PCIe） | **手动准备**（冻结参数 + 梯度检查点 + input require grads，不做 fp32 升档）；lm_head 等保持 bf16 |
| 5 | loss 阶段峰值多 ~1 GB | transformers `ForCausalLMLoss` 的 `logits = logits.float()`（508 MB fp32 副本 + fp32 CE） | `train_qlora.py` 里的 `bf16_ce`（自定义 loss，跳过 `.float()`） |

完整排查过程、数字证据、失败尝试：[`docs/DEEP_DIVE.md`](docs/DEEP_DIVE.md)。
补丁说明：[`patches/README.md`](patches/README.md)。

## 环境（本次实测通过的版本）

| 组件 | 版本 |
|---|---|
| GPU | AMD Radeon RX 9060 XT 8GB（gfx1200 / RDNA4），驱动 Adrenalin 26.7.1 |
| OS | Windows 11（x64）+ Python 3.12 |
| PyTorch | `2.9.1+rocmsdk20260116`（ROCm 7.2 的 Windows wheel，从 `repo.radeon.com/rocm/windows/rocm-rel-7.2` 装，需配套的 `rocm_sdk_*` wheels） |
| triton | `triton-windows==3.6.0.post25` |
| flash-linear-attention | `0.5.2`（含 `fla-core`、`einops`） |
| transformers / peft / bitsandbytes | `5.27.1` / `0.22.0` / `0.51.0` |
| 模型 | `Qwen/Qwen3.5-4B`（ModelScope 同名仓库，多模态架构 `Qwen3_5ForConditionalGeneration`，文本 4B、vocab 248320） |

> ⚠️ 版本敏感：补丁按上述版本写。AMD 的 Windows ROCm / torch wheel 安装步骤会随版本变，
> 请以 AMD 官方「PyTorch for Windows」文档为准；装了别的 torch 版本的话，triton/FLA
> 的兼容问题可能要重调。

## 快速开始

```bash
git clone https://github.com/loven0607/qwen3.5-4b-qlora-8gb-amd
cd qwen3.5-4b-qlora-8gb-amd

# 1) 建 venv，装 Windows ROCm 版 PyTorch（见上表）以及依赖：
pip install transformers==5.27.1 peft==0.22.0 bitsandbytes==0.51.0 accelerate datasets trl einops modelscope
pip install triton-windows==3.6.0.post25 flash-linear-attention==0.5.2

# 2) 打补丁（幂等，可重复运行）
python patches/patch_triton_build.py
python patches/patch_fla_dist.py

# 3) 下载模型（放到 models/Qwen3.5-4B，不进 git）
python -c "from modelscope import snapshot_download; snapshot_download('Qwen/Qwen3.5-4B', local_dir='models/Qwen3.5-4B')"

# 4) 下载数据 + 中文过滤（数据/输出都不进 git）
python download_datasets.py     # -> datasets/
python filter_zh.py             # -> datasets/filtered/*.jsonl

# 5) 冒烟（200 条，验证环境）+ 正式训练
python train_qlora.py --max-samples 200 --grad-accum 4 --eval-every 0 --output-dir outputs/smoke
python train_qlora.py --epochs 1 --max-len 1024 --max-samples 1000 --output-dir outputs/qlora-4b

# 6) 评测（baseline / 训练后 / 对比）
python eval/run_eval.py --out eval/results/baseline.json
python eval/run_eval.py --adapter outputs/qlora-4b/final --out eval/results/after.json
python eval/compare.py eval/results/baseline.json eval/results/after.json
```

`train_qlora.py` 会在 import torch 之前自动设置 Windows/ROCm 需要的环境变量
（`CC`/`CXX`/`ROCM_HOME`/`LIB`/短 `TMPDIR`），并打上 autotune 截断 patch。
单独跑 `experiments/` 下的脚本时，先 `source eval/rocm_env.sh`（Git Bash）。

路径/环境变量：`QLORA_MODEL`（模型目录，默认 `models/Qwen3.5-4B`）、
`QLORA_MOSS`、`QLORA_TOOLCALL`（过滤后的数据文件）、`QLORA_TMP`（短临时目录）。

## 目录结构

```
train_qlora.py           QLoRA 训练主脚本（自动环境 + bf16 修复）
filter_zh.py             数据集中文过滤（去英文样本）
download_datasets.py     魔搭数据集下载（并发、原始 URL）
eval/                    自造评测集（QA 50 题 + 工具调用 20 题）+ 评测/对比脚本 + rocm_env.sh
patches/                 triton / FLA 的 Windows 兼容补丁 + diff + 说明
docs/DEEP_DIVE.md        完整排查过程与证据（5 个坑、profiling、失败尝试、算力账）
experiments/             当时用的诊断/基准探针脚本（profile、dispatch log、bench…）
```

## 数据与来源（引用，不重传）

训练数据为公开数据集，本仓库**不包含**数据本体，只给来源与过滤脚本：

| 用途 | 来源（ModelScope） | 说明 |
|---|---|---|
| 对话 | `mxnaxvex/moss-003-sft-data-10w`（`moss-003-sft-data_10w.jsonl`） | 过滤后保留 76,406 / 100,000 条（去英文） |
| 工具调用 | `a412657308/minimind_dataset_fzkun` 的 `sft_tool_call_final.jsonl` | 保留 4,600 / 20,907 条（中文为主的） |
| （已弃用） | `iic/MSAgent-Pro` | 99.6% 英文，剔英后只剩几十条，不用 |

模型：`Qwen/Qwen3.5-4B`（ModelScope）。许可与使用条款以原仓库为准。
过滤规则见 `filter_zh.py`（按 user/assistant 的 CJK 占比判定）。

## 注意事项 / 局限

- 这是 **单卡 8GB 的土法**，不是通用方案：`train_qlora.py` 里多处是 gfx1200 +
  Windows + 这套版本专属的 workaround。
- **别关 gradient checkpointing**：实测关掉后峰值 10 GB（溢出），反而更慢。
- **首次跑新形状/新 dtype 会重新编译 triton 内核**（实测 ~100 s），之后走
  `~/.triton/cache` 秒过；第一步慢不代表卡住。
- Windows 上 `causal_conv1d` 没装，transformers 会落回 torch 参考实现
  （有 warning），影响不大。
- 自造评测集（50 + 20 题）只用来检测「训练前后有没有变差 / 变好」，样本小、
  关键词判分，**不是权威 benchmark**。
- 8GB 卡上全量 81k 条（89.4M token）约 87 h；实用做法是先抽 1000 条（~30 分钟）。

## 许可

[MIT](LICENSE)（代码、文档、自造评测集）。

## 致谢

[triton-windows](https://github.com/woct0rdho/triton-windows)（让 Windows+ROCm 用上
triton）、[flash-linear-attention](https://github.com/fla-org/flash-linear-attention)
（Gated DeltaNet 内核）、[bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes)、
[transformers](https://github.com/huggingface/transformers) / [peft](https://github.com/huggingface/peft)、
以及 MOSS / MiniMind 等公开数据集的作者。

---

## English TL;DR

Tuning **Qwen3.5-4B** (hybrid Gated-DeltaNet + full attention) with **QLoRA on a
single 8 GB AMD GPU under Windows + ROCm**: went from **20 s/step → 1.8 s/step**
(seq 512) and peak VRAM 6.3 GB → 5.3 GB. Root causes fixed:

1. triton-windows' `amdclang-cl` lookup is broken on Windows/ROCm: use the real
   compiler in `_rocm_sdk_devel\lib\llvm\bin` (not the pip shim in `venv\Scripts`)
   and patch triton's `is_clang_cl()/is_clang()` + add `/SUBSYSTEM:CONSOLE`.
2. flash-linear-attention fails to import on torch builds without
   `torch.distributed` (Windows ROCm) — patch with a stub fallback.
3. FLA autotune compiles every config on gfx1200 (some take 20+ min, some exceed
   64 KB LDS) — keep only the smallest pipeline config.
4. **The big one**: `peft.prepare_model_for_kbit_training` upcasts *all* non-4bit
   params (including the 1.27 GB tied lm_head/embed) to fp32 → giant fp32 GEMMs
   (57 GFLOPS) + VRAM spillover to Windows shared memory. Do the prep manually and
   keep bf16.
5. `ForCausalLMLoss`'s `logits.float()` costs ~1 GB peak — use a bf16 CE loss.

See [`docs/DEEP_DIVE.md`](docs/DEEP_DIVE.md) for the full investigation, numbers
and dead ends. MIT licensed.
