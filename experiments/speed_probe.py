"""One-step training speed probe for Qwen3.5-4B on ROCm.

Usage:
  python speed_probe.py
  set TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 && python speed_probe.py
"""
import os
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

MODEL = "models/Qwen3.5-4B"
SEQ = 512

# --- patch: truncate triton autotune configs to 1 (avoids pathological LLVM compile times on gfx1200) ---
import triton.runtime.autotuner as _at

_orig_at_init = _at.Autotuner.__init__


def _patched_at_init(self, fn, arg_names, configs, *a, **k):
    if configs and len(configs) > 1:
        # pick the smallest pipeline config (avoids both OOR shared memory and pathological LLVM compile times)
        configs = [
            min(
                configs,
                key=lambda c: (
                    getattr(c, "num_stages", 0),
                    getattr(c, "num_warps", 0),
                    str(sorted((getattr(c, "kwargs", None) or {}).items())),
                ),
            )
        ]
    return _orig_at_init(self, fn, arg_names, configs, *a, **k)


_at.Autotuner.__init__ = _patched_at_init
print("autotune configs truncated to 1", flush=True)

print("AOTRITON env:", os.environ.get("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "not set"), flush=True)

tok = AutoTokenizer.from_pretrained(MODEL)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

bnb = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
)
t0 = time.time()
model = AutoModelForCausalLM.from_pretrained(
    MODEL, quantization_config=bnb, device_map={"": "cuda:0"}, use_kernels=False
)
model = prepare_model_for_kbit_training(model)
model.gradient_checkpointing_enable()
model = get_peft_model(model, LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05,
    target_modules="all-linear", bias="none", task_type="CAUSAL_LM",
))
model.train()
print(f"model loaded in {time.time()-t0:.1f}s", flush=True)

ids = torch.randint(100, 20000, (1, SEQ), device="cuda:0")
labels = ids.clone()
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)

for step in range(3):
    t = time.time()
    out = model(input_ids=ids, labels=labels)
    loss = out.loss
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    print(f"step {step}: {time.time()-t:.1f}s  loss={loss.item():.4f}", flush=True)
