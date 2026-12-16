"""Profile one QLoRA step to find where the 18.5s goes."""
import os, sys, time
import torch
import triton.runtime.autotuner as _at

_orig_at_init = _at.Autotuner.__init__


def _patched_at_init(self, fn, arg_names, configs, *a, **k):
    if configs and len(configs) > 1:
        configs = [min(configs, key=lambda c: (getattr(c, "num_stages", 0), getattr(c, "num_warps", 0)))]
    return _orig_at_init(self, fn, arg_names, configs, *a, **k)


_at.Autotuner.__init__ = _patched_at_init

from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

SEQ = int(os.environ.get("SEQ", "512"))
GC = os.environ.get("GC", "1") == "1"

MODEL = "models/Qwen3.5-4B"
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
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=GC)
if GC:
    model.gradient_checkpointing_enable()
model = get_peft_model(model, LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05,
    target_modules="all-linear", bias="none", task_type="CAUSAL_LM",
))
model.train()
print(f"loaded in {time.time()-t0:.1f}s gc={GC} seq={SEQ}", flush=True)

ids = torch.randint(100, 20000, (1, SEQ), device="cuda:0")
labels = ids.clone()
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)

for i in range(2):
    t = time.time()
    loss = model(input_ids=ids, labels=labels).loss
    loss.backward()
    opt.step(); opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    print(f"warm step {i}: {time.time()-t:.1f}s", flush=True)

from torch.profiler import profile, ProfilerActivity

with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    loss = model(input_ids=ids, labels=labels).loss
    loss.backward()
    opt.step(); opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()

print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=30), flush=True)
