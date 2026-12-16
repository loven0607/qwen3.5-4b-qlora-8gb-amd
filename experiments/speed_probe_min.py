import os
import time
import torch
import triton.runtime.autotuner as _at

_orig = _at.Autotuner.__init__


def _p(self, fn, arg_names, configs, *a, **k):
    if configs and len(configs) > 1:
        configs = [min(configs, key=lambda c: (getattr(c, "num_stages", 0), getattr(c, "num_warps", 0)))]
    return _orig(self, fn, arg_names, configs, *a, **k)


_at.Autotuner.__init__ = _p

from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

MODEL = "models/Qwen3.5-4B"
SEQ = int(os.environ.get("SEQ", "512"))
EMPTY_CACHE = os.environ.get("EMPTY_CACHE", "0") == "1"
tok = AutoTokenizer.from_pretrained(MODEL)
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb, device_map={"": "cuda:0"}, use_kernels=False)
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
model.gradient_checkpointing_enable()
model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                                          target_modules="all-linear", bias="none", task_type="CAUSAL_LM"))
model.train()
ids = torch.randint(100, 20000, (1, SEQ), device="cuda:0")
labels = ids.clone()
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
if EMPTY_CACHE:
    torch.cuda.empty_cache()

print("loaded. allocated=%.2fGB reserved=%.2fGB" % (
    torch.cuda.memory_allocated() / 1e9, torch.cuda.memory_reserved() / 1e9), flush=True)
free, total = torch.cuda.mem_get_info()
print("gpu free=%.2fGB total=%.2fGB" % (free / 1e9, total / 1e9), flush=True)

for i in range(4):
    t = time.time()
    loss = model(input_ids=ids, labels=labels).loss
    loss.backward()
    opt.step(); opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    if EMPTY_CACHE:
        torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info()
    print(f"step {i}: {time.time()-t:.1f}s  loss={loss.item():.4f}  free={free/1e9:.2f}GB alloc={torch.cuda.memory_allocated()/1e9:.2f}G resv={torch.cuda.memory_reserved()/1e9:.2f}G", flush=True)
