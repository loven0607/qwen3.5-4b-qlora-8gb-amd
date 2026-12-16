"""Profile v3: find parent context of the 11s mm and inspect memory pressure."""
import os, time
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

SEQ = 512
MODEL = "models/Qwen3.5-4B"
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

for i in range(2):
    loss = model(input_ids=ids, labels=labels).loss
    loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()

print("alloc GB:", torch.cuda.memory_allocated() / 1e9, "reserved GB:", torch.cuda.memory_reserved() / 1e9, flush=True)
free, total = torch.cuda.mem_get_info()
print("free/used GB:", free / 1e9, (total - free) / 1e9, flush=True)

from torch.profiler import profile, ProfilerActivity

with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
    loss = model(input_ids=ids, labels=labels).loss
    loss.backward()
    opt.step(); opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()

print("after alloc GB:", torch.cuda.memory_allocated() / 1e9, "reserved:", torch.cuda.memory_reserved() / 1e9, flush=True)

for e in prof.events():
    if e.name == "aten::mm" and e.self_cuda_time_total > 3e8:
        print("SLOW MM:", e.self_cuda_time_total / 1e6, "s shapes:", getattr(e, "input_shapes", None))
        p = e
        chain = []
        for _ in range(15):
            chain.append(p.name)
            p = getattr(p, "cpu_parent", None)
            if p is None:
                break
        print("  chain:", " <- ".join(chain))
        # CPU-side details
        print("  cpu time ms:", e.cpu_time_total / 1e3, "device:", e.device_type, flush=True)
