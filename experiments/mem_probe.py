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
SEQ = 512
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb, device_map={"": "cuda:0"}, use_kernels=False)
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
model.gradient_checkpointing_enable()
model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                                          target_modules="all-linear", bias="none", task_type="CAUSAL_LM"))
model.train()

print("after load: alloc=%.2fGB peak=%.2fGB resv=%.2fGB" % (
    torch.cuda.memory_allocated() / 1e9, torch.cuda.max_memory_allocated() / 1e9, torch.cuda.memory_reserved() / 1e9), flush=True)

# breakdown by top-level modules
mods = {}
for n, p in model.named_parameters():
    top = n.split(".")[0]
    mods[top] = mods.get(top, 0) + p.numel() * p.element_size()
print("param bytes by top module (GB):", {k: round(v / 1e9, 3) for k, v in sorted(mods.items(), key=lambda x: -x[1])[:8]}, flush=True)

n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
print("trainable params:", n_train, "=", round(n_train * 2 / 1e9, 3), "GB bf16", flush=True)

ids = torch.randint(100, 20000, (1, SEQ), device="cuda:0")
labels = ids.clone()
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)

torch.cuda.reset_peak_memory_stats()
loss = model(input_ids=ids, labels=labels).loss
print("after fwd: alloc=%.2fGB peak=%.2fGB" % (torch.cuda.memory_allocated() / 1e9, torch.cuda.max_memory_allocated() / 1e9), flush=True)
loss.backward()
print("after bwd: alloc=%.2fGB peak=%.2fGB" % (torch.cuda.memory_allocated() / 1e9, torch.cuda.max_memory_allocated() / 1e9), flush=True)
opt.step(); opt.zero_grad(set_to_none=True)
print("after opt: alloc=%.2fGB peak=%.2fGB resv=%.2fGB" % (
    torch.cuda.memory_allocated() / 1e9, torch.cuda.max_memory_allocated() / 1e9, torch.cuda.memory_reserved() / 1e9), flush=True)
