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
SEQ = 512
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb, device_map={"": "cuda:0"}, use_kernels=False)

# swap lm_head/embed weight to a fresh clone
W = model.lm_head.weight
print("old W ptr", W.data_ptr(), "dtype", W.dtype, "shape", tuple(W.shape), flush=True)
newW = torch.nn.Parameter(W.detach().clone())
model.lm_head.weight = newW
model.model.embed_tokens.weight = newW
print("new W ptr", newW.data_ptr(), flush=True)

model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
model.gradient_checkpointing_enable()
model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                                          target_modules="all-linear", bias="none", task_type="CAUSAL_LM"))
model.train()
ids = torch.randint(100, 20000, (1, SEQ), device="cuda:0")
labels = ids.clone()
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
torch.cuda.empty_cache()

for i in range(3):
    t = time.time()
    loss = model(input_ids=ids, labels=labels).loss
    loss.backward()
    opt.step(); opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    print(f"step {i}: {time.time()-t:.1f}s  free={free/1e9:.2f}GB alloc={torch.cuda.memory_allocated()/1e9:.2f}G resv={torch.cuda.memory_reserved()/1e9:.2f}G", flush=True)
