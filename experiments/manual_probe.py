import os, time
import torch
import triton.runtime.autotuner as _at

_orig = _at.Autotuner.__init__
def _p(self, fn, arg_names, configs, *a, **k):
    if configs and len(configs) > 1:
        configs = [min(configs, key=lambda c: (getattr(c, "num_stages", 0), getattr(c, "num_warps", 0)))]
    return _orig(self, fn, arg_names, configs, *a, **k)
_at.Autotuner.__init__ = _p

from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model

MODEL = "models/Qwen3.5-4B"
SEQ = int(os.environ.get("SEQ", "512"))
USE_BF16_CE = os.environ.get("BF16_CE", "0") == "1"

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb, device_map={"": "cuda:0"}, use_kernels=False)

# manual prep (instead of peft.prepare_model_for_kbit_training which upcasts all params to fp32)
for p in model.parameters():
    p.requires_grad = False
if os.environ.get("GC", "1") == "1":
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

if USE_BF16_CE:
    def bf16_ce(logits, labels, vocab_size=None, num_items_in_batch=None, ignore_index=-100, shift_labels=None, **kw):
        if shift_labels is None:
            labels = torch.nn.functional.pad(labels, (0, 1), value=ignore_index)
            shift_labels = labels[..., 1:].contiguous()
        logits = logits.reshape(-1, logits.size(-1))
        shift_labels = shift_labels.reshape(-1).to(logits.device)
        return torch.nn.functional.cross_entropy(logits, shift_labels, ignore_index=ignore_index)
    model.loss_function = bf16_ce

model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                                          target_modules="all-linear", bias="none", task_type="CAUSAL_LM"))
model.train()
print("lm_head weight dtype:", model.get_base_model().lm_head.weight.dtype,
      "embed:", model.get_base_model().model.embed_tokens.weight.dtype, flush=True)
import collections
c = collections.Counter(str(p.dtype) for p in model.parameters())
print("param dtypes:", dict(c), flush=True)
n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
print("trainable params:", n_train, flush=True)

ids = torch.randint(100, 20000, (1, SEQ), device="cuda:0")
labels = ids.clone()
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
torch.cuda.empty_cache()
print("loaded. alloc=%.2fGB resv=%.2fGB free=%.2fGB" % (
    torch.cuda.memory_allocated()/1e9, torch.cuda.memory_reserved()/1e9, torch.cuda.mem_get_info()[0]/1e9), flush=True)

for i in range(4):
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    loss = model(input_ids=ids, labels=labels).loss
    loss.backward()
    opt.step(); opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    print(f"step {i}: {time.time()-t:.1f}s loss={loss.item():.3f} peak={torch.cuda.max_memory_allocated()/1e9:.2f}GB alloc={torch.cuda.memory_allocated()/1e9:.2f} resv={torch.cuda.memory_reserved()/1e9:.2f} free={torch.cuda.mem_get_info()[0]/1e9:.2f}", flush=True)
