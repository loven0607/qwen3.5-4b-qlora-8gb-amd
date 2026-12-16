import torch, time, gc
import triton.runtime.autotuner as _at

_orig = _at.Autotuner.__init__
def _p(self, fn, arg_names, configs, *a, **k):
    if configs and len(configs) > 1:
        configs = [min(configs, key=lambda c: (getattr(c, "num_stages", 0), getattr(c, "num_warps", 0)))]
    return _orig(self, fn, arg_names, configs, *a, **k)
_at.Autotuner.__init__ = _p

from transformers import AutoModelForCausalLM, BitsAndBytesConfig
MODEL = "models/Qwen3.5-4B"
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb, device_map={"": "cuda:0"}, use_kernels=False)

W = model.lm_head.weight
T, H, V = 512, 2560, 248320
g = torch.randn(T, V, device="cuda", dtype=torch.bfloat16)

def t(fn, name, it=3):
    try:
        fn(); torch.cuda.synchronize(); s = time.time()
        for _ in range(it): fn()
        torch.cuda.synchronize()
        print(f"{name:44s} {(time.time()-s)/it*1000:8.1f} ms", flush=True)
    except Exception as e:
        print(name, "ERR", str(e)[:100], flush=True)

t(lambda: torch.mm(g, W.detach()), "1) mm(g, W) [model's lm_head]")

torch.cuda.empty_cache()
t(lambda: torch.mm(g, W.detach()), "2) after empty_cache")

Wc = W.detach().clone()
t(lambda: torch.mm(g, Wc), "3) mm(g, W.clone())")

print("W ptr:", W.data_ptr(), "Wc ptr:", Wc.data_ptr(), flush=True)

# free model and see
Wd = W.detach()
del model
gc.collect()
torch.cuda.empty_cache()
print("after del model: alloc=%.2fGB free=%.2fGB" % (torch.cuda.memory_allocated()/1e9, torch.cuda.mem_get_info()[0]/1e9), flush=True)
t(lambda: torch.mm(g, Wd), "4) mm(g, W) after del model")
t(lambda: torch.mm(g, Wc), "5) mm(g, Wc) after del model")
