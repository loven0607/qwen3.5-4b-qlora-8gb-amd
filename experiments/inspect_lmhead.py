import torch
import triton.runtime.autotuner as _at

_orig = _at.Autotuner.__init__
def _p(self, fn, arg_names, configs, *a, **k):
    if configs and len(configs) > 1:
        configs = [min(configs, key=lambda c: (getattr(c, "num_stages", 0), getattr(c, "num_warps", 0)))]
    return _orig(self, fn, arg_names, configs, *a, **k)
_at.Autotuner.__init__ = _p

from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
MODEL = "models/Qwen3.5-4B"
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb, device_map={"": "cuda:0"}, use_kernels=False)

lm = model.lm_head
print("lm_head type:", type(lm), flush=True)
w = lm.weight
print("lm_head.weight type:", type(w), "dtype:", w.dtype, "shape:", tuple(w.shape), flush=True)
try:
    print("stride:", w.stride(), "contig:", w.is_contiguous(), flush=True)
except Exception as e:
    print("stride err:", e, flush=True)
try:
    print("quant_state:", w.quant_state, flush=True)
except Exception as e:
    print("no quant_state:", e, flush=True)

emb = model.model.embed_tokens if hasattr(model.model, 'embed_tokens') else None
print("embed type:", type(emb), type(emb.weight), emb.weight.dtype if emb is not None else None, flush=True)
print("same storage:", (emb.weight.data_ptr() == w.data_ptr()) if emb is not None else None, flush=True)

# one layer linear type
lay = model.model.layers[0].mlp if hasattr(model.model,'layers') else None
print("layer0 mlp:", type(lay.gate_proj) if lay else None, flush=True)

# time the actual lm_head weight mm
import time
if w.dtype == torch.bfloat16 or w.dtype == torch.float16:
    W = w.detach()
    h = torch.randn(512, W.shape[1], device="cuda", dtype=torch.bfloat16)
    g = torch.randn(512, W.shape[0], device="cuda", dtype=torch.bfloat16)
    def t(fn, name, it=3):
        fn(); torch.cuda.synchronize(); s=time.time()
        for _ in range(it): fn()
        torch.cuda.synchronize(); print(f"{name:30s} {(time.time()-s)/it*1000:.1f} ms", flush=True)
    t(lambda: torch.nn.functional.linear(h, W), "model lm_head weight fwd")
    t(lambda: torch.mm(g, W), "model lm_head weight dgrad")
else:
    print("weight is not plain bf16/fp16 — need to look deeper", flush=True)
