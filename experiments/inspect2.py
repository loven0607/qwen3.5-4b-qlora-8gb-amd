import torch, time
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


def t(fn, name, it=5):
    fn(); torch.cuda.synchronize(); s = time.time()
    for _ in range(it): fn()
    torch.cuda.synchronize()
    print(f"{name:38s} {(time.time()-s)/it*1000:7.1f} ms", flush=True)


h = torch.randn(T, H, device="cuda", dtype=torch.bfloat16)
g = torch.randn(T, V, device="cuda", dtype=torch.bfloat16)

t(lambda: torch.nn.functional.linear(h, W), "F.linear(h, W) [W requires_grad]")
Wd = W.detach()
t(lambda: torch.nn.functional.linear(h, Wd), "F.linear(h, W.detach())")
t(lambda: torch.mm(h, W.t()), "mm(h, W.t())")
t(lambda: torch.mm(h, Wd.t()), "mm(h, Wd.t())")
t(lambda: torch.mm(g, W), "mm(g, W)")
t(lambda: torch.mm(g, Wd), "mm(g, Wd)")

W2 = torch.randn_like(W)
t(lambda: torch.nn.functional.linear(h, W2), "F.linear(h, fresh randn W2)")
t(lambda: torch.nn.functional.linear(h, W2.detach()), "F.linear(h, W2.detach())")
t(lambda: torch.mm(g, W2.detach()), "mm(g, W2.detach())")

# try fresh h/g
h2 = torch.randn(T, H, device="cuda", dtype=torch.bfloat16)
g2 = torch.randn(T, V, device="cuda", dtype=torch.bfloat16)
t(lambda: torch.nn.functional.linear(h2, Wd), "F.linear(h2, Wd)")
t(lambda: torch.mm(g2, Wd), "mm(g2, Wd)")

torch.cuda.empty_cache()
t(lambda: torch.mm(g2, Wd), "mm(g2, Wd) after empty_cache")

# smaller vocab check: is it the V=248320 size?
for v in [100000, 50000, 20000]:
    Ws = W[:v].detach().contiguous()
    gs = torch.randn(T, v, device="cuda", dtype=torch.bfloat16)
    t(lambda: torch.mm(gs, Ws), f"mm gs[{v}] x Ws[{v},2560]", it=3)
    hs = h
    t(lambda: torch.nn.functional.linear(hs, Ws), f"linear h x Ws[{v},2560]", it=3)
