"""Test flash-linear-attention gated delta rule kernel on gfx1200 (Windows ROCm)."""
import time
import torch

print("torch:", torch.__version__, flush=True)
print("device:", torch.cuda.get_device_name(0), flush=True)

B, H, T, D = 1, 4, 64, 64
torch.manual_seed(0)
q = torch.randn(B, H, T, D, device="cuda", dtype=torch.bfloat16) * 0.1
k = torch.randn(B, H, T, D, device="cuda", dtype=torch.bfloat16) * 0.1
v = torch.randn(B, H, T, D, device="cuda", dtype=torch.bfloat16) * 0.1
g = torch.rand(B, H, T, device="cuda", dtype=torch.float32) * 0.1
beta = torch.rand(B, H, T, device="cuda", dtype=torch.bfloat16)

t0 = time.time()
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
o, s = chunk_gated_delta_rule(q, k, v, g, beta)
torch.cuda.synchronize()
print("FLA chunk_gated_delta_rule OK in %.1fs" % (time.time() - t0), flush=True)
print("out:", tuple(o.shape), o.dtype, "finite:", torch.isfinite(o).all().item(), flush=True)

# quick backward
o.sum().backward()
print("backward OK, q.grad finite:", torch.isfinite(q.grad).all().item(), flush=True)
