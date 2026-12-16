"""Verify triton-windows works on AMD ROCm (gfx1200)."""
import os
import torch
import triton
import triton.language as tl

print("torch:", torch.__version__, "triton:", triton.__version__, flush=True)
print("device:", torch.cuda.get_device_name(0), flush=True)


@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n
    x = tl.load(x_ptr + idx, mask=mask, other=0)
    y = tl.load(y_ptr + idx, mask=mask, other=0)
    tl.store(out_ptr + idx, x + y, mask=mask)


x = torch.randn(4096, device="cuda:0", dtype=torch.float32)
y = torch.randn(4096, device="cuda:0", dtype=torch.float32)
out = torch.empty_like(x)
add_kernel[(16,)](x, y, out, x.numel(), BLOCK=256)
torch.cuda.synchronize()
err = (out - (x + y)).abs().max().item()
print("TRITON KERNEL OK, max err:", err, flush=True)
