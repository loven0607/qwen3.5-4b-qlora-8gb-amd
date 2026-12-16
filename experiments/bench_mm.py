import torch, time

print("torch:", torch.__version__, torch.cuda.get_device_name(0))

def bench(dtype, n=4096, iters=5):
    a = torch.randn(n, n, device="cuda", dtype=dtype)
    b = torch.randn(n, n, device="cuda", dtype=dtype)
    for _ in range(2):
        c = a @ b
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(iters):
        c = a @ b
    torch.cuda.synchronize()
    dt = (time.time() - t) / iters
    flops = 2 * n**3
    print(f"{dtype}: {dt*1000:.1f} ms -> {flops/dt/1e12:.2f} TFLOPS", flush=True)

for dt in [torch.float32, torch.float16, torch.bfloat16]:
    bench(dt)

# 4bit linear benchmark
from bitsandbytes.nn import Linear4bit, Params4bit
import bitsandbytes as bnb
print("bnb:", bnb.__version__, flush=True)
x = torch.randn(1, 512, 2560, device="cuda", dtype=torch.bfloat16)
lin = torch.nn.Linear(2560, 2560, bias=False).cuda().to(torch.bfloat16)
params = Params4bit(lin.weight.data, requires_grad=False).cuda()
q = Linear4bit(2560, 2560, bias=False, compute_dtype=torch.bfloat16, quant_type="nf4", compress_statistics=True, quant_storage=torch.uint8)
q.weight = params; q.cuda()
for _ in range(3):
    y = q(x)
torch.cuda.synchronize()
t = time.time()
for _ in range(10):
    y = q(x)
torch.cuda.synchronize()
print(f"Linear4bit 512x2560x2560: {(time.time()-t)/10*1000:.1f} ms", flush=True)

w16 = lin.weight
for _ in range(3):
    y = torch.nn.functional.linear(x, w16)
torch.cuda.synchronize()
t = time.time()
for _ in range(10):
    y = torch.nn.functional.linear(x, w16)
torch.cuda.synchronize()
print(f"Linear bf16  512x2560x2560: {(time.time()-t)/10*1000:.1f} ms", flush=True)
