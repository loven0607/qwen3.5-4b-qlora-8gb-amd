import torch, time

dev = "cuda"
T, H, V = 512, 2560, 248320
W = torch.randn(V, H, device=dev, dtype=torch.bfloat16)
g = torch.randn(T, V, device=dev, dtype=torch.bfloat16)
h = torch.randn(T, H, device=dev, dtype=torch.bfloat16)


def t(fn, name, it=3):
    try:
        fn(); torch.cuda.synchronize()
        s = time.time()
        for _ in range(it):
            fn()
        torch.cuda.synchronize()
        print(f"{name:34s} {(time.time()-s)/it*1000:8.1f} ms", flush=True)
    except Exception as e:
        print(name, "ERR", type(e).__name__, str(e)[:120], flush=True)


t(lambda: torch.mm(g, W), "bwd-dgrad mm before")
t(lambda: torch.nn.functional.linear(h, W), "fwd linear before")

# fill GPU memory to leave ~0.5GB free
free, total = torch.cuda.mem_get_info()
print("free before fill GB:", free / 1e9, "total:", total / 1e9, flush=True)
dummies = []
try:
    while True:
        free, total = torch.cuda.mem_get_info()
        if free < 700 * 1024 * 1024:
            break
        dummies.append(torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device=dev))
except Exception as e:
    print("fill stop:", type(e).__name__, str(e)[:120], flush=True)
free, total = torch.cuda.mem_get_info()
print("free after fill GB:", free / 1e9, "dummy blocks:", len(dummies), flush=True)

t(lambda: torch.mm(g, W), "bwd-dgrad mm under pressure")
t(lambda: torch.nn.functional.linear(h, W), "fwd linear under pressure")
