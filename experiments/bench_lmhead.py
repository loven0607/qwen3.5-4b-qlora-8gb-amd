import torch, time

dev = "cuda"
T, H, V = 512, 2560, 248320
h = torch.randn(T, H, device=dev, dtype=torch.bfloat16)
W = torch.randn(V, H, device=dev, dtype=torch.bfloat16)
g = torch.randn(T, V, device=dev, dtype=torch.bfloat16)


def t(fn, name, it=3):
    fn(); torch.cuda.synchronize()
    s = time.time()
    for _ in range(it):
        fn()
    torch.cuda.synchronize()
    dt = (time.time() - s) / it
    print(f"{name:42s} {dt*1000:8.1f} ms", flush=True)


t(lambda: torch.nn.functional.linear(h, W), "fwd linear (T,H)x(H,V)")
t(lambda: torch.mm(g, W), "bwd dgrad (T,V)x(V,H)")

# chunked over vocab
def chunked_fwd(chunk):
    outs = []
    for i in range(0, V, chunk):
        outs.append(torch.mm(h, W[i:i + chunk].t()))
    return outs

for ch in [8192, 16384, 32768, 65536, 124160]:
    t(lambda ch=ch: chunked_fwd(ch), f"fwd chunked vocab={ch}")

def chunked_dgrad(chunk):
    acc = None
    for i in range(0, V, chunk):
        p = torch.mm(g[:, i:i + chunk], W[i:i + chunk])
        acc = p if acc is None else acc + p
    return acc

for ch in [16384, 32768, 65536]:
    t(lambda ch=ch: chunked_dgrad(ch), f"bwd dgrad chunked vocab={ch}")
