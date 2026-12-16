import torch
from torch.utils._python_dispatch import TorchDispatchMode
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
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
model.gradient_checkpointing_enable()
model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                                          target_modules="all-linear", bias="none", task_type="CAUSAL_LM"))


def bf16_ce(logits, labels, vocab_size=None, num_items_in_batch=None, ignore_index=-100, shift_labels=None, **kw):
    print("BF16_CE CALLED", flush=True)
    if shift_labels is None:
        labels = torch.nn.functional.pad(labels, (0, 1), value=ignore_index)
        shift_labels = labels[..., 1:].contiguous()
    logits = logits.reshape(-1, logits.size(-1))
    shift_labels = shift_labels.reshape(-1).to(logits.device)
    return torch.nn.functional.cross_entropy(logits, shift_labels, ignore_index=ignore_index)


base_model = model.get_base_model()
print("base_model type:", type(base_model), flush=True)
base_model.loss_function = bf16_ce
print("base loss_function is bf16_ce:", base_model.loss_function is bf16_ce, flush=True)
model.train()
ids = torch.randint(100, 20000, (1, SEQ), device="cuda:0")
labels = ids.clone()
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)

# record ops involving the huge vocab dim
class Log(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.seen = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func in (torch.ops.aten.mm.default, torch.ops.aten.addmm.default, torch.ops.aten.bmm.default):
            a = args[0] if func != torch.ops.aten.addmm.default else args[1]
            b = args[1] if func != torch.ops.aten.addmm.default else args[2]
            big = False
            for t in (a, b):
                if isinstance(t, torch.Tensor):
                    if t.dim() >= 1 and max(t.shape) >= 100000:
                        big = True
            if big:
                def desc(t):
                    if t is None or not isinstance(t, torch.Tensor):
                        return str(t)
                    return f"{t.dtype} {tuple(t.shape)} stride={t.stride()} contig={t.is_contiguous()} dev={t.device}"
                print("BIG OP", func, "A:", desc(a), "B:", desc(b), flush=True)
        return func(*args, **(kwargs or {}))

print("=== measuring under dispatch log ===", flush=True)
with Log():
    loss = model(input_ids=ids, labels=labels).loss
    print("loss", loss.item(), flush=True)
    loss.backward()
print("done", flush=True)
