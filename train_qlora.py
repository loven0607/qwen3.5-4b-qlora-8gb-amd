"""QLoRA fine-tune Qwen3.5-4B on Chinese dialogue + tool-call data.

See README.md for the full setup (Windows + ROCm, 8GB VRAM) and why this
script does NOT call peft.prepare_model_for_kbit_training.

Usage (smoke):
  python train_qlora.py --max-samples 200 --output-dir outputs/smoke
Usage (full):
  python train_qlora.py --epochs 1 --output-dir outputs/qlora-4b
"""
import argparse
import glob
import hashlib
import json
import math
import os
import random
import sys
import sysconfig
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.environ.get("QLORA_MODEL", os.path.join(BASE_DIR, "models", "Qwen3.5-4B"))
MOSS = os.environ.get("QLORA_MOSS", os.path.join(BASE_DIR, "datasets", "filtered", "moss-003-zh.jsonl"))
TOOLCALL = os.environ.get("QLORA_TOOLCALL",
                          os.path.join(BASE_DIR, "datasets", "filtered", "minimind-toolcall-zh.jsonl"))


def _setup_rocm_windows_env():
    """Windows + ROCm: make triton's runtime C compiler usable.

    Two Windows/ROCm gotchas this handles:
      1. CC/CXX must be the REAL compilers under
         `<venv>/Lib/site-packages/_rocm_sdk_devel/lib/llvm/bin/`.
         The `amdclang-cl.exe` that pip puts in `<venv>/Scripts/` is a shim and
         mangles arguments -> "cannot specify /Fo ... multiple source files".
      2. Linking a CPython extension needs MSVC + Windows SDK libs in `LIB`
         (we auto-detect the common install paths; override via MSVC_LIB_DIR /
         WINSDK_LIB_DIR if yours differ).
    """
    if os.name != "nt":
        return
    rocm = os.environ.get("ROCM_HOME") or os.path.join(
        sysconfig.get_paths()["purelib"], "_rocm_sdk_devel")
    if not os.path.isdir(rocm):
        print("[env] ROCm SDK not found at", rocm, "- skip CC/CXX setup")
        return
    os.environ.setdefault("ROCM_HOME", rocm)
    os.environ.setdefault("CC", os.path.join(rocm, "lib", "llvm", "bin", "amdclang-cl.exe"))
    os.environ.setdefault("CXX", os.path.join(rocm, "lib", "llvm", "bin", "amdclang++.exe"))
    os.environ.setdefault("DISTUTILS_USE_SDK", "1")

    if "LIB" not in os.environ:
        parts = []
        py_libs = os.path.join(sysconfig.get_config_var("installed_base") or sys.prefix, "libs")
        if os.path.isdir(py_libs):
            parts.append(py_libs)
        msvc = os.environ.get("MSVC_LIB_DIR")
        if not msvc:
            hits = []
            for pat in ("C:/Program Files/Microsoft Visual Studio/*/*/VC/Tools/MSVC/*/lib/x64",
                        "C:/Program Files (x86)/Microsoft Visual Studio/*/*/VC/Tools/MSVC/*/lib/x64",
                        "D:/VSBuildTools/install/VC/Tools/MSVC/*/lib/x64",
                        "C:/BuildTools/VC/Tools/MSVC/*/lib/x64"):
                hits += glob.glob(pat)
            msvc = hits[-1] if hits else None
        if msvc:
            parts.append(msvc)
        sdk = os.environ.get("WINSDK_LIB_DIR")
        if not sdk:
            hits = glob.glob("C:/Program Files (x86)/Windows Kits/10/Lib/*/um/x64")
            sdk = hits[-1] if hits else None
        if sdk:
            parts += [sdk, sdk.replace("/um/", "/ucrt/")]
        if parts:
            os.environ["LIB"] = ";".join(parts)
            print("[env] LIB =", os.environ["LIB"])

    # keep temp paths short: LLVM on Windows chokes on the 8.3 short name of
    # long user names (ADMINI~1) in temp paths
    if "TMPDIR" not in os.environ:
        tmp = os.environ.get("QLORA_TMP") or ("D:/tmp" if os.path.isdir("D:/") else
                                              os.path.join(os.environ.get("SystemDrive", "C:") + os.sep, "tmp"))
        os.makedirs(tmp, exist_ok=True)
        for k in ("TMPDIR", "TEMP", "TMP"):
            os.environ[k] = tmp


_setup_rocm_windows_env()

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, get_linear_schedule_with_warmup
from peft import LoraConfig, get_peft_model

# ---- FLA autotune on gfx1200: compiling every config is pathologically slow
# (some configs never finish, some exceed 64KB LDS). Keep only the smallest
# pipeline config: sorted by (num_stages, num_warps).
try:
    import triton.runtime.autotuner as _at
    _orig_at_init = _at.Autotuner.__init__

    def _patched_at_init(self, fn, arg_names, configs, *a, **k):
        if configs and len(configs) > 1:
            configs = [min(configs, key=lambda c: (getattr(c, "num_stages", 0), getattr(c, "num_warps", 0)))]
        return _orig_at_init(self, fn, arg_names, configs, *a, **k)

    _at.Autotuner.__init__ = _patched_at_init
except Exception as _e:  # pragma: no cover
    print("triton autotune patch skipped:", _e)


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def base_fingerprint(model_path):
    return {fn: sha256_of(os.path.join(model_path, fn))
            for fn in sorted(os.listdir(model_path))
            if fn.endswith(".safetensors") or fn in ("config.json", "tokenizer.json")}


def load_dataset(max_samples=0, seed=42):
    """Return list of dicts: {"messages": [...], "source": "moss"|"minimind"}"""
    items = []
    with open(MOSS, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            items.append({"messages": rec["messages"], "source": "moss"})
    with open(TOOLCALL, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            items.append({"messages": rec["conversations"], "source": "minimind"})
    rng = random.Random(seed)
    rng.shuffle(items)
    if max_samples:
        items = items[:max_samples]
    return items


class ChatDS(Dataset):
    """Pre-tokenized once at init (avoids re-tokenizing every __getitem__)."""
    def __init__(self, items, tokenizer, max_len, label="data"):
        self.examples = []
        t0 = time.time()
        for idx, item in enumerate(items):
            msgs = item["messages"]
            full = tokenizer.apply_chat_template(
                msgs, tokenize=True, add_generation_prompt=False, enable_thinking=False
            )
            if hasattr(full, "input_ids"):
                full = full.input_ids
            full = list(full)
            labels = [-100] * len(full)
            # Fast assistant-span detection: find token positions of the
            # assistant header produced by the chat template (<|im_start|>assistant\n)
            header = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
            hlen = len(header)
            for j in range(len(full) - hlen + 1):
                if full[j:j + hlen] == header:
                    # mark from end of header up to the matching end-of-turn token
                    k = j + hlen
                    while k < len(full) and full[k] != tokenizer.eos_token_id:
                        labels[k] = full[k]
                        k += 1
                    if k < len(full):
                        labels[k] = full[k]  # include the turn-end token for learning to stop
            self.examples.append((full[:max_len], labels[:max_len]))
            if (idx + 1) % 5000 == 0:
                print(f"  [{label}] tokenized {idx+1}/{len(items)} in {time.time()-t0:.0f}s", flush=True)

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ids, lbl = self.examples[idx]
        return {"input_ids": ids, "labels": lbl}


def collate(batch, pad_id):
    maxlen = max(len(b["input_ids"]) for b in batch)
    input_ids = torch.full((len(batch), maxlen), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), maxlen), -100, dtype=torch.long)
    attn = torch.zeros((len(batch), maxlen), dtype=torch.long)
    for i, b in enumerate(batch):
        n = len(b["input_ids"])
        input_ids[i, :n] = torch.tensor(b["input_ids"])
        labels[i, :n] = torch.tensor(b["labels"])
        attn[i, :n] = 1
    return {"input_ids": input_ids, "labels": labels, "attention_mask": attn}


def snapshot_lora(model):
    return {k: v.detach().float().cpu().clone() for k, v in model.named_parameters() if "lora_" in k}


def adapter_diff_report(init_sd, model):
    stats = []
    total_changed = total = 0
    for k, v in model.named_parameters():
        if "lora_" not in k:
            continue
        p0 = init_sd[k].float()
        p1 = v.detach().float().cpu()
        d = (p1 - p0).abs()
        n = p1.numel()
        changed = int((d > 0).sum().item())
        total += n
        total_changed += changed
        stats.append({
            "name": k,
            "numel": n,
            "changed": changed,
            "max_abs_diff": float(d.max().item()),
            "l2_diff": float(torch.norm(p1 - p0).item()),
            "init_norm": float(torch.norm(p0).item()),
            "final_norm": float(torch.norm(p1).item()),
        })
    return {"total_params": total, "changed_params": total_changed,
            "changed_ratio": total_changed / max(total, 1), "layers": stats}


def evaluate_loss(model, ds, collate_fn, n=32):
    model.eval()
    losses = []
    with torch.no_grad():
        for i in range(0, min(n, len(ds)), 4):
            batch = collate_fn([ds[j] for j in range(i, min(i + 4, len(ds)))])
            batch = {k: v.to("cuda:0") for k, v in batch.items()}
            out = model(**batch)
            losses.append(out.loss.item())
    model.train()
    return sum(losses) / max(len(losses), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output-dir", default=os.path.join(BASE_DIR, "outputs", "qlora-4b"))
    ap.add_argument("--eval-every", type=int, default=200)
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    print("== loading tokenizer ==", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("== base fingerprint (before) ==", flush=True)
    fp_before = base_fingerprint(MODEL_PATH)
    with open(os.path.join(args.output_dir, "base_sha256_before.json"), "w") as f:
        json.dump(fp_before, f, indent=2)

    print("== loading model 4bit ==", flush=True)
    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
    )
    try:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH, quantization_config=bnb, device_map={"": "cuda:0"}, use_kernels=False
        )
    except Exception:
        from transformers import Qwen3_5ForConditionalGeneration
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            MODEL_PATH, quantization_config=bnb, device_map={"": "cuda:0"}, use_kernels=False
        )
    # NOTE: do NOT use peft.prepare_model_for_kbit_training — it upcasts ALL non-4bit params
    # (incl. the 1.27GB tied lm_head/embed) to fp32, turning the lm_head matmuls into
    # super-slow fp32 GEMMs (~57 GFLOPS; measured 20s/step -> 1.8s/step after this change).
    for p in model.parameters():
        p.requires_grad = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    # bf16 CE: skip ForCausalLMLoss' `logits.float()` (adds ~1GB peak + fp32 grad path)
    def bf16_ce(logits, labels, vocab_size=None, num_items_in_batch=None,
                ignore_index=-100, shift_labels=None, **kw):
        if shift_labels is None:
            labels = torch.nn.functional.pad(labels, (0, 1), value=ignore_index)
            shift_labels = labels[..., 1:].contiguous()
        logits = logits.reshape(-1, logits.size(-1))
        shift_labels = shift_labels.reshape(-1).to(logits.device)
        return torch.nn.functional.cross_entropy(logits, shift_labels, ignore_index=ignore_index)

    model.loss_function = bf16_ce

    lcfg = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05,
        target_modules="all-linear", bias="none", task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lcfg)
    model.print_trainable_parameters()

    # initial adapter snapshot
    init_sd = snapshot_lora(model)
    torch.save(init_sd, os.path.join(args.output_dir, "adapter_init_snapshot.pt"))

    print("== preparing data ==", flush=True)
    items = load_dataset(args.max_samples, args.seed)
    n_eval = max(8, min(200, len(items) // 20))
    eval_items = items[:n_eval]
    train_items = items[n_eval:]
    ds_train = ChatDS(train_items, tokenizer, args.max_len, label="train")
    ds_eval = ChatDS(eval_items, tokenizer, args.max_len, label="eval")

    collate_fn = lambda b: collate(b, tokenizer.pad_token_id)
    loader = DataLoader(ds_train, batch_size=args.batch_size, shuffle=True,
                        collate_fn=collate_fn, num_workers=0)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    total_steps = args.epochs * math.ceil(len(loader) / args.grad_accum)
    sched = get_linear_schedule_with_warmup(opt, int(0.03 * total_steps), total_steps)
    print(f"train samples={len(train_items)} eval={len(eval_items)} steps={total_steps}", flush=True)

    log = open(os.path.join(args.output_dir, "train_log.txt"), "a", encoding="utf-8")
    model.train()
    step = 0
    micro = 0
    t0 = time.time()

    def log(msg):
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    for epoch in range(args.epochs):
        for batch_i, batch in enumerate(loader):
            batch = {k: v.to("cuda:0") for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss / args.grad_accum
            loss.backward()
            micro += 1
            if micro % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0
                )
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 10 == 0:
                    log(f"epoch {epoch} step {step}/{total_steps} loss {loss.item() * args.grad_accum:.4f} elapsed {time.time() - t0:.0f}s")
                if args.eval_every and step % args.eval_every == 0:
                    ev = evaluate_loss(model, ds_eval, collate_fn)
                    log(f"  [eval] step {step} eval_loss {ev:.4f}")
    # final eval
    ev = evaluate_loss(model, ds_eval, collate_fn)
    log(f"final eval_loss {ev:.4f}")

    print("== saving adapter & reports ==", flush=True)
    model.save_pretrained(os.path.join(args.output_dir, "final"))
    tokenizer.save_pretrained(os.path.join(args.output_dir, "final"))

    report = adapter_diff_report(init_sd, model)
    with open(os.path.join(args.output_dir, "adapter_diff_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    log(f"adapter diff: changed {report['changed_params']}/{report['total_params']} params ({report['changed_ratio']*100:.1f}%)")

    fp_after = base_fingerprint(MODEL_PATH)
    with open(os.path.join(args.output_dir, "base_sha256_after.json"), "w") as f:
        json.dump(fp_after, f, indent=2)
    same = fp_before == fp_after
    log(f"base sha256 unchanged: {same}")
    log(f"TRAINING DONE in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
