"""Fixed evaluation for Qwen3.5-4B (baseline or base+adapter).

Usage:
  python eval/run_eval.py --out eval/results/baseline.json
  python eval/run_eval.py --adapter outputs/qlora-4b/final --out eval/results/after.json
"""
import argparse
import hashlib
import json
import math
import os
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(os.path.dirname(EVAL_DIR))
MODEL_PATH = os.environ.get("QLORA_MODEL", os.path.join(BASE_DIR, "models", "Qwen3.5-4B"))


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1024 * 1024 * 8)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def base_fingerprint(model_path):
    fp = {}
    for fn in sorted(os.listdir(model_path)):
        if fn.endswith(".safetensors") or fn in ("config.json", "tokenizer.json"):
            fp[fn] = sha256_of(os.path.join(model_path, fn))
    return fp


def load_model(adapter=None):
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    kwargs = dict(quantization_config=bnb, device_map={"": "cuda:0"}, use_kernels=False)
    try:
        model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, **kwargs)
    except Exception as e:
        print("AutoModelForCausalLM failed, trying Qwen3_5ForConditionalGeneration:", e)
        from transformers import Qwen3_5ForConditionalGeneration
        model = Qwen3_5ForConditionalGeneration.from_pretrained(MODEL_PATH, **kwargs)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model


@torch.no_grad()
def generate(model, tokenizer, prompt, max_new_tokens=128):
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda:0")
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
    )
    gen = out[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(gen, skip_special_tokens=True).strip()


@torch.no_grad()
def calc_ppl(model, tokenizer, text):
    ids = tokenizer(text, return_tensors="pt").input_ids.to("cuda:0")
    if ids.shape[1] > 2048:
        ids = ids[:, :2048]
    out = model(input_ids=ids, labels=ids)
    return math.exp(out.loss.item())


def run(args):
    t0 = time.time()
    print("loading tokenizer...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("loading model (4bit)...", flush=True)
    model = load_model(args.adapter)

    result = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": MODEL_PATH,
        "adapter": args.adapter,
        "base_sha256": base_fingerprint(MODEL_PATH),
    }

    # ---- QA ----
    qa_items = [json.loads(l) for l in open(os.path.join(EVAL_DIR, "qa_zh_50.jsonl"), encoding="utf-8") if l.strip()]
    if args.limit:
        qa_items = qa_items[: args.limit]
    qa_out, qa_ok, by_cat = [], 0, {}
    for it in qa_items:
        msgs = [{"role": "user", "content": it["q"]}]
        prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ans = generate(model, tokenizer, prompt, 320)
        ok = any(e.lower() in ans.lower() for e in it["expect"])
        qa_ok += int(ok)
        by_cat.setdefault(it["cat"], [0, 0])
        by_cat[it["cat"]][0] += int(ok)
        by_cat[it["cat"]][1] += 1
        qa_out.append({"id": it["id"], "cat": it["cat"], "q": it["q"], "expect": it["expect"], "ans": ans, "ok": ok})
        print(f"[QA {it['id']:02d}] ok={ok} answer={ans[:80]!r}", flush=True)
    result["qa"] = {
        "score": qa_ok,
        "total": len(qa_items),
        "by_cat": {k: {"ok": v[0], "total": v[1]} for k, v in by_cat.items()},
        "outputs": qa_out,
    }

    # ---- Tool calling ----
    tools = json.load(open(os.path.join(EVAL_DIR, "tools.json"), encoding="utf-8"))
    tc_items = [json.loads(l) for l in open(os.path.join(EVAL_DIR, "toolcall_20.jsonl"), encoding="utf-8") if l.strip()]
    if args.limit:
        tc_items = tc_items[: args.limit]
    tc_out, tc_ok, pos_ok, neg_ok, pos_n, neg_n = [], 0, 0, 0, 0, 0
    for it in tc_items:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": it["q"]}], tools=tools,
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        ans = generate(model, tokenizer, prompt, 200)
        called = ("<tool_call>" in ans) or ("<function=" in ans)
        if it["should_call"]:
            pos_n += 1
            ok = called and (it["tool"] in ans) and ((not it.get("arg")) or (it["arg"] in ans))
            pos_ok += int(ok)
        else:
            neg_n += 1
            ok = not called
            neg_ok += int(ok)
        tc_ok += int(ok)
        tc_out.append({"id": it["id"], "q": it["q"], "should_call": it["should_call"],
                       "expect_tool": it.get("tool"), "ans": ans, "called": called, "ok": ok})
        print(f"[TC {it['id']:02d}] ok={ok} called={called} answer={ans[:100]!r}", flush=True)
    result["toolcall"] = {
        "score": tc_ok, "total": len(tc_items),
        "positive_ok": pos_ok, "positive_total": pos_n,
        "negative_ok": neg_ok, "negative_total": neg_n,
        "outputs": tc_out,
    }

    # ---- PPL probe ----
    probe = open(os.path.join(EVAL_DIR, "ppl_probe.txt"), encoding="utf-8").read()
    result["ppl_probe"] = calc_ppl(model, tokenizer, probe)
    print("PPL probe:", result["ppl_probe"], flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("saved:", args.out, " elapsed:", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    run(ap.parse_args())
