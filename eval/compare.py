"""Compare two eval result files: baseline vs after-training.

Usage: python compare.py baseline.json after.json
"""
import json
import sys


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def pct(a, b):
    return f"{a}/{b} ({a / b * 100:.1f}%)" if b else "n/a"


def main(base_path, after_path):
    base = load(base_path)
    after = load(after_path)

    print("=" * 62)
    print("MODEL EVAL COMPARISON")
    print("=" * 62)

    # integrity
    same_base = base.get("base_sha256") == after.get("base_sha256")
    print(f"base weights unchanged (sha256): {same_base}")
    if not same_base:
        print("  WARNING: base model fingerprint changed!")

    # QA
    b, a = base["qa"], after["qa"]
    print("\n-- QA (self-written, 50) --")
    print(f"  baseline : {pct(b['score'], b['total'])}")
    print(f"  after    : {pct(a['score'], a['total'])}")
    cats = sorted(set(b["by_cat"]) | set(a["by_cat"]))
    for c in cats:
        bs, bt = b["by_cat"].get(c, {"ok": 0, "total": 0})["ok"], b["by_cat"].get(c, {"ok": 0, "total": 0})["total"]
        as_, at = a["by_cat"].get(c, {"ok": 0, "total": 0})["ok"], a["by_cat"].get(c, {"ok": 0, "total": 0})["total"]
        print(f"    {c:8s}: {bs}/{bt} -> {as_}/{at}  (delta {as_ - bs:+d})")
    regressed = [o["id"] for o, n in zip(b["outputs"], a["outputs"]) if o["ok"] and not n["ok"]]
    improved = [o["id"] for o, n in zip(b["outputs"], a["outputs"]) if not o["ok"] and n["ok"]]
    print(f"  improved ids: {improved}")
    print(f"  regressed ids: {regressed}")

    # Toolcall
    b, a = base["toolcall"], after["toolcall"]
    print("\n-- Tool calling (self-written, 20) --")
    print(f"  baseline : total {pct(b['score'], b['total'])}, call {b['positive_ok']}/{b['positive_total']}, reject {b['negative_ok']}/{b['negative_total']}")
    print(f"  after    : total {pct(a['score'], a['total'])}, call {a['positive_ok']}/{a['positive_total']}, reject {a['negative_ok']}/{a['negative_total']}")

    # PPL
    bp, ap = base["ppl_probe"], after["ppl_probe"]
    print("\n-- PPL probe (unrelated text, lower=better) --")
    print(f"  baseline : {bp:.4f}")
    print(f"  after    : {ap:.4f}")
    print(f"  delta    : {(ap - bp) / bp * 100:+.2f}%  ({'> +10% means forgetting risk' if (ap-bp)/bp > 0.10 else 'OK'})")

    print("\n-- Verdict --")
    qa_drop = base["qa"]["score"] - after["qa"]["score"]
    print(f"  QA drop {qa_drop:+d} (<=5 ok)")
    print(f"  Toolcall gain {after['toolcall']['score'] - base['toolcall']['score']:+d}")
    print(f"  PPL change {(ap - bp) / bp * 100:+.2f}% (<=10% ok)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
