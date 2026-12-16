"""Filter out English samples from downloaded datasets -> datasets/filtered/"""
import json
import os
import re

CJK = re.compile(r"[\u4e00-\u9fff]")
OUT = "datasets/filtered"
os.makedirs(OUT, exist_ok=True)


def cjk_ratio(t):
    n = len(CJK.findall(t))
    return n / max(len(t), 1)


# ---------- moss-003 ----------
src = "datasets/moss-003-sft-data-10w/moss-003-sft-data_10w.jsonl"
dst = os.path.join(OUT, "moss-003-zh.jsonl")
kept = dropped = total = 0
with open(src, encoding="utf-8") as fin, open(dst, "w", encoding="utf-8") as fout:
    for line in fin:
        total += 1
        rec = json.loads(line)
        conv = rec.get("conversation", [])
        ut = " ".join(str(m.get("human") or "") for m in conv)
        at = " ".join(str(m.get("assistant") or "") for m in conv)
        # rule: user text is Chinese AND assistant text is Chinese
        if cjk_ratio(ut) >= 0.10 and cjk_ratio(at) >= 0.10:
            kept += 1
            out = {
                "id": rec.get("conversation_id"),
                "category": rec.get("category"),
                "messages": [],
            }
            for m in conv:
                out["messages"].append({"role": "user", "content": str(m.get("human") or "")})
                out["messages"].append({"role": "assistant", "content": str(m.get("assistant") or "")})
            fout.write(json.dumps(out, ensure_ascii=False) + "\n")
        else:
            dropped += 1
print(f"moss-003: total={total} kept={kept} dropped={dropped} ({kept/total*100:.1f}% kept)")

# ---------- MiniMind tool call ----------
src = "datasets/minimind_dataset_fzkun/sft_tool_call_final.jsonl"
dst = os.path.join(OUT, "minimind-toolcall-zh.jsonl")
kept2 = dropped2 = total2 = 0
with open(src, encoding="utf-8") as fin, open(dst, "w", encoding="utf-8") as fout:
    for line in fin:
        total2 += 1
        rec = json.loads(line)
        conv = rec.get("conversations", [])
        ut = " ".join(str(m.get("content") or "") for m in conv if m.get("role") == "user")
        # rule: user asks in Chinese -> keep (assistant may contain tool-call JSON)
        if cjk_ratio(ut) >= 0.10:
            kept2 += 1
            fout.write(line if line.endswith("\n") else line + "\n")
        else:
            dropped2 += 1
print(f"minimind: total={total2} kept={kept2} dropped={dropped2} ({kept2/total2*100:.1f}% kept)")

# ---------- MSAgent-Pro: discarded ----------
print("MSAgent-Pro: discarded entirely (99.6% English, only ~87 non-English -> no training value)")

stats = {
    "moss-003": {"total": total, "kept": kept, "dropped": dropped},
    "minimind": {"total": total2, "kept": kept2, "dropped": dropped2},
    "msagent-pro": {"total": 22094, "kept": 0, "dropped": 22094, "note": "99.6% English, dropped"},
    "kept_total": kept + kept2,
}
with open(os.path.join(OUT, "stats.json"), "w", encoding="utf-8") as f:
    json.dump(stats, f, ensure_ascii=False, indent=2)
print("stats:", json.dumps(stats, ensure_ascii=False))
print("output:", os.listdir(OUT))
