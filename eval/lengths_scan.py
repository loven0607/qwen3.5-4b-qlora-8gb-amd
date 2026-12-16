import json, time, collections
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("models/Qwen3.5-4B")


def scan(path, key):
    lens, cats = [], []
    t0 = time.time()
    with open(path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            ids = tok.apply_chat_template(rec[key], tokenize=True, add_generation_prompt=False, enable_thinking=False)
            if hasattr(ids, "input_ids"):
                ids = ids.input_ids
            lens.append(len(ids))
            cats.append(rec.get("category") or "")
    print(path.split("/")[-1], "n=", len(lens), "in %.0fs" % (time.time() - t0), flush=True)
    return lens, cats


moss_l, moss_c = scan("datasets/filtered/moss-003-zh.jsonl", "messages")
mm_l, mm_c = scan("datasets/filtered/minimind-toolcall-zh.jsonl", "conversations")

json.dump({"moss": {"lens": moss_l, "cats": moss_c}, "minimind": {"lens": mm_l}},
          open("eval/lengths.json", "w"))

cuts = [512, 768, 1024, 1152, 1280, 1536, 2048]
print("\ncut | moss<=cut | minimind<=cut | total | steps(/16) | est_time@18.5s*cut/512")
for c in cuts:
    m = sum(1 for x in moss_l if x <= c)
    mm = sum(1 for x in mm_l if x <= c)
    tot = m + mm
    steps = tot // 16
    sp = 18.5 * c / 512
    print(f"{c} | {m} ({m/len(moss_l)*100:.1f}%) | {mm} ({mm/len(mm_l)*100:.1f}%) | {tot} | {steps} | {steps*sp/3600:.1f}h @{sp:.0f}s/step")

# category mix among short moss (<=1024) vs all
allc = collections.Counter(c for c in moss_c if c)
shortc = collections.Counter(c for c, l in zip(moss_c, moss_l) if c and l <= 1024)
print("\nmoss category mix (all -> short<=1024):")
for k, v in allc.most_common():
    print(f"  {k}: {v} -> {shortc.get(k,0)} ({shortc.get(k,0)/v*100:.1f}%)")
