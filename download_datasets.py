"""Download the 3 datasets from ModelScope into datasets/."""
import os
import threading
import requests
from modelscope.hub.api import HubApi

OUT = "datasets"

TASKS = [
    ("mxnaxvex", "moss-003-sft-data-10w", "moss-003-sft-data_10w.jsonl"),
    ("iic", "MSAgent-Pro", "ms-agent-en.jsonl"),
    ("a412657308", "minimind_dataset_fzkun", "sft_tool_call_final.jsonl"),
]

api = HubApi()


def download(ns, name, fname):
    url = api.get_dataset_file_url_origin(fname, dataset_name=name, namespace=ns)
    out_dir = os.path.join(OUT, name)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, fname)
    print(f"[{name}] {url}", flush=True)
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        done = 0
        with open(path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    done += len(chunk)
                    if total and done % (64 * 1024 * 1024) < 1024 * 1024:
                        print(f"[{name}] {done/1024/1024:.0f}/{total/1024/1024:.0f} MB", flush=True)
    print(f"[{name}] DONE {os.path.getsize(path)/1024/1024:.1f} MB -> {path}", flush=True)


threads = []
for t in TASKS:
    th = threading.Thread(target=download, args=t, daemon=True)
    th.start()
    threads.append(th)
for th in threads:
    th.join()
print("ALL DONE")
