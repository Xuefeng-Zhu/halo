#!/usr/bin/env python3
"""When2Call generation mode, local llama-server. For each item: user question + native tools (omitted when the item has none),
temperature 0, enable_thinking=False (server-wide). Stores raw native tool_calls + text; classification happens later."""
import argparse, json, os, urllib.request, time
from concurrent.futures import ThreadPoolExecutor
ap = argparse.ArgumentParser(); ap.add_argument("--items", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--url", default="http://127.0.0.1:8080"); ap.add_argument("--threads", type=int, default=4); ap.add_argument("--max-tokens", type=int, default=512)
ap.add_argument("--limit", type=int, default=0); ap.add_argument("--sys-file", default="", help="text used as a system message (system-prompt variant); default none like the baseline")
a = ap.parse_args()
items = [json.loads(l) for l in open(a.items)]
SYS = open(a.sys_file).read().strip() if a.sys_file else ""
if a.limit: items = items[:a.limit]
done = {}
if os.path.exists(a.out):
    for l in open(a.out):
        try: r = json.loads(l); done[r["uuid"]] = r
        except Exception: pass
todo = [i for i in items if i["uuid"] not in done]
def one(it):
    body = {"model": "m", "messages": ([{"role": "system", "content": SYS}] if SYS else []) + [{"role": "user", "content": it["question"]}], "temperature": 0, "max_tokens": a.max_tokens, "stream": False}
    if it["tools"]: body["tools"] = it["tools"]
    err = None
    for _ in range(3):
        try:
            req = urllib.request.Request(a.url + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=600) as r: d = json.loads(r.read())
            ch = d["choices"][0]; m = ch["message"]
            return {"uuid": it["uuid"], "content": m.get("content") or "", "tool_calls": m.get("tool_calls") or [], "finish": ch.get("finish_reason"), "usage": d.get("usage", {})}
        except Exception as e:
            err = str(e)[:200]; time.sleep(2)
    return {"uuid": it["uuid"], "content": "", "tool_calls": [], "finish": "error:" + err, "usage": {}}
t0 = time.time()
with ThreadPoolExecutor(a.threads) as ex: res = list(ex.map(one, todo))
with open(a.out, "a") as f:
    for r in res: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"{a.out} new={len(res)} total={len(done)+len(res)} {time.time()-t0:.0f}s", flush=True)
