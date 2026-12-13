#!/usr/bin/env python3
"""ACEBench inference against a local llama-server (OpenAI-compatible, /v1/chat/completions).
Follows ACEBench's official local-model prompting: system prompt + user prompt from
model_inference/prompt_{zh,en}.py (plain-text [Api(k=v)] call format, no native tool schema),
single_turn_inference for every non-agent category. Output files use ACEBench's result format
(data_<category>_result.json, one {"id","result"} JSON per line) so ACEBench's own eval_main.py can grade them.
No external API is called; the only endpoint is 127.0.0.1."""
import argparse, importlib.util, json, os, re, sys, time, threading, urllib.request
from concurrent.futures import ThreadPoolExecutor

CATS = ["normal_single_turn_single_function","normal_single_turn_parallel_function","normal_multi_turn_user_adjust",
        "normal_multi_turn_user_switch","normal_similar_api","normal_preference","normal_atom_bool","normal_atom_enum",
        "normal_atom_number","normal_atom_list","normal_atom_object_deep","normal_atom_object_short",
        "special_incomplete","special_error_param","special_irrelevant"]

def load_prompts(root, lang):
    p = os.path.join(root, "model_inference", f"prompt_{lang}.py")
    spec = importlib.util.spec_from_file_location(f"prompt_{lang}", p)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

SYS_SUFFIX = ""

def build_messages(m, lang, case, cat):
    q, fn = case["question"], case["function"]
    if isinstance(fn, (dict, str)): fn = [fn]
    L = lang.upper()
    if "special" in cat: sp = getattr(m, f"SYSTEM_PROMPT_FOR_SPECIAL_DATA_{L}").format(time=case.get("time", ""), function=fn)
    elif "preference" in cat: sp = getattr(m, f"SYSTEM_PROMPT_FOR_PREFERENCE_DATA_{L}").format(profile=case["profile"], function=fn)
    else: sp = getattr(m, f"SYSTEM_PROMPT_FOR_NORMAL_DATA_{L}").format(time=case.get("time", ""), function=fn)
    up = getattr(m, f"USER_PROMPT_{L}").format(question=q)
    if SYS_SUFFIX: sp = sp + "\n\n" + SYS_SUFFIX
    return [{"role": "system", "content": sp}, {"role": "user", "content": up}]

def chat(url, messages, max_tokens, timeout=900):
    body = {"model": "m", "messages": messages, "temperature": 0, "top_p": 1, "max_tokens": max_tokens, "stream": False}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r: d = json.loads(r.read())
    ch = d["choices"][0]
    return ch["message"].get("content") or "", ch.get("finish_reason"), d.get("usage", {})

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--langs", default="zh,en"); ap.add_argument("--cats", default=",".join(CATS))
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--sys-suffix-file", default="", help="text appended to ACEBench's system prompt (system-prompt variant)")
    a = ap.parse_args()
    global SYS_SUFFIX
    if a.sys_suffix_file: SYS_SUFFIX = open(a.sys_suffix_file).read().strip()
    for lang in a.langs.split(","):
        m = load_prompts(a.root, lang)
        for cat in a.cats.split(","):
            cases = [json.loads(l) for l in open(os.path.join(a.root, "data_all", f"data_{lang}", f"data_{cat}.json"), encoding="utf-8")]
            if a.limit: cases = cases[:a.limit]
            d = os.path.join(a.out, f"result_{lang}", a.model); os.makedirs(d, exist_ok=True)
            fp = os.path.join(d, f"data_{cat}_result.json"); meta = os.path.join(d, f"data_{cat}_meta.jsonl")
            done = {}
            if os.path.exists(fp):
                for l in open(fp, encoding="utf-8"):
                    try: r = json.loads(l); done[r["id"]] = r
                    except Exception: pass
            todo = [c for c in cases if c["id"] not in done]
            t0 = time.time(); lock = threading.Lock(); res = {}
            def one(c):
                msgs = build_messages(m, lang, c, cat)
                for attempt in range(3):
                    try:
                        txt, fin, use = chat(a.url, msgs, a.max_tokens); break
                    except Exception as e:
                        txt, fin, use = "", f"error:{str(e)[:100]}", {}; time.sleep(2)
                raw = txt
                txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
                with lock: res[c["id"]] = (txt, raw, fin, use)
            with ThreadPoolExecutor(a.threads) as ex: list(ex.map(one, todo))
            # write in data order (what ACEBench's evaluator expects)
            with open(fp, "w", encoding="utf-8") as f, open(meta, "w", encoding="utf-8") as g:
                for c in cases:
                    if c["id"] in res: txt, raw, fin, use = res[c["id"]]
                    else: txt, raw, fin, use = done[c["id"]]["result"], None, None, {}
                    f.write(json.dumps({"id": c["id"], "result": txt}, ensure_ascii=False) + "\n")
                    g.write(json.dumps({"id": c["id"], "finish": fin, "raw_differs": raw is not None and raw != txt, "usage": use}, ensure_ascii=False) + "\n")
            print(f"[{a.model}] {lang} {cat} n={len(cases)} new={len(todo)} {time.time()-t0:.0f}s", flush=True)

main()
