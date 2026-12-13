#!/usr/bin/env python3
"""Generate ordered ACEBench answers using the official non-agent prompts."""

import argparse
import fcntl
import importlib.util
import json
import os
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlsplit

CATS = ["normal_single_turn_single_function","normal_single_turn_parallel_function","normal_multi_turn_user_adjust",
        "normal_multi_turn_user_switch","normal_similar_api","normal_preference","normal_atom_bool","normal_atom_enum",
        "normal_atom_number","normal_atom_list","normal_atom_object_deep","normal_atom_object_short",
        "special_incomplete","special_error_param","special_irrelevant"]

def load_upstream(root, name):
    path = root / "model_inference" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_prompts(root, lang):
    return load_upstream(Path(root), f"prompt_{lang}")


def build_messages(m, lang, case, cat):
    functions = case["function"]
    if isinstance(functions, (dict, str)):
        functions = [functions]
    if "preference" in cat:
        template = getattr(m, f"SYSTEM_PROMPT_FOR_PREFERENCE_DATA_{lang.upper()}")
        system = template.format(profile=case["profile"], function=functions)
    else:
        kind = "SPECIAL" if "special" in cat else "NORMAL"
        template = getattr(m, f"SYSTEM_PROMPT_FOR_{kind}_DATA_{lang.upper()}")
        system = template.format(time=case.get("time", ""), function=functions)
    user = getattr(m, f"USER_PROMPT_{lang.upper()}").format(question=case["question"])
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def model_id(url):
    with urllib.request.urlopen(url + "/v1/models", timeout=30) as response:
        models = json.load(response)["data"]
    if len(models) != 1 or not isinstance(models[0].get("id"), str) or not models[0]["id"].strip():
        raise ValueError("Expected one identified GGUF from /v1/models. Serve one model per run.")
    return models[0]["id"]


def chat(url, identity, messages, max_tokens):
    body = {"model": identity, "messages": messages, "temperature": 0, "top_p": 1,
            "max_tokens": max_tokens, "stream": False}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as response:
        data = json.load(response)
    choice = data["choices"][0]
    return choice["message"]["content"], choice.get("finish_reason"), data.get("usage", {})


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_rows(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    temp.replace(path)


def generate_answer(a, identity, prompts, lang, case, cat):
    messages = build_messages(prompts, lang, case, cat)
    for attempt in range(3):
        try:
            raw, finish, usage = chat(a.url, identity, messages, a.max_tokens)
            answer = re.sub(r"<think>.*?</think>", "", raw, flags=re.S).strip()
            if not answer:
                raise ValueError("empty answer after removing reasoning")
            return ({"id": case["id"], "result": answer},
                    {"id": case["id"], "finish": finish, "raw_differs": raw != answer, "usage": usage})
        except Exception as error:
            if attempt == 2:
                raise RuntimeError(f'{lang}/{case["id"]} failed after 3 attempts') from error
            time.sleep(2)


def generate_category(a, identity, prompts, lang, cat):
    cases = read_rows(a.root / "data_all" / f"data_{lang}" / f"data_{cat}.json")
    if a.limit:
        cases = cases[:a.limit]
    dest = a.out / f"result_{lang}" / a.model
    dest.mkdir(parents=True, exist_ok=True)
    results = dest / f"data_{cat}_result.json"
    meta = dest / f"data_{cat}_meta.jsonl"
    answers = {row["id"]: row for row in read_rows(results)
               if isinstance(row.get("result"), str) and row["result"].strip()} if results.exists() else {}
    details = {row["id"]: row for row in read_rows(meta)} if meta.exists() else {}
    failure = None
    with ThreadPoolExecutor(a.threads) as executor:
        pending = [executor.submit(generate_answer, a, identity, prompts, lang, c, cat)
                   for c in cases if c["id"] not in answers]
        for future in as_completed(pending):
            try:
                row, detail = future.result()
            except RuntimeError as error:
                failure = error
                continue
            answers[row["id"]] = row
            details[row["id"]] = detail

    ids = [c["id"] for c in cases if c["id"] in answers]
    write_rows(meta, (details[i] for i in ids if i in details))
    write_rows(results, (answers[i] for i in ids))
    if failure:
        raise failure
    sys.stdout.write(f"[{a.model}] {lang} {cat} n={len(ids)} new={len(pending)}\n")
    sys.stdout.flush()


def generate(a):
    manifest = a.out / "ace_gen_manifest.json"
    existing = any(a.out.iterdir())
    if existing and (not manifest.is_file() or not a.resume):
        raise ValueError("Output directory is non-empty. Use a fresh directory or --resume with a matching manifest.")
    identity = model_id(a.url)
    settings = {"ace_gen_version": 2, "model": a.model, "url": a.url, "model_id": identity,
                "max_tokens": a.max_tokens, "root": str(a.root.resolve()), "langs": a.langs,
                "cats": a.cats, "limit": a.limit}
    if existing:
        saved = json.loads(manifest.read_text(encoding="utf-8"))
        if any(saved.get(k) != v for k, v in settings.items()):
            raise ValueError("Output manifest differs for this model or generation settings. Use a fresh directory.")
    else:
        with manifest.open("x", encoding="utf-8") as stream:
            json.dump({**settings, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, stream, indent=2)
            stream.write("\n")
    for lang in a.langs.split(","):
        prompts = load_prompts(a.root, lang)
        for cat in a.cats.split(","):
            generate_category(a, identity, prompts, lang, cat)


def parse_args(parser, argv):
    parser.add_argument("--allow-python-other", action="store_true",
                        help="Test another Python version (still runs the decoder check before inference)")
    args = parser.parse_args(argv)
    if sys.version_info[:2] != (3, 12) and not args.allow_python_other:
        parser.error("Use Halo's Python 3.12. Python 3.14 breaks ACEBench's AST decoder and the grader "
                     "silently counts parser exceptions as wrong answers. Use --allow-python-other only for testing.")
    if "agent" in args.model.lower():
        parser.error("Avoid 'agent' in labels. ACEBench reads matching score paths as agent results. "
                     "Use base-4b or sft-v4.")
    if "FC" in args.model:
        parser.error("ACEBench reserves labels containing 'FC' for a different answer format")
    return args


def parser_preflight(root, model):
    try:
        decoded = load_upstream(root, "utils").decode_ast(model, "[lookup(city='Paris')]")
        if decoded != [{"lookup": {"city": "Paris"}}]:
            raise ValueError("incorrect result for a known-good tool call")
    except Exception as exc:
        raise SystemExit(f"ACEBench parser preflight failed. Check --root and use Halo's Python 3.12. {exc}") from exc


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--langs", default="zh,en")
    ap.add_argument("--cats", default=",".join(CATS))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=1024)
    a = parse_args(ap, argv)
    a.url = a.url.rstrip("/")
    parsed = urlsplit(a.url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username is not None or parsed.query or parsed.fragment:
        ap.error("--url must be an HTTP(S) server URL without credentials, query, or fragment")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", a.model):
        ap.error("--model must be a filename-safe label")
    if set(a.langs.split(",")) - {"en", "zh"} or set(a.cats.split(",")) - set(CATS):
        ap.error("unknown language or non-agent category")
    parser_preflight(a.root, a.model)
    a.out.mkdir(parents=True, exist_ok=True)
    fd = os.open(a.out, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        generate(a)
    finally:
        os.close(fd)


if __name__ == "__main__":
    main()
