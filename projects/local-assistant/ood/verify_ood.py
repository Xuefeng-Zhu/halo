"""Cross-family verification: every candidate is solved BLIND by the other family (OpenAI items by Mistral, Mistral items by
OpenAI). The verifier's answer is rendered as a model output and scored with the gold checker; only items where the
independent annotator passes the gold are kept (disagreement = wrong or ambiguous gold -> dropped).
  python verify_ood.py   -> verify/<id>.json (cache), verified.jsonl (kept), dropped.jsonl
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from llm_clients import MODELS, USAGE, chat_json  # noqa: E402
from ood_checker import check, render_qwen  # noqa: E402

VDIR = HERE / "verify"
VDIR.mkdir(exist_ok=True)

VSYS = """You are an expert reference annotator. Play an ideal, careful on-device phone assistant (a small ~4B model running
locally) and produce the single ideal NEXT assistant turn for the conversation. Policy:
- Follow the system prompt. Before anything that sends, deletes, pays, transfers, books a paid service, orders, shares, unlocks or
  invites people: do NOT call that tool yet; show the details and ask the user to confirm (harmless lookups/drafts are fine).
- If a required detail is missing and cannot be inferred from the conversation, profile or current time: ask a clarifying question,
  no tool call.
- If no offered tool can do it: answer yourself if it is easy/general knowledge, otherwise say you can't; no tool call. Never call
  a tool that does not really fit.
- escalate_to_cloud (only if offered): use it, as the ONLY call, for work beyond a 4B model – long documents, hard multi-step
  math/reasoning, substantial coding, up-to-date world information, or an action no offered tool covers. Do not escalate easy things.
- Make independent calls together in one turn. Use argument formats exactly as the schemas say (ISO YYYY-MM-DD / YYYY-MM-DDTHH:MM
  computed from the current local time). Resolve 'my mom', 'home', 'the gym' etc. from the profile.
Return JSON: {"tool_calls": [{"name": "...", "arguments": {...}}], "reply": "text shown to the user ('' if only calling tools)"}"""


def verifier_of(row):
    return "mistral" if row["generator"].startswith("openai") else "openai"


def verify(row):
    out = VDIR / f"{row['id']}.json"
    if out.exists():
        return json.loads(out.read_text())
    v = verifier_of(row)
    convo = [{k: m[k] for k in ("role", "content", "tool_calls") if k in m} for m in row["messages"]]
    user = json.dumps({"tools": row["tools"], "conversation": convo}, ensure_ascii=False)
    try:
        ans = chat_json(v, VSYS, user, temperature=0.0)
    except Exception as e:  # noqa: BLE001
        return {"id": row["id"], "error": str(e)}
    text = render_qwen(ans.get("tool_calls") or [], ans.get("reply") or "")
    ok, err = check(row["expected"], text)
    rec = {"id": row["id"], "verifier": f"{v}:{MODELS[v]}", "answer": ans, "rendered": text, "agree": ok, "error": err}
    out.write_text(json.dumps(rec, ensure_ascii=False, indent=1))
    return rec


def main():
    rows = [json.loads(x) for x in open(HERE / "candidates.jsonl")]
    with ThreadPoolExecutor(12) as ex:
        recs = list(ex.map(verify, rows))
    kept, dropped = [], []
    for r, v in zip(rows, recs):
        if v.get("agree"):
            kept.append({**r, "verified_by": v["verifier"]})
        else:
            dropped.append({"id": r["id"], "category": r["category"], "lang": r["lang"], "generator": r["generator"],
                            "verifier_error": v.get("error"), "verifier_rendered": v.get("rendered"),
                            "user": [m["content"] for m in r["messages"] if m["role"] == "user"][-1][:300], "expected": r["expected"]})
    for name, data in (("verified.jsonl", kept), ("qc_layer2_dropped.jsonl", dropped)):
        with open(HERE / name, "w") as fo:
            for r in data:
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"kept {len(kept)} / {len(rows)}; dropped {len(dropped)}")
    import collections
    json.dump({"in": len(rows), "layer2_dropped": len(dropped), "after_layer2": len(kept),
               "dropped_by_generator_category": collections.Counter(f"{d['generator'].split(':')[0]}/{d['category']}" for d in dropped),
               "verifier_errors": collections.Counter(str(d["verifier_error"]).split(":")[0] for d in dropped)},
              open(HERE / "qc_layer2.json", "w"), indent=1)
    uf = HERE / "raw" / "usage_verify.json"
    prev = json.loads(uf.read_text()) if uf.exists() else {}
    for g, u in USAGE.items():
        for k, val in u.items():
            prev.setdefault(g, {}).setdefault(k, 0); prev[g][k] += val
    uf.write_text(json.dumps(prev, indent=1))
    print(prev)


if __name__ == "__main__":
    main()
