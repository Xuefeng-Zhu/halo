"""Post-hoc flagging: items that EVERY eval model (incl. Qwen3.5-27B) fails are re-solved by their own generator family
(same blind prompt as verify_ood.py). If the generator fails too, the item is flagged for manual re-review -> flagged.md.
Flagged items stay in the set (scores are reported with and without them)."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from llm_clients import MODELS, chat_json  # noqa: E402
from ood_checker import check, render_qwen  # noqa: E402
from verify_ood import VSYS  # noqa: E402

TAGS = ["base-4b", "sft-v1", "sft-v2", "ref-9b", "competitor-gemma4-e4b", "ceiling-27b"]


def main():
    items = {json.loads(x)["id"]: json.loads(x) for x in open(HERE / "ood_test.jsonl")}
    R = {t: {json.loads(x)["id"]: json.loads(x) for x in open(HERE / "results" / f"ood_{t}_rows.jsonl")} for t in TAGS}
    all_fail = [i for i in items if all(not R[t][i]["correct"] for t in TAGS)]
    out, flagged = [], []
    for i in all_fail:
        r = items[i]
        gen = r["generator"].split(":")[0]
        convo = [{k: m[k] for k in ("role", "content", "tool_calls") if k in m} for m in r["messages"]]
        ans = chat_json(gen, VSYS, json.dumps({"tools": r["tools"], "conversation": convo}, ensure_ascii=False), temperature=0.0)
        text = render_qwen(ans.get("tool_calls") or [], ans.get("reply") or "")
        ok, err = check(r["expected"], text)
        rec = {"id": i, "category": r["category"], "lang": r["lang"], "generator": r["generator"], "self_solver": f"{gen}:{MODELS[gen]}",
               "self_ok": ok, "self_error": err, "self_answer": text, "errors": {t: R[t][i]["error"] for t in TAGS},
               "user": [m["content"] for m in r["messages"] if m["role"] == "user"][-1], "expected": r["expected"],
               "outputs": {t: R[t][i]["text"][:400] for t in ("sft-v1", "ceiling-27b")}}
        out.append(rec)
        if not ok:
            flagged.append(rec)
    (HERE / "results" / "posthoc_all_fail.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    L = ["# Flagged OOD items (manual re-review)", "",
         f"Rule: failed by all {len(TAGS)} eval models (base-4B, v1, v2, 9B, Gemma-4-E4B, **Qwen3.5-27B**) AND by the generator model itself",
         "when it re-solves the item blind. These may have a wrong/over-strict gold. They are kept in ood_test.jsonl; README reports",
         "accuracy with and without them.", "", f"All-models-fail items: {len(out)}; flagged (generator also fails): {len(flagged)}", ""]
    for sec, rows in (("Flagged", flagged), ("All eval models fail but the generator passes (hard but gold looks consistent)", [o for o in out if o["self_ok"]])):
        L += [f"## {sec}", ""]
        for o in rows:
            L += [f"### `{o['id']}` ({o['category']}, {o['lang']}, {o['generator']})", "",
                  f"- user: {o['user'][:400]}", f"- gold: `{json.dumps(o['expected'], ensure_ascii=False)[:600]}`",
                  f"- 27B error: `{o['errors']['ceiling-27b']}`; v1 error: `{o['errors']['sft-v1']}`",
                  f"- generator self-solve ({o['self_solver']}): {'PASS' if o['self_ok'] else 'FAIL `' + o['self_error'] + '`'}",
                  f"- 27B output: `{o['outputs']['ceiling-27b'][:300]!r}`", ""]
    (HERE / "flagged.md").write_text("\n".join(L))
    print(len(out), "all-fail;", len(flagged), "flagged:", [f["id"] for f in flagged])


if __name__ == "__main__":
    main()
