"""Score each prompt's own gold reply, rendered by the chat template, plus simple corruptions.

The gold reply must earn the maximum reward (2.25) and every corruption must score lower.
Usage: python dry_run_rewards.py [--limit N]
"""

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_prompts as bp  # noqa: E402
from rewards import score_one  # noqa: E402

MAX = 2.25


def total(s):
    return 0.25 * s["format"] + s["action"] + s["content"] + s["penalty"]


def gold_reply(row, tokenizer):
    tools = bp._tools(row)
    kwargs = {"tools": tools} if tools else {}
    messages = bp.render_messages(row)
    final = dict(row["messages"][-1])
    if final.get("tool_calls"):
        final["tool_calls"] = bp.render_messages({"messages": [final, {}]})[0]["tool_calls"]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False, **kwargs)
    full = tokenizer.apply_chat_template([*messages, final], tokenize=False, enable_thinking=False, **kwargs)
    assert full.startswith(prompt), "template prefix mismatch"
    return full[len(prompt):].removesuffix("\n").removesuffix("<|im_end|>")


def corruptions(reply, gold):
    out = {"empty": "", "refusal": "Sorry, I can't help with that.", "question": "Which value should I use?"}
    if gold["kind"] in {"call", "escalate"}:
        out["truncate_half"] = reply[: len(reply) // 2]
        if gold["calls"] and gold["calls"][0]["arguments"]:
            key = next(iter(gold["calls"][0]["arguments"]))
            out["drop_first_arg"] = reply.replace(f"<parameter={key}>", "<parameter=zz_unused>", 1) \
                if gold["channel"] == "native" else reply.replace(f"{key}=", "zz_unused=", 1)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    from transformers import AutoTokenizer  # noqa: PLC0415
    tokenizer = AutoTokenizer.from_pretrained(bp.TOKENIZER)
    pool = bp.load_pool()
    rows, _ = bp.select(pool, 1.0, random.Random(bp.SEED))
    if args.limit:
        rows = rows[: args.limit]
    gold_totals, worse, not_worse, examples = defaultdict(list), Counter(), Counter(), []
    for row in rows:
        gold = row["_gold"]
        reply = gold_reply(row, tokenizer)
        score = score_one(reply, json.dumps(gold))
        gold_totals[row["_bucket"]].append(total(score))
        if total(score) < MAX - 1e-6 and len(examples) < 12:
            examples.append((row["_bucket"], round(total(score), 2), reply[:200], score))
        for name, text in corruptions(reply, gold).items():
            bad = total(score_one(text, json.dumps(gold)))
            (worse if bad < total(score) - 1e-6 else not_worse)[name] += 1
    print("gold reply mean reward by bucket (max 2.25):")
    for bucket, values in sorted(gold_totals.items()):
        print(f"  {bucket:28s} n={len(values):4d} mean={sum(values)/len(values):.3f} "
              f"at_max={sum(v >= MAX - 1e-6 for v in values) / len(values):.0%}")
    print("corruptions scored lower:", dict(worse))
    print("corruptions NOT lower:", dict(not_worse))
    for example in examples:
        print("below max:", example)


if __name__ == "__main__":
    main()
