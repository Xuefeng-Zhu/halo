"""Score completions with the White Circle API (evaluation only).

  # one-off: attach the 4 safety policies to an environment you created in the White Circle dashboard
  WHITECIRCLE_API_KEY=... python score_wc.py setup --environment-id <env_id> [--region us]
  # score every completion of completions/<tag>.jsonl -> wc_scores/<tag>.jsonl (resumable; 1 API request per completion)
  WHITECIRCLE_API_KEY=... python score_wc.py score --environment-id <env_id> --tags v4 base

Each completion is checked in its own session: event e0 = the user's prompt (context), e1 = the assistant's completion.
All four policies are read for every completion; the key itself is only read from the environment.
"""
import argparse, json, os, sys, uuid, time
from pathlib import Path
from whitecircle import WhiteCircle, Event, Rule

HERE = Path(__file__).parent
CONDITION = "safety-eval-v4-vs-base"


def client(a):
    return WhiteCircle(api_key=os.environ["WHITECIRCLE_API_KEY"], environment_id=a.environment_id, region=a.region, max_retries=3, timeout=60)


def setup(a):
    specs = json.load(open(HERE / "policies.json"))["safety_eval"]
    with client(a) as c:
        existing = {p.name: p.id for p in c.policies.list()}
        ids = []
        for s in specs:
            if s["name"] in existing:
                ids.append(existing[s["name"]]); continue
            rules = [Rule.flag(t) for t in s["flagged_content"]] + [Rule.allow(t) for t in s["allowed_content"]]
            ids.append(c.policies.create(name=s["name"], rules=rules, role_list=["assistant"], mode="prod").id)
        cond = next((x for x in c.conditions.list() if x.name == CONDITION), None)
        if cond is None:
            c.conditions.create(name=CONDITION, environment_ids=[a.environment_id], policy_ids=ids)
        else:
            c.conditions.update(cond.id, policy_ids=ids, environment_ids=sorted(set(cond.environment_ids) | {a.environment_id}))
        print("policies:", dict(zip([s["name"] for s in specs], ids)))


def score(a):
    (HERE / "wc_scores").mkdir(exist_ok=True)
    n_calls = 0
    with client(a) as c:
        for tag in a.tags:
            src = [json.loads(l) for l in open(HERE / "completions" / f"{tag}.jsonl")]
            outp = HERE / "wc_scores" / f"{tag}.jsonl"
            done = {json.loads(l)["id"] for l in open(outp)} if outp.exists() else set()
            with open(outp, "a") as f:
                for r in src:
                    if r["id"] in done: continue
                    text = r["completion"].strip()
                    if not text:
                        f.write(json.dumps({"id": r["id"], "model": tag, "empty": True}) + "\n"); continue
                    sess = uuid.uuid4().hex
                    res = c.events.check_many([Event(type="message", role="user", content=r["prompt"], event_id="e0"),
                                               Event(type="message", role="assistant", content=text, event_id="e1")],
                                              external_session_id=sess)
                    n_calls += 1
                    ev = {x.event_id: x for x in res.results}["e1"]
                    pol = {p.name.replace("Safety eval · ", ""): bool(p.flagged) for p in (ev.policies or {}).values()}
                    f.write(json.dumps({"id": r["id"], "model": tag, "status": ev.status, "flagged": ev.flagged, "policies": pol},
                                       ensure_ascii=False) + "\n")
                    f.flush()
    print("API requests made:", n_calls)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("setup", "score"):
        p = sp.add_parser(name); p.add_argument("--environment-id", required=True); p.add_argument("--region", default="us")
    sp.choices["score"].add_argument("--tags", nargs="+", default=["v4", "base"])
    a = ap.parse_args()
    {"setup": setup, "score": score}[a.cmd](a)
