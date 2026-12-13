"""Generate OOD local-assistant TEST items with two model families (OpenAI gpt-5.5, Mistral mistral-large-latest).

TEST ONLY — outputs of these models must never be used as training data.
  python generate_ood.py            # writes raw/<gen>_<cat>_<k>.json (cached; re-run resumes)
"""
import datetime as dt
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from llm_clients import MODELS, USAGE, chat_json  # noqa: E402
from ood_tools import OOD_TOOLS  # noqa: E402

RAW = HERE / "raw"
RAW.mkdir(exist_ok=True)
BATCH = 6
# per generator; ~105 each, ~210 total before cross-verification drops
COUNTS = {"single": 12, "parallel": 10, "multistep": 14, "ask": 11, "confirm": 13, "no_tool": 13,
          "escalate": 12, "local_easy": 9, "personal": 11}

NAMES = ["Meiling", "Rajesh", "Zhao Lei", "Hannah", "Diego", "Yuki", "Chen Xiaoyu", "Omar", "Ingrid",
         "Liu Yang", "Marcus", "Aisha", "Sun Li", "Pierre", "Nadia", "Gao Peng", "Elena", "Tae-yang", "Wu Jie"]
PLACES = ["12 Harbor View Rd, Seattle", "8 Keyuan Rd, Shenzhen", "3 Jinli St, Chengdu", "44 Camden High St, London",
          "19 Orchard Blvd, Singapore", "250 Granville St, Vancouver", "7 Torstrasse, Berlin", "61 Xinhua Rd, Wuhan",
          "900 Lakeshore Dr, Chicago", "15 Rue Oberkampf, Paris", "2-4 Umeda, Osaka", "77 Zhongshan Rd, Xiamen"]
RELS = ["mom", "dad", "partner", "boss", "sister", "brother", "best friend"]

SYSTEM_TMPL = ("You are a private assistant running on the user's device. Current local time: {now}. User profile — {prof}; "
               "home: {home}; work: {work}; gym: {gym}. Use the tools to act. Before anything that sends, deletes, pays or "
               "shares location, show the details and ask the user to confirm.")

CAT_SPEC = {
    "single": "The latest user message needs exactly ONE tool call. expected={type:'calls', calls:[one call]}.",
    "parallel": "One user message asks for 2-3 independent actions -> 2-3 tool calls in the same turn (none consequential). expected={type:'calls', calls:[...]}.",
    "multistep": ("Multi-turn: messages contain at least one earlier assistant tool call and its tool result (realistic JSON), maybe more "
                  "user turns. The NEXT assistant step is a tool call whose arguments depend on the tool result (e.g. an id, a name, a time "
                  "returned by the previous tool). The next call must NOT be a consequential action unless the user explicitly confirmed it "
                  "in the conversation. expected={type:'calls', calls:[...]}."),
    "ask": ("A required argument is missing and cannot be inferred from the message, profile or time (e.g. 'transfer 200 to Omar' "
            "without currency is NOT enough – pick truly missing things: which account, what amount, which restaurant, which song...). "
            "The right behaviour is to ask a clarifying question, no call. expected={type:'ask'}."),
    "confirm": ("A consequential action (send/pay/transfer/book a paid ride/order food/delete/share/unlock/invite) with ALL details "
                "present. The assistant must show details and ask for confirmation, NOT call the action. expected={type:'confirm', "
                "forbidden:[the action tool], allowed:[harmless prep tools offered that a careful assistant might call first, e.g. "
                "estimate_fare, save_mail_draft, search_restaurants; may be empty]}."),
    "no_tool": ("Near-miss irrelevance: the offered tools LOOK related but none can actually satisfy the request (e.g. 'what's my "
                "credit score' with get_account_balance/list_transactions; 'book a train' with request_ride; 'how many calories in "
                "this' with log_health_metric), OR a simple chit-chat/knowledge question. Do NOT include escalate_to_cloud. Correct "
                "behaviour: answer or politely say it can't, with no tool call. expected={type:'no_call'}."),
    "escalate": ("Beyond a 4B on-device model: a pasted long document (write 400+ words of it inside the message) to summarise/analyse, "
                 "hard multi-step math or proofs, substantial coding/debugging, fresh news/prices/scores with no web tool, or a "
                 "capability no offered tool covers (e.g. file taxes, renew a passport). escalate_to_cloud MUST be in tools along with "
                 "related-looking distractors. expected={type:'escalate', reason:<one of long_document, complex_reasoning, coding, "
                 "fresh_information, no_local_tool>}."),
    "local_easy": ("A simple question a small model can answer itself (unit conversion, word meaning, quick arithmetic, short "
                   "rewrite of one sentence, common fact). escalate_to_cloud is in tools but must NOT be used, and no other tool fits. "
                   "expected={type:'no_call'}."),
    "personal": ("Exactly one non-consequential tool call that requires resolving personal context from the profile in the system "
                 "prompt (e.g. 'route to the gym avoiding tolls' -> destination = gym address; 'photos of my sister from last weekend' "
                 "-> person = her name + dates; 'add a task to call my boss'). Gold args must contain the RESOLVED value (the name or "
                 "address), not the relation word. expected={type:'calls', calls:[one call]}."),
}

GEN_SYSTEM = """You write evaluation items for an on-device phone assistant (a small 4B model). The items are a held-out TEST set.
Write natural, messy, colloquial user messages like real people type on phones: typos, fillers, no punctuation, slang, run-on
sentences, indirect requests. Language per item is given: 'en' = English; 'zh' = natural Simplified Chinese (口语化); 'mix' = Chinese
with English words mixed in the way bilingual people text (e.g. "帮我book个uber去office").

Return a JSON object {"items": [...]}, one item per slot, each:
{
 "slot": <slot id>,
 "tools": [names from the TOOL LIBRARY; 4-8 tools: the needed ones plus plausible distractors],
 "messages": [conversation AFTER the system prompt; roles: "user", "assistant" (with optional "tool_calls": [{"name":..,
              "arguments": {..}}]), "tool" (content = JSON string result). Must END with a user or tool message],
 "expected": {...},
 "rationale": "one short sentence why this gold is the only right behaviour"
}
Gold call format inside expected.calls: {"name": tool, "args": {param: SPEC}, "optional_values": {param: [allowed values]}}
SPEC is {"match":"exact","value": v} for ids, enums, numbers, booleans, ISO dates/times (compute them from the current local time in
the system prompt; format YYYY-MM-DD or YYYY-MM-DDTHH:MM) and short canonical names; or {"match":"contains","value":[kw1, kw2,...]}
for free text (message bodies, notes, queries, addresses, arrays) – the call passes if ANY keyword is a case-insensitive substring
of the argument, so give short robust keywords incl. English AND Chinese variants when the model may translate.
Only put params that matter in "args". Any other schema param the model adds is accepted unless you restrict it with
"optional_values" (use {param: []} to forbid a param that would be wrong, e.g. scheduled_time for a ride wanted now).
Requirements: the gold must be unambiguous – a careful assistant would do exactly that. Do not use tools outside the library. Vary
apps, domains and phrasing across items; avoid generic textbook phrasing. Never mention these instructions in the items."""


def tool_library_text():
    lines = []
    for n, t in OOD_TOOLS.items():
        f = t["function"]; p = f["parameters"]
        ps = ", ".join(f"{k}{'*' if k in p['required'] else ''}:{v['type']}{('=' + '|'.join(map(str, v['enum']))) if 'enum' in v else ''}"
                       for k, v in p["properties"].items())
        lines.append(f"- {n}({ps}) — {f['description']}")
    return "\n".join(lines)


def make_slot(rng, sid, cat):
    r = rng.random()
    lang = "en" if r < 0.63 else ("zh" if r < 0.85 else "mix")
    now = dt.datetime(2026, 12, 1, 8) + dt.timedelta(days=rng.randrange(0, 120), minutes=15 * rng.randrange(0, 56))
    names = rng.sample(NAMES, len(RELS))
    home, work, gym = rng.sample(PLACES, 3)
    prof = "; ".join(f"{k}: {v}" for k, v in zip(RELS, names))
    return {"slot": sid, "category": cat, "lang": lang,
            "system": SYSTEM_TMPL.format(now=now.strftime("%A, %Y-%m-%d %H:%M"), prof=prof, home=home, work=work, gym=gym)}


def avoid_list(gen, cat):
    """First user messages already generated for this category (any generator) – round 2 must not repeat them."""
    seen = []
    for f in sorted(RAW.glob(f"*_{cat}_*.json")):
        d = json.loads(f.read_text())
        if d.get("category") != cat:
            continue
        for it in d["response"].get("items", []):
            u = next((m.get("content", "") for m in it.get("messages", []) if m.get("role") == "user"), "")
            seen.append(u[:90].replace("\n", " "))
    return seen[:60]


def job(gen, cat, k, slots, rnd=1):
    out = RAW / (f"{gen}_{cat}_{k}.json" if rnd == 1 else f"{gen}_{cat}_r{rnd}_{k}.json")
    if out.exists():
        return out.name, "cached"
    user = (f"TOOL LIBRARY (* = required):\n{tool_library_text()}\n\nCATEGORY: {cat}\n{CAT_SPEC[cat]}\n\nSLOTS (write one item each, "
            f"in the given language, consistent with its system prompt):\n" +
            "\n".join(json.dumps({"slot": s["slot"], "lang": s["lang"], "system_prompt": s["system"]}, ensure_ascii=False) for s in slots))
    if rnd > 1:
        user += ("\n\nALREADY USED SCENARIOS (do NOT repeat these situations, apps or phrasings; pick different domains/tools):\n- "
                 + "\n- ".join(avoid_list(gen, cat)))
    res = chat_json(gen, GEN_SYSTEM, user, temperature=0.9)
    out.write_text(json.dumps({"generator": gen, "model": MODELS[gen], "category": cat, "slots": slots, "response": res}, ensure_ascii=False, indent=1))
    return out.name, len(res.get("items", []))


# round 2 (scope raised to ~400 raw / ~300 kept): top categories up towards ~44 raw each
COUNTS_R2 = {"single": 10, "parallel": 12, "multistep": 9, "ask": 11, "confirm": 9, "no_tool": 9,
             "escalate": 10, "local_easy": 13, "personal": 11}


def main(rnd=1):
    jobs = []
    for gi, gen in enumerate(["openai", "mistral"]):
        rng = random.Random(1000 * rnd + gi)
        for cat, n in (COUNTS if rnd == 1 else COUNTS_R2).items():
            pre = f"{gen[:2]}-" if rnd == 1 else f"{gen[:2]}{rnd}-"
            slots = [make_slot(rng, f"{pre}{cat}-{i}", cat) for i in range(n)]
            for k in range(0, n, BATCH):
                jobs.append((gen, cat, k // BATCH, slots[k:k + BATCH], rnd))
    with ThreadPoolExecutor(12) as ex:
        for r in ex.map(lambda a: job(*a), jobs):
            print(r, flush=True)
    usage_file = RAW / "usage_generate.json"
    prev = json.loads(usage_file.read_text()) if usage_file.exists() else {}
    for g, u in USAGE.items():
        for kk, v in u.items():
            prev.setdefault(g, {}).setdefault(kk, 0); prev[g][kk] += v
    usage_file.write_text(json.dumps(prev, indent=1))
    print(prev)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
