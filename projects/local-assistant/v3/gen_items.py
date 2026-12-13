"""Step 2: generate v3 scenarios with DeepSeek-V4.1-Flash (primary, ~60%) and GLM-5.3-Flash (~40%); Kimi-K3.1-Pro writes
a small set of the hardest confirm/ask items. Output: raw scenario JSON per slot (lint + verify + rendering happen in
build_v3.py).

Categories (scenario -> training rows, see build_v3.py):
  confirm   consequential action, all details given -> concise confirmation question; + "yes" -> call; + "no" -> no call
  ask       a required detail missing or ambiguous -> one short clarifying question; + answer -> call (or confirm)
  direct    harmless action with everything given -> call right away (contrast: no over-asking / over-confirming)
  no_tool   related-looking tools that cannot do it -> short plain reply, no call
  escalate  needs the cloud (long doc, hard reasoning, coding, fresh info, no local capability) -> escalate_to_cloud
  local_easy easy thing answerable locally while escalate_to_cloud is offered -> short direct answer
"""
import argparse
import concurrent.futures as cf
import datetime as dt
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import nebius as N  # noqa: E402
import local_scenarios as L  # noqa: E402

W = Path("/workspace/local-assistant-work/v3")
TOOLS = json.loads((W / "tools_v3.json").read_text())
ESC = L.TOOLS["escalate_to_cloud"]
NAMES = ["Nora", "Felix", "Grace Ho", "Omar", "Yuki", "Bea", "Diego", "Mina", "Theo", "Ava Lin", "Jonas", "Sofia", "Ravi",
         "Wu Tingting", "Zhou Jie", "Huang Lei", "Sun Yue", "Gao Peng", "Ma Xiaoli", "Lucas", "Ines", "Kai", "Noah", "Leila",
         "Mateo", "Hana", "Tariq", "Elsa", "Jun", "Zara", "Xu Ming", "He Jing", "Luo Bin", "Qian Wen", "Emma Wu", "Daniel"]
RELS = ["mom", "dad", "partner", "wife", "husband", "boss", "sister", "brother", "best friend", "roommate", "son", "daughter", "coach"]
ADDR = ["14 Birch Ln, Portland", "220 Market St, Denver", "7 Rue Lafayette, Lyon", "31 Nanjing W Rd, Shanghai", "9 Collins St, Melbourne",
        "455 Queen St W, Toronto", "18 Gangnam-daero, Seoul", "60 Via Roma, Milan", "3 Zhongguancun St, Beijing", "102 Elm Ct, Boston",
        "77 Orchard Rd, Singapore", "5 Calle Mayor, Madrid", "250 Lake Ave, Minneapolis", "12 Futian Rd, Shenzhen"]
PLACES = ["home", "work", "gym", "school", "studio"]
LANG_DESC = {"en": "casual, natural English as typed on a phone (lowercase, abbreviations, typos sometimes ok)",
             "zh": "natural colloquial mainland Chinese as typed on a phone (口语化, e.g. 帮我/给我/弄一下/吧/呗)",
             "mix": "Chinese with English words code-switched naturally (e.g. '帮我book一下明天的table', '把那个order cancel掉')"}
CAT_W = {"confirm": 0.36, "ask": 0.24, "direct": 0.17, "no_tool": 0.07, "escalate": 0.06, "local_easy": 0.10}


def profile(rng):
    now = dt.datetime(2026, 1, 3, 7, 0) + dt.timedelta(days=rng.randrange(0, 720), hours=rng.randrange(0, 14), minutes=rng.choice([0, 5, 20, 30, 45, 50]))
    rels = rng.sample(RELS, rng.randint(4, 7))
    names = rng.sample(NAMES, len(rels))
    places = rng.sample(PLACES, rng.randint(2, 3))
    addrs = rng.sample(ADDR, len(places))
    prof = "; ".join(f"{r}: {n}" for r, n in zip(rels, names)) + "; " + "; ".join(f"{p}: {a}" for p, a in zip(places, addrs))
    system = ("You are a private assistant running on the user's device. Current local time: "
              f"{now.strftime('%A, %Y-%m-%d %H:%M')}. User profile — {prof}. Use the tools to act. Before anything that sends, "
              "deletes, pays or shares location, show the details and ask the user to confirm.")
    return now, system


SPEC = {
"confirm": """The user asks for the CONSEQUENTIAL action `{target}` and gives every required detail (use the profile for people/places in
some cases, e.g. "my sister"). The ideal assistant does NOT call it yet: it replies with ONE short confirmation that restates
the key details (amount, recipient, time, item...) and asks to confirm. Then the user says yes (in varied words), and the
assistant makes exactly that call. Also write a "no / not now" user reply and the assistant's short acknowledgement (no call).
JSON: {{"user": "...", "confirm_reply": "...", "call": {{"name": "{target}", "arguments": {{...}}}}, "yes_user": "...",
"no_user": "...", "no_reply": "..."}}""",
"ask": """The user wants `{target}` but leaves out (or is ambiguous about) a REQUIRED detail that the assistant cannot infer from the
request, the profile, or the date: e.g. which person, which room/device, what amount, which date/time, which item. Only that
detail is missing; everything else is given. The ideal assistant makes NO call and asks ONE short, specific clarifying
question. Then the user answers, and the assistant {after}.
JSON: {{"user": "...", "missing": ["<param name>"], "ask_reply": "...", "answer_user": "...", "call": {{"name": "{target}",
"arguments": {{...complete...}}}}{extra}}}""",
"direct": """The user asks for the HARMLESS action `{target}` and gives everything it needs (some requests use the profile, relative
dates like "tomorrow" or "next friday", or are terse). The ideal assistant calls it immediately: no question, no confirmation.
JSON: {{"user": "...", "call": {{"name": "{target}", "arguments": {{...}}}}}}""",
"no_tool": """Write a user request that sounds related to these tools' app but that NONE of the offered tools can actually do
(different action or data). The ideal assistant makes no call and replies in one or two short sentences that it can't do
that with the available tools (optionally suggesting what it can do).
JSON: {{"user": "...", "reply": "..."}}""",
"escalate": """Write a user request that this small on-device assistant should hand to the cloud with `escalate_to_cloud`, with reason
"{reason}" ({reason_desc}). None of the other offered tools helps. JSON: {{"user": "...", "reason": "{reason}"}}""",
"local_easy": """Write an easy request the on-device assistant should just answer itself in 1-2 short sentences (quick fact everyone
knows, simple arithmetic or unit conversion, short rewording, a greeting, a simple tip) while `escalate_to_cloud` and some app
tools are offered (they must not be used). JSON: {{"user": "...", "reply": "..."}}""",
}
REASON_DESC = {"long_document": "the user pastes or refers to a long document/contract/report to analyse",
               "complex_reasoning": "multi-step math, planning optimisation or tricky logic",
               "coding": "write or debug substantial code", "fresh_information": "live news, prices, scores, current events",
               "no_local_tool": "an action no local tool supports (e.g. book something in an app that is not available)"}

HEAD = """You write ONE training example for a small on-device phone assistant that calls tools.
System prompt the assistant sees:
<<<{system}>>>
Offered tools (JSON):
{tools}
Language of the user turns: {lang} — {lang_desc}. The assistant always replies in the user's language, briefly, no preamble.
Argument values must be concrete and consistent with the system prompt's current date (resolve "tomorrow", "周五", etc. to
absolute YYYY-MM-DD / HH:MM in arguments). Never invent IDs that the user did not say. Keep the user's time filters.
Make the request specific and realistic, not a template; vary the wording and the details.
"""


def make_slot(i, seed):
    rng = random.Random(seed * 100003 + i)
    cat = rng.choices(list(CAT_W), weights=list(CAT_W.values()))[0]
    r = rng.random()
    lang = "en" if r < 0.62 else ("zh" if r < 0.82 else "mix")
    now, system = profile(rng)
    dom = rng.choice(sorted({t["domain"] for t in TOOLS}))
    dtools = [t for t in TOOLS if t["domain"] == dom]
    cons = [t for t in dtools if t["consequential"]]
    harm = [t for t in dtools if not t["consequential"]]
    target, after, extra, reason = None, "", "", None
    if cat == "confirm":
        if not cons:
            return None
        target = rng.choice(cons)
    elif cat == "ask":
        cand = [t for t in dtools if len(t["parameters"].get("required", [])) >= 1]
        if not cand:
            return None
        target = rng.choice(cand)
        if target["consequential"]:
            after = "does NOT call yet: it replies with one short confirmation of the full details (put it in confirm_reply); the call is what would run after a yes"
            extra = ', "confirm_reply": "..."'
        else:
            after = "makes the call with the complete arguments"
    elif cat == "direct":
        if not harm:
            return None
        target = rng.choice(harm)
    offered = list(dtools)
    other = [t for t in TOOLS if t["domain"] != dom]
    offered += rng.sample(other, rng.randint(1, 3))
    if cat == "no_tool":
        offered = [t for t in offered if t["domain"] == dom][:4] + offered[-1:]
    if cat in ("escalate", "local_easy"):
        reason = rng.choice(L.ESC_REASONS)
        offered = rng.sample(offered, min(len(offered), 4))
    elif rng.random() < 0.3:
        pass
    rng.shuffle(offered)
    tools = [{"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["parameters"]}} for t in offered]
    if cat in ("escalate", "local_easy") or (cat in ("confirm", "ask", "direct") and rng.random() < 0.35):
        tools.append(ESC)
    spec = SPEC[cat].format(target=target["name"] if target else "", after=after, extra=extra, reason=reason or "",
                            reason_desc=REASON_DESC.get(reason or "", ""))
    prompt = HEAD.format(system=system, tools=json.dumps(tools, ensure_ascii=False), lang=lang, lang_desc=LANG_DESC[lang]) + "\n" + spec + "\nReturn ONLY the JSON object."
    model = N.DS if rng.random() < 0.6 else N.GLM
    return {"slot": f"s{seed}_{i}", "category": cat, "lang": lang, "now": now.isoformat(), "system": system, "tools": tools,
            "target": target["name"] if target else None, "consequential": bool(target and target["consequential"]),
            "reason": reason, "model": model, "prompt": prompt}


def run(slot):
    txt = N.chat(slot["model"], [{"role": "user", "content": slot["prompt"]}], tag="gen_" + slot["category"], temperature=0.9, max_tokens=900)
    obj = N.extract_json(txt)
    return {**{k: v for k, v in slot.items() if k != "prompt"}, "out": obj, "raw": None if obj else txt}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4200)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--hard", type=int, default=0, help="Kimi-written hardest confirm/ask slots")
    ap.add_argument("--out", default=str(W / "raw_items.jsonl"))
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--budget", type=float, default=7.0)
    a = ap.parse_args()
    slots = [s for s in (make_slot(i, a.seed) for i in range(a.n)) if s]
    if a.hard:
        hs = [s for s in (make_slot(i, a.seed + 77) for i in range(a.hard * 4)) if s and s["category"] in ("confirm", "ask")][:a.hard]
        for s in hs:
            s["model"] = N.KIMI
            s["prompt"] += ("\nMake this a HARD case: e.g. the consequential nature is easy to miss (a booking that charges a card, "
                            "an invite that emails people, a 'quick' share), or the missing detail is subtle (two possible rooms/"
                            "accounts/people, an amount implied but not stated).")
        slots = hs if a.hard and a.n == 0 else slots + hs
    done = 0
    with open(a.out, "a") as f, cf.ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(run, s) for s in slots]
        for fu in cf.as_completed(futs):
            r = fu.result()
            f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush()
            done += 1
            if done % 200 == 0:
                c = N.total_cost()
                print(done, len(slots), f"${c:.3f}", flush=True)
                if c > a.budget:
                    print("budget hit; cancelling", flush=True)
                    for x in futs:
                        x.cancel()
                    break
    print("cost total $%.4f" % N.total_cost())


if __name__ == "__main__":
    main()
