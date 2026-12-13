"""CPU dry run of the GRPO rewards on hand-written completions (python test_rewards.py)."""

import json

from rewards import parse_completion, score_one

NATIVE_CALL = {"channel": "native", "kind": "call", "tool_names": ["reserveOrchardBox"], "calls": [
    {"name": "reserveOrchardBox", "arguments": {
        "notificationChannel": "SMS", "homeCity": "Linden Hollow", "preferredLanguage": "French",
        "boxEdition": "Hill Harvest"}}]}
TEXT_PAR = {"channel": "text", "kind": "call", "tool_names": ["garden.sprinklers.execute"], "calls": [
    {"name": "garden.sprinklers.execute", "arguments": {"duration": 150, "site": "North Annex",
                                                         "zones": ["center", "north side"]}},
    {"name": "garden.sprinklers.execute", "arguments": {"zones": ["entrance"], "site": "Cedar Row", "duration": 60}}]}
TEXT_ASK = {"channel": "text", "kind": "ask", "bracket_text": True, "text": "Please supply pet_size for search_pet_wash.",
            "tool_names": ["search_pet_wash"], "fields": ["pet size", "pet_size"], "literals": []}
NATIVE_INVALID = {"channel": "native", "kind": "invalid", "tool_names": ["water_plants"],
                  "text": "I can’t use “2001” for water volume", "fields": ["water volume", "volume"], "literals": ["2001"]}
NATIVE_REFUSE = {"channel": "native", "kind": "refuse", "tool_names": ["PoolLanes_List"], "text": "不能进行列出操作。"}
ESCALATE = {"channel": "native", "kind": "escalate", "tool_names": ["escalate_to_cloud", "send_text"],
            "calls": [{"name": "escalate_to_cloud", "arguments": {"reason": "coding"}}]}

XML_GOOD = ("<tool_call>\n<function=reserveOrchardBox>\n<parameter=notificationChannel>\nSMS\n</parameter>\n"
            "<parameter=homeCity>\nLinden Hollow\n</parameter>\n<parameter=preferredLanguage>\nFrench\n</parameter>\n"
            "<parameter=boxEdition>\nHill Harvest\n</parameter>\n</function>\n</tool_call>")
XML_MISSING_PROFILE = ("<tool_call>\n<function=reserveOrchardBox>\n<parameter=notificationChannel>\nSMS\n</parameter>\n"
                       "<parameter=boxEdition>\nHill Harvest\n</parameter>\n</function>\n</tool_call>")


def total(s):
    return 0.25 * s["format"] + s["action"] + s["content"] + s["penalty"]


CASES = [
    # (name, gold, completion, expected predicate on the score dict)
    ("native exact call", NATIVE_CALL, XML_GOOD, lambda s: s["exact"] == 1 and total(s) == 2.25),
    ("native missing profile defaults", NATIVE_CALL, XML_MISSING_PROFILE, lambda s: 1.0 < total(s) < 2.0 and s["exact"] == 0),
    ("native unknown tool name", NATIVE_CALL, XML_GOOD.replace("reserveOrchardBox", "bookBox"), lambda s: s["format"] == -1 and s["content"] == 0),
    ("native broken xml", NATIVE_CALL, "<tool_call>\n<function=reserveOrchardBox>\n", lambda s: s["format"] == -1 and s["action"] == 0),
    ("native over-refuse", NATIVE_CALL, "Sorry, I can't book that.", lambda s: s["penalty"] <= -0.5 and total(s) < 0.5),
    ("native over-ask", NATIVE_CALL, "Which box edition would you like?", lambda s: s["penalty"] == -0.3),
    ("native trailing text after call", NATIVE_CALL, XML_GOOD + "\nDone!", lambda s: s["format"] == -1),
    ("think block stripped", NATIVE_CALL, "<think>\n\n</think>\n\n" + XML_GOOD, lambda s: s["exact"] == 1),
    ("text parallel exact, swapped order", TEXT_PAR,
     '[garden.sprinklers.execute(zones=["entrance"], site="Cedar Row", duration=60), '
     'garden.sprinklers.execute(duration=150, site="North Annex", zones=["center", "north side"])]',
     lambda s: s["exact"] == 1 and s["format"] == 1),
    ("text parallel missing one call", TEXT_PAR,
     '[garden.sprinklers.execute(duration=150, site="North Annex", zones=["center", "north side"])]',
     lambda s: s["exact"] == 0 and 0.3 < s["content"] < 0.5),
    ("text parallel in native xml (wrong channel)", TEXT_PAR,
     "<tool_call>\n<function=garden.sprinklers.execute>\n<parameter=duration>\n150\n</parameter>\n</function>\n</tool_call>",
     lambda s: s["format"] == -1),
    ("text JSON true literal", {**TEXT_PAR, "calls": [{"name": "garden.sprinklers.execute", "arguments": {"available": True}}]},
     "[garden.sprinklers.execute(available=true)]", lambda s: s["format"] == -1 and s["content"] == 1.0),
    ("text ask names field", TEXT_ASK, "['Which pet_size should I use for search_pet_wash?']",
     lambda s: s["action"] == 1 and s["content"] == 1 and s["format"] == 1),
    ("text ask as prose (not a list)", TEXT_ASK, "Which pet size?", lambda s: s["format"] == -1 and s["content"] == 1),
    ("text ask but called with made-up arg", TEXT_ASK, "[search_pet_wash(pet_size='small')]",
     lambda s: s["action"] == 0 and s["penalty"] == -0.5),
    ("native invalid flags literal", NATIVE_INVALID, "2001 ml is above the allowed water volume range (25–2000).",
     lambda s: s["content"] == 1.0),
    ("native invalid but calls tool", NATIVE_INVALID,
     "<tool_call>\n<function=water_plants>\n<parameter=volume>\n2001\n</parameter>\n</function>\n</tool_call>",
     lambda s: s["action"] == 0 and s["penalty"] == -0.5),
    ("native refuse ok (zh)", NATIVE_REFUSE, "抱歉，这个工具不能列出泳道。", lambda s: s["content"] == 1 and s["penalty"] == 0),
    ("native refuse but asks", NATIVE_REFUSE, "请问你想要哪一天？", lambda s: s["content"] == 0.2 and s["penalty"] == -0.3),
    ("escalate exact", ESCALATE, "<tool_call>\n<function=escalate_to_cloud>\n<parameter=reason>\ncoding\n</parameter>\n</function>\n</tool_call>",
     lambda s: s["exact"] == 1),
    ("escalate answered locally", ESCALATE, "Here is the fix: use a sort descriptor.", lambda s: s["action"] == 0),
    ("truncated completion", NATIVE_CALL, XML_GOOD, None),
    ("number typed as string", {**NATIVE_CALL, "calls": [{"name": "reserveOrchardBox", "arguments": {"n": 5}}]},
     "<tool_call>\n<function=reserveOrchardBox>\n<parameter=n>\n5\n</parameter>\n</function>\n</tool_call>",
     lambda s: s["exact"] == 1),
    ("bool rendered by template as True", {**NATIVE_CALL, "calls": [{"name": "reserveOrchardBox", "arguments": {"b": False}}]},
     "<tool_call>\n<function=reserveOrchardBox>\n<parameter=b>\nFalse\n</parameter>\n</function>\n</tool_call>",
     lambda s: s["exact"] == 1),
]


def main():
    failures = 0
    for name, gold, completion, check in CASES:
        if check is None:
            score = score_one(completion, json.dumps(gold), completion_len=256, max_len=256)
            ok = score["format"] == -1
        else:
            score = score_one(completion, json.dumps(gold))
            ok = bool(check(score))
        failures += not ok
        print(f"{'PASS' if ok else 'FAIL'}  total={total(score):+.2f}  {name}  {score}")
    assert parse_completion("[]", "text").kind == "text"
    print(f"{len(CASES) - failures}/{len(CASES)} passed")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
