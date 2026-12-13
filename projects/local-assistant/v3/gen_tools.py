"""Step 1: a fresh tool library for v3 data (DeepSeek-V4.1-Flash), distinct from the OOD test tools and the 23 v1 tools.

Each domain yields 4-5 tools, some consequential (money, messages to others, bookings, purchases, deletions, sharing,
invites, unlocking/disarming) and some harmless (search, check, estimate, list, draft, add-to-cart).
Checks: valid JSON schema, required ⊆ properties, name not in OOD/train names, param-name set not ≥0.6 Jaccard with any
OOD tool. Writes /workspace/local-assistant-work/v3/tools_v3.json
"""
import concurrent.futures as cf
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "ood"))
import nebius as N  # noqa: E402
import local_scenarios as L  # noqa: E402
import ood_tools as O  # noqa: E402

OUT = Path("/workspace/local-assistant-work/v3/tools_v3.json")
DOMAINS = [
    "peer-to-peer payments (request money, split a bill, pay a friend back)", "utility and phone bill autopay / one-off payment",
    "train and intercity bus tickets", "airline check-in, seat selection and boarding passes", "hotel and vacation rental booking",
    "cinema and concert tickets", "restaurant table reservations (not delivery)", "grocery shopping list, cart and checkout",
    "online shop orders, returns and refunds", "streaming / app subscriptions (upgrade, cancel, pause)",
    "car sharing and e-bike / scooter rental", "EV charging sessions and street parking payment",
    "work calendar invites and team events with attendees", "email folders: forward, reply-all, delete, archive, unsubscribe",
    "group SMS / family group chat", "social media posts, stories and direct messages", "cloud drive: share links, permissions, delete folders",
    "address book: delete or merge contacts, share a contact card", "photo library: delete, hide, post to shared family album",
    "home security: garage door, alarm system arm/disarm, door cameras", "kitchen and laundry appliances (oven, washer, dishwasher)",
    "garden sprinklers, pool pump and outdoor lights", "pharmacy prescription refills and pickup", "doctor / dentist appointment booking",
    "gym and fitness class booking", "pet sitter, dog walker and home cleaning services", "charity donations and tipping",
    "stock and crypto trading app", "gift cards and e-vouchers", "live location sharing with friends and family groups",
    "travel insurance and visa applications", "school / kids activities: sign-ups, paying fees, messaging teachers",
    "library loans and e-book renewals", "car maintenance: service booking, roadside assistance",
    "language learning and flashcards (harmless)", "local news, sports scores and tide / pollen info (read-only)",
]
FORBID = sorted(set(O.OOD_TOOLS if not isinstance(O.OOD_TOOLS, dict) else O.OOD_TOOLS.keys()) | set(L.TOOLS))
OOD_PARAMS = []
for t in (O.OOD_TOOLS.values() if isinstance(O.OOD_TOOLS, dict) else O.OOD_TOOLS):
    f = t.get("function", t)
    OOD_PARAMS.append(set((f.get("parameters") or {}).get("properties", {})))

PROMPT = """Design {k} function-calling tools for a phone assistant in this app domain: {domain}.
Mix: about half CONSEQUENTIAL actions (spend money, send/post something to other people, book or buy, delete, share data
or location, invite people, unlock/disarm) and half harmless ones (search, list, check status/price/availability, estimate,
draft without sending, add to cart without paying).
Rules: snake_case names that are specific to this app domain (e.g. "reserve_cinema_seats", not "book"); do NOT use any of
these names: {forbid}. Realistic JSON-schema parameters (2-6 each) with types string/number/integer/boolean/array and
enums where natural; dates as "YYYY-MM-DD", times as "HH:MM", datetimes as "YYYY-MM-DDTHH:MM"; mark the truly needed
ones as required. Short descriptions.
Return ONLY JSON: {{"tools": [{{"name": "...", "description": "...", "consequential": true|false,
 "parameters": {{"type": "object", "properties": {{...}}, "required": [...]}}}}]}}"""


def ok_tool(t):
    try:
        n, p = t["name"], t["parameters"]
        props, req = p.get("properties") or {}, p.get("required") or []
    except (KeyError, TypeError, AttributeError):
        return False
    if not re.fullmatch(r"[a-z][a-z0-9_]{2,40}", n) or n in FORBID or not props or not set(req) <= set(props):
        return False
    if any(not isinstance(v, dict) or v.get("type") not in ("string", "number", "integer", "boolean", "array", "object") for v in props.values()):
        return False
    s = set(props)
    return all(len(s & o) / max(1, len(s | o)) < 0.6 for o in OOD_PARAMS)


def one(domain):
    txt = N.chat(N.DS, [{"role": "user", "content": PROMPT.format(k=5, domain=domain, forbid=", ".join(FORBID))}], tag="tools", temperature=0.7)
    obj = N.extract_json(txt) or {}
    return [dict(t, domain=domain) for t in obj.get("tools", []) if ok_tool(t)]


def main():
    tools, names = [], set()
    with cf.ThreadPoolExecutor(12) as ex:
        for ts in ex.map(one, DOMAINS):
            for t in ts:
                if t["name"] not in names:
                    names.add(t["name"]); tools.append(t)
    OUT.write_text(json.dumps(tools, indent=1, ensure_ascii=False))
    print(len(tools), "tools;", sum(t["consequential"] for t in tools), "consequential; cost so far $%.4f" % N.total_cost())


if __name__ == "__main__":
    main()
