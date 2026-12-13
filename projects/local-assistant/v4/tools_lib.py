"""Fresh v4 tool schemas, distinct from OOD / BFCL / ACEBench / v1 / v3 names."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from paths import ACE_DIR, BFCL_DIR, DATA, LA, V3_WORK, work

sys.path.insert(0, str(LA))
import local_scenarios as L  # noqa: E402


def _json_or_jsonl(path: Path):
    raw = path.read_text(encoding="utf-8")
    try:
        data = json.loads(raw)
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            return [data]
    except json.JSONDecodeError:
        pass
    return [json.loads(l) for l in raw.splitlines() if l.strip()]


def _fn_name(t) -> str | None:
    if isinstance(t, str):
        return t
    if not isinstance(t, dict):
        return None
    if isinstance(t.get("name"), str):
        return t["name"]
    fn = t.get("function")
    if isinstance(fn, dict) and isinstance(fn.get("name"), str):
        return fn["name"]
    if isinstance(fn, str):
        return fn
    return None


def ace_tool_names() -> set[str]:
    names = set()
    if not ACE_DIR.exists():
        return names
    for f in ACE_DIR.glob("data_*/*.json"):
        if "possible_answer" in str(f):
            continue
        try:
            items = _json_or_jsonl(f)
        except Exception:
            continue
        for it in items:
            if not isinstance(it, dict):
                continue
            fn = it.get("function") or it.get("functions") or []
            if isinstance(fn, dict):
                fn = [fn]
            for t in fn:
                n = _fn_name(t)
                if n:
                    names.add(n)
    return names


def bfcl_tool_names() -> set[str]:
    names = set()
    if not BFCL_DIR.exists():
        return names
    for f in BFCL_DIR.glob("BFCL_v4_*.json"):
        try:
            items = _json_or_jsonl(f)
        except Exception:
            continue
        for e in items:
            if not isinstance(e, dict):
                continue
            for key in ("function", "functions"):
                fn = e.get(key) or []
                if isinstance(fn, dict):
                    fn = [fn]
                if isinstance(fn, str):
                    try:
                        fn = json.loads(fn)
                    except json.JSONDecodeError:
                        continue
                for t in fn if isinstance(fn, list) else []:
                    n = _fn_name(t)
                    if n:
                        names.add(n)
    return names


def ood_tools():
    sys.path.insert(0, str(LA / "ood"))
    import ood_tools as O  # noqa: E402
    tools = O.OOD_TOOLS
    if isinstance(tools, dict):
        return tools
    return {t.get("function", t)["name"]: t for t in tools}


def ood_param_sets() -> list[set[str]]:
    out = []
    for t in ood_tools().values():
        f = t.get("function", t)
        out.append(set((f.get("parameters") or {}).get("properties", {})))
    return out


def forbidden_names() -> set[str]:
    names = set(L.TOOLS)
    names |= set(ood_tools())
    names |= ace_tool_names()
    names |= bfcl_tool_names()
    tv3 = V3_WORK / "tools_v3.json"
    if tv3.exists():
        for t in json.loads(tv3.read_text()):
            if isinstance(t, dict) and t.get("name"):
                names.add(t["name"])
    names.add("escalate_to_cloud")
    return names


FAMILIES = [
    "community_garden", "harbor_ferry", "escape_room", "pottery_studio", "city_farmers_market",
    "climbing_gym", "board_game_cafe", "night_market_stall", "laundromat_lockers", "tool_library",
    "community_workshop", "rowboat_rental", "city_bike_tour", "language_exchange_meetup", "seed_swap",
    "darkroom_studio", "vinyl_listening_bar", "kite_rental_beach", "community_oven", "toy_library",
    "makers_laser_lab", "roof_apiary", "amateur_radio_club", "ice_rink_session", "community_choir",
    "local_food_co_op", "neighborhood_toolshare", "tide_pool_tour", "storytime_library_room", "dog_agility_yard",
    "community_dark_sky", "clay_firing_kiln", "repair_cafe_slot", "community_sauna", "youth_chess_club",
    "city_orchard_pick", "rain_barrel_workshop", "neighborhood_film_club", "community_bread_oven", "senior_mahjong_room",
    "community_radio_booth", "local_seed_library", "harbor_kayak_dawn", "climbing_cave_kids", "community_loom_room",
    "city_compost_drop", "neighborhood_swap_meet", "community_print_press", "local_honey_pickup", "river_cleanup_shift",
]


def _props(prefix: str, fields: list[tuple]) -> tuple[dict, list[str]]:
    props, req = {}, []
    for item in fields:
        name, typ, *rest = item
        key = f"{prefix}_{name}"
        spec = {"type": typ}
        if rest and isinstance(rest[0], list):
            spec["enum"] = rest[0]
        if rest and typ in ("number", "integer") and isinstance(rest[0], dict):
            spec.update(rest[0])
        if typ == "array":
            spec["items"] = {"type": (rest[0] if rest and isinstance(rest[0], str) else "string")}
        if typ == "object" and rest and isinstance(rest[0], dict):
            spec["properties"] = rest[0]
            spec["required"] = rest[1] if len(rest) > 1 and isinstance(rest[1], list) else list(rest[0])
        props[key] = spec
        required = True
        if rest and rest[-1] is False:
            required = False
        if typ == "object" and len(rest) >= 3 and rest[2] is False:
            required = False
        if required:
            req.append(key)
    return props, req


def _openai_tool(t: dict) -> dict:
    return {"type": "function", "function": {
        "name": t["name"], "description": t["description"],
        "parameters": {"type": "object", "properties": t["properties"], "required": t["required"]},
    }}


def family_tools(prefix: str, forbid: set[str], ood_params: list[set[str]]) -> list[dict]:
    label = prefix.replace("_", " ")
    specs = [
        ("search_%s_options", False, f"Search available {label} options.",
         [("query", "string"), ("date", "string"), ("party_size", "integer", {"minimum": 1, "maximum": 20}),
          ("window", "string", ["morning", "afternoon", "evening", "night"], False)]),
        ("book_%s_slot", True, f"Book a {label} slot. Confirm with the user first.",
         [("slot_id", "string"), ("date", "string"), ("start_time", "string"),
          ("party_size", "integer", {"minimum": 1, "maximum": 20}),
          ("contact_name", "string"), ("notes", "string", False)]),
        ("cancel_%s_booking", True, f"Cancel an existing {label} booking.",
         [("booking_id", "string"), ("reason", "string", ["schedule_conflict", "weather", "illness", "other"], False)]),
        ("check_%s_status", False, f"Check the status of a {label} booking or listing.",
         [("booking_id", "string"), ("include_history", "boolean", False)]),
    ]
    out = []
    for tmpl, cons, desc, fields in specs:
        name = tmpl % prefix
        if name in forbid or not re.fullmatch(r"[a-z][a-z0-9_]{2,60}", name):
            name = name + "_v4"
            if name in forbid:
                continue
        props, req = _props(prefix, fields)
        s = set(props)
        if any(len(s & o) / max(1, len(s | o)) >= 0.6 for o in ood_params):
            # prefix already unique; skip if still too close
            continue
        out.append({
            "name": name, "description": desc, "consequential": cons, "domain": prefix,
            "properties": props, "required": req,
        })
    return out


def build_tools() -> list[dict]:
    forbid = forbidden_names()
    ood_params = ood_param_sets()
    tools, names = [], set()
    for fam in FAMILIES:
        for t in family_tools(fam, forbid | names, ood_params):
            if t["name"] not in names:
                names.add(t["name"])
                tools.append(t)
    path = work("tools_v4.json")
    path.write_text(json.dumps(tools, indent=1, ensure_ascii=False))
    return tools


def load_tools() -> list[dict]:
    p = work("tools_v4.json")
    if p.exists():
        return json.loads(p.read_text())
    return build_tools()


def as_openai(tools: list[dict], include_escalate: bool = False) -> list[dict]:
    rows = [_openai_tool(t) for t in tools]
    if include_escalate:
        rows.append(L.TOOLS["escalate_to_cloud"] if isinstance(L.TOOLS["escalate_to_cloud"], dict)
                    and L.TOOLS["escalate_to_cloud"].get("type") == "function"
                    else {"type": "function", "function": L.TOOLS["escalate_to_cloud"]["function"]
                          if "function" in L.TOOLS["escalate_to_cloud"] else L.TOOLS["escalate_to_cloud"]})
    return rows


def local_openai_tools() -> list[dict]:
    out = []
    for t in L.TOOLS.values():
        if isinstance(t, dict) and t.get("type") == "function":
            out.append(t)
        elif isinstance(t, dict) and "function" in t:
            out.append({"type": "function", **({} if t.get("type") else {}), "function": t["function"]} if t.get("type") == "function" else {"type": "function", "function": t["function"]})
        elif isinstance(t, dict) and "name" in t:
            out.append({"type": "function", "function": t})
    # de-dup
    seen, clean = set(), []
    for t in out:
        n = t["function"]["name"]
        if n not in seen:
            seen.add(n)
            clean.append(t)
    return clean
