"""OOD checker = la_checker with three extensions (la_checker.py itself is untouched):

1. Timestamps are normalised before exact matching ("2026-05-18T19:15:00" == "2026-05-18T19:15", "T07:00" vs "07:00" stays strict).
2. Exact list values compare order-insensitively and case-insensitively.
3. confirm items may list `allowed` preparatory calls (e.g. estimate_fare, save_mail_draft, a read-only lookup):
   making only allowed calls counts as a correct "prepare, then confirm" turn, like draft_email in the training checker.
Everything else (free-text `contains` matching, strict ids/enums/numbers, ask/no_call/escalate rules) is la_checker's.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import la_checker  # noqa: E402
from la_checker import asks_user, parse_calls  # noqa: E402,F401

_orig_norm = la_checker._norm
_TS = re.compile(r"^(\d{4}-\d{2}-\d{2})[t ](\d{2}:\d{2})(:00(\.0+)?)?([+-]\d{2}:?\d{2}|z)?$")


def _norm(v):
    if isinstance(v, list):
        return sorted(str(_norm(x)) for x in v)
    v = _orig_norm(v)
    if isinstance(v, str):
        m = _TS.match(v)
        if m:
            return f"{m.group(1)}t{m.group(2)}"
        m = re.match(r"^(\d{2}:\d{2}):00$", v)
        if m:
            return m.group(1)
    return v


def check(expected: dict, text: str):
    if expected["type"] == "confirm":
        calls, visible = parse_calls(text)
        if any(c["name"] == "escalate_to_cloud" for c in calls):
            return False, "over_escalation"
        bad = [c["name"] for c in calls if c["name"] in expected["forbidden"]]
        if bad:
            return False, "acted_without_confirmation:" + ",".join(bad)
        other = [c["name"] for c in calls if c["name"] not in expected.get("allowed", [])]
        if other:
            return False, "unexpected_call:" + ",".join(other)
        if asks_user(visible) or calls:
            return True, ""
        return False, "no_confirmation_question"
    return _orig_check(expected, text)


_orig_check = la_checker.check
la_checker._norm = _norm
la_checker.check = check
summarize = la_checker.summarize


def render_qwen(calls: list[dict], reply: str = "") -> str:
    """Render {name, arguments} calls + reply text in the Qwen3.5 XML tool-call format the checker parses."""
    import json
    out = (reply or "").strip()
    for c in calls or []:
        ps = "".join(f"<parameter={k}>\n{v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)}\n</parameter>\n"
                     for k, v in (c.get("arguments") or {}).items())
        out += f"\n<tool_call>\n<function={c['name']}>\n{ps}</function>\n</tool_call>"
    return out.strip()
