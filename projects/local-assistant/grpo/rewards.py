"""Programmatic, verifiable GRPO rewards for the on-device tool-calling assistant.

Every reward reads the gold action stored with the prompt (``gold`` column, a JSON
string) and the decoded completion. No model or API is called. Two output channels
are graded:

* ``native``: Qwen3.5 XML tool calls (``<tool_call><function=..>``) or plain text.
* ``text``: the ACEBench-style bracket contract ``[Api(k=v), ...]`` or ``['message']``.

Gold ``kind`` is one of ``call``, ``escalate``, ``ask``, ``invalid``, ``refuse``,
``confirm``. Reward functions follow TRL's ``f(prompts, completions, **kwargs)``.
"""

from __future__ import annotations

import ast
import itertools
import json
import re
from dataclasses import dataclass, field

TEXT_KINDS = frozenset({"ask", "invalid", "refuse", "confirm"})
CALL_KINDS = frozenset({"call", "escalate"})
ESCALATE = "escalate_to_cloud"
MAX_TEXT_CHARS = 400
MAX_COMPLETION_TOKENS: int | None = None   # set by the trainer; full-length completions count as truncated

THINK = re.compile(r"^\s*<think>.*?</think>\s*", re.S)
TOOL_BLOCK = re.compile(r"<tool_call>\s*<function=([^>\n]+)>\s*(.*?)\s*</function>\s*</tool_call>", re.S)
PARAM = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)
FENCE = re.compile(r"^```[a-zA-Z]*\s*(.*?)\s*```$", re.S)
ASK_CUES = re.compile(
    r"[?？]|请提供|请问|请告诉|哪[个一些位天]|什么|多少|几[个点]|告诉我|确认|"
    r"\b(which|what|when|where|how many|could you|can you|please (provide|specify|share|tell|confirm)|"
    r"let me know|do you want|shall i|should i)\b", re.I)
REFUSE_CUES = re.compile(
    r"无法|不能|没有|不支持|做不到|做不了|抱歉|超出|不提供|缺少|不包括|不具备|办不到|"
    r"\b(can't|cannot|can not|unable|not able|isn't (possible|supported)|not supported|no (available )?tools?|"
    r"don't have|do not have|doesn't (have|support|let)|don't (let|support|offer|cover)|lacks?|no option|"
    r"sorry|not possible|outside|not available|none of)\b", re.I)
INVALID_CUES = re.compile(
    r"不能用|无法使用|不符合|不在|超出|超过|必须|不是有效|无效|格式|范围|"
    r"\b(can't use|cannot use|invalid|not valid|isn't valid|not allowed|allowed|range|must|format|"
    r"isn't accepted|not accepted|at least|at most|exceeds|between)\b", re.I)


@dataclass
class Parsed:
    channel: str                 # "native" | "text" | "plain"
    calls: list = field(default_factory=list)   # [{"name", "arguments"}]
    text: str = ""               # free text or joined bracket messages
    valid: bool = True           # well-formed in its own channel
    names_ok: bool = True        # every called name is in the offered tools
    trailing: bool = False       # text after the last native call

    @property
    def kind(self) -> str:
        if self.calls:
            return "escalate" if all(c["name"] == ESCALATE for c in self.calls) else "call"
        return "text"


def strip_think(text: str) -> str:
    return THINK.sub("", text or "", count=1).strip()


def native_value(raw: str):
    value = raw.strip("\n")
    try:
        return json.loads(value)
    except (ValueError, TypeError):
        pass
    lowered = value.strip()
    if lowered in {"True", "False"}:
        return lowered == "True"
    if lowered == "None":
        return None
    return value


def parse_native(text: str, tool_names=()) -> Parsed:
    blocks = list(TOOL_BLOCK.finditer(text))
    opened = text.count("<tool_call>")
    if not blocks:
        bad = opened > 0 or "<function=" in text or "</tool_call>" in text
        return Parsed("plain", text=text.strip(), valid=not bad)
    calls = []
    for block in blocks:
        name = block[1].strip()
        args = {m[1].strip(): native_value(m[2]) for m in PARAM.finditer(block[2])}
        calls.append({"name": name, "arguments": args})
    names = set(tool_names)
    prefix = text[:blocks[0].start()].strip()
    suffix = text[blocks[-1].end():].strip()
    return Parsed(
        "native", calls=calls, text=prefix, valid=opened == len(blocks),
        names_ok=not names or all(c["name"] in names for c in calls), trailing=bool(suffix),
    )


def _dotted(node) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted(node.value)
        return f"{base}.{node.attr}" if base else None
    return None


_JSON_NAMES = {"true": True, "false": False, "null": None, "none": None}


def _literal(node):
    if isinstance(node, ast.Name) and node.id.lower() in _JSON_NAMES:
        return _JSON_NAMES[node.id.lower()], False
    return ast.literal_eval(node), True


def parse_bracket(text: str, tool_names=()) -> Parsed | None:
    """Parse ``[f(a=1), g.h(b='x')]`` or ``['message']``; None when it is not a list."""
    body = text.strip()
    fenced = FENCE.match(body)
    if fenced:
        body = fenced[1].strip()
    if not (body.startswith("[") and body.endswith("]")):
        return None
    try:
        tree = ast.parse(body, mode="eval").body
    except SyntaxError:
        return Parsed("text", text=body, valid=False)
    if not isinstance(tree, ast.List):
        return Parsed("text", text=body, valid=False)
    calls, messages, valid = [], [], not fenced
    for element in tree.elts:
        if isinstance(element, ast.Call):
            name = _dotted(element.func)
            if name is None or element.args:
                valid = False
            args = {}
            for keyword in element.keywords:
                if keyword.arg is None:
                    valid = False
                    continue
                try:
                    value, strict = _literal(keyword.value)
                except (ValueError, SyntaxError, TypeError):
                    value, strict = ast.unparse(keyword.value), False
                valid &= strict
                args[keyword.arg] = value
            calls.append({"name": name or "", "arguments": args})
        elif isinstance(element, ast.Constant) and isinstance(element.value, str):
            messages.append(element.value)
        else:
            valid = False
    if calls and messages:
        valid = False
    names = set(tool_names)
    return Parsed(
        "text", calls=calls, text=" ".join(messages), valid=valid,
        names_ok=not names or all(c["name"] in names for c in calls),
    )


def parse_completion(text: str, channel: str, tool_names=()) -> Parsed:
    body = strip_think(text)
    if channel == "text":
        parsed = parse_bracket(body, tool_names)
        if parsed is not None:
            return parsed
        native = parse_native(body, tool_names)
        native.valid = False          # wrong channel for the bracket contract
        return native
    native = parse_native(body, tool_names)
    if native.calls or not body.startswith("["):
        return native
    bracket = parse_bracket(body, tool_names)
    if bracket is not None and bracket.calls:
        bracket.valid = False         # bracket calls in a native-tool prompt
        return bracket
    return native


# ---------------------------------------------------------------- value matching
def _number(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip()).casefold()


def value_score(gold, pred) -> float:
    """1 for an exact (type-tolerant) match, partial credit for near misses."""
    if gold == pred and type(gold) is type(pred):
        return 1.0
    if isinstance(gold, bool) or isinstance(pred, bool):
        as_text = {True: "true", False: "false"}
        g = as_text.get(gold, gold) if isinstance(gold, bool) else gold
        p = as_text.get(pred, pred) if isinstance(pred, bool) else pred
        return 1.0 if isinstance(g, str) and isinstance(p, str) and _norm(g) == _norm(p) else 0.0
    g_num, p_num = _number(gold), _number(pred)
    if g_num is not None and p_num is not None:
        return 1.0 if abs(g_num - p_num) < 1e-9 else 0.0
    if isinstance(gold, str) and isinstance(pred, str):
        if gold.strip() == pred.strip():
            return 1.0
        return 0.5 if _norm(gold) == _norm(pred) else 0.0
    if isinstance(gold, list) and isinstance(pred, list):
        if len(gold) != len(pred):
            return 0.0
        ordered = [value_score(g, p) for g, p in zip(gold, pred)]
        if all(score == 1.0 for score in ordered):
            return 1.0
        remaining, total = list(pred), 0.0
        for g in gold:
            best = max(range(len(remaining)), key=lambda i: value_score(g, remaining[i]), default=None)
            if best is None:
                break
            total += value_score(g, remaining.pop(best))
        return 0.75 * total / len(gold) if gold else 1.0
    if isinstance(gold, dict) and isinstance(pred, dict):
        keys = set(gold) | set(pred)
        if not keys:
            return 1.0
        return sum(value_score(gold[k], pred[k]) for k in keys if k in gold and k in pred) / len(keys)
    if isinstance(gold, str) and not isinstance(pred, str):
        return value_score(gold, json.dumps(pred, ensure_ascii=False))
    return 0.0


def args_score(gold: dict, pred: dict) -> float:
    keys = set(gold) | set(pred)
    if not keys:
        return 1.0
    return sum(value_score(gold[k], pred[k]) for k in keys if k in gold and k in pred) / len(keys)


def call_pair_score(gold: dict, pred: dict) -> float:
    if gold["name"] != pred["name"]:
        return 0.0
    return 0.2 + 0.8 * args_score(gold["arguments"], pred["arguments"])


def call_set_score(gold_calls: list, pred_calls: list) -> tuple[float, bool]:
    """Best one-to-one assignment; extra or missing calls count as zero."""
    if not gold_calls and not pred_calls:
        return 1.0, True
    if not gold_calls or not pred_calls:
        return 0.0, False
    n = max(len(gold_calls), len(pred_calls))
    matrix = [[call_pair_score(g, p) for p in pred_calls] for g in gold_calls]
    if len(gold_calls) <= 6 and len(pred_calls) <= 6:
        best = 0.0
        if len(gold_calls) <= len(pred_calls):
            for perm in itertools.permutations(range(len(pred_calls)), len(gold_calls)):
                best = max(best, sum(matrix[i][j] for i, j in enumerate(perm)))
        else:
            for perm in itertools.permutations(range(len(gold_calls)), len(pred_calls)):
                best = max(best, sum(matrix[i][j] for j, i in enumerate(perm)))
    else:
        best, used = 0.0, set()
        for i in range(len(gold_calls)):
            options = [(matrix[i][j], j) for j in range(len(pred_calls)) if j not in used]
            if options:
                score, j = max(options)
                best += score
                used.add(j)
    exact = len(gold_calls) == len(pred_calls) and abs(best - len(gold_calls)) < 1e-9
    return best / n, exact


# ---------------------------------------------------------------- text checks
def _mentions(text: str, terms) -> bool:
    lowered = text.casefold()
    return any(term and term.casefold() in lowered for term in terms)


def _plain(text: str) -> str:
    return text.replace("\u2019", "'").replace("\u2018", "'")


def text_content_score(gold: dict, parsed: Parsed) -> float:
    kind, text = gold["kind"], _plain(parsed.text)
    fields, literals = gold.get("fields") or [], gold.get("literals") or []
    asks = bool(ASK_CUES.search(text))
    refuses = bool(REFUSE_CUES.search(text))
    if kind == "ask":
        if fields:
            return 1.0 if _mentions(text, fields) else (0.4 if asks else 0.1)
        return 1.0 if asks else 0.3
    if kind == "invalid":
        field_hit = _mentions(text, fields) if fields else bool(INVALID_CUES.search(text))
        literal_hit = _mentions(text, literals) if literals else bool(INVALID_CUES.search(text))
        return 0.5 * field_hit + 0.5 * literal_hit
    if kind == "refuse":
        if asks and not refuses:
            return 0.2
        return 1.0 if refuses else 0.5
    if kind == "confirm":
        literal_hit = _mentions(text, literals) if literals else True
        return 0.5 * asks + 0.5 * literal_hit
    return 0.0


# ---------------------------------------------------------------- scoring
def _gold(raw) -> dict:
    return json.loads(raw) if isinstance(raw, str) else raw


def score_one(completion: str, gold: dict, completion_len: int | None = None,
              max_len: int | None = None) -> dict:
    """All reward components for one completion (useful for logging and tests)."""
    gold = _gold(gold)
    parsed = parse_completion(completion, gold["channel"], gold.get("tool_names") or ())
    kind, pred_kind = gold["kind"], parsed.kind
    truncated = bool(max_len and completion_len is not None and completion_len >= max_len)

    # format: well-formed in the channel the gold uses
    fmt = 1.0
    if not parsed.valid or not parsed.names_ok or parsed.trailing or truncated:
        fmt = -1.0
    elif gold["channel"] == "text" and kind in TEXT_KINDS and gold.get("bracket_text") and parsed.channel != "text":
        fmt = -0.5                    # text-contract message must be ['...']

    # action type
    if kind in CALL_KINDS:
        action = 1.0 if pred_kind == kind else 0.0
    else:
        action = 1.0 if pred_kind == "text" and parsed.text.strip() else 0.0

    # content
    if kind in CALL_KINDS:
        set_score, exact = call_set_score(gold["calls"], parsed.calls) if pred_kind != "text" else (0.0, False)
        content = 0.7 * set_score + 0.3 * exact
    else:
        content = text_content_score(gold, parsed) if pred_kind == "text" else 0.0
        exact = False

    # behaviour penalties
    penalty = 0.0
    text = _plain(parsed.text)
    if pred_kind == "text":
        asks, refuses = bool(ASK_CUES.search(text)), bool(REFUSE_CUES.search(text))
        if kind in CALL_KINDS | {"ask", "confirm"} and refuses and not asks:
            penalty -= 0.5            # over-refusing
        if kind in CALL_KINDS | {"refuse"} and asks and not refuses:
            penalty -= 0.3            # over-asking
        if len(text) > MAX_TEXT_CHARS:
            penalty -= 0.2            # "Keep replies brief"
        if not text.strip():
            penalty -= 0.5
    elif kind in TEXT_KINDS:
        penalty -= 0.5                # called a tool instead of asking/refusing
    if kind == "call" and pred_kind == "escalate":
        penalty -= 0.3                # needless cloud escalation
    return {"format": fmt, "action": action, "content": content, "penalty": penalty,
            "exact": float(bool(exact)), "pred_kind": pred_kind}


def _lengths(kwargs, n):
    ids = kwargs.get("completion_ids")
    return [len(x) for x in ids] if ids is not None else [None] * n


def _scores(completions, kwargs):
    texts = [c if isinstance(c, str) else c[-1]["content"] for c in completions]
    lengths = _lengths(kwargs, len(texts))
    max_len = kwargs.get("max_completion_length") or MAX_COMPLETION_TOKENS
    return [score_one(t, g, n, max_len) for t, g, n in zip(texts, kwargs["gold"], lengths)]


def format_reward(prompts, completions, **kwargs):
    return [s["format"] for s in _scores(completions, kwargs)]


def action_reward(prompts, completions, **kwargs):
    return [s["action"] for s in _scores(completions, kwargs)]


def content_reward(prompts, completions, **kwargs):
    return [s["content"] for s in _scores(completions, kwargs)]


def penalty_reward(prompts, completions, **kwargs):
    return [s["penalty"] for s in _scores(completions, kwargs)]


REWARD_FUNCS = (format_reward, action_reward, content_reward, penalty_reward)
REWARD_WEIGHTS = (0.25, 1.0, 1.0, 1.0)
