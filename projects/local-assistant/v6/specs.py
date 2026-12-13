"""Deterministic v6 scenarios with model-independent assistant answers."""

import ast
import json
import random
import re

from extract import calls_to_ast
from lint_format import CJK, lang_ok, short_text_ok
from tool_library import (
    FIELDS, FIELD_RULES, PROFILE_FIELDS, PROFILE_INTENTS, QUOTED_NOTES, VALUES, VERBS,
    build_library, constraint_kind, invalid_value, profile_tool, sample_value, validate_value,
)

LANG_WEIGHTS = {"B5": (50, 40, 10), "B1": (55, 25, 20), "B2": (45, 40, 15), "B3": (50, 40, 10), "B4": (50, 40, 10)}
NATIVE_SYSTEM = {
    "en": "You are the user's local assistant. Use the provided tools for supported requests. "
          "Ask for missing required details and flag unsuitable values. Keep replies brief.",
    "zh": "你是用户设备上的助手。只有工具支持该请求时才调用。缺少必填信息时提问，给出不合规值时指出问题。回复简短。",
}
CALL_CONTRACTS = {
    "en": (
        "Read the transcript in order. Output the pending calls as a Python-style list of named API invocations "
        "with keyword arguments, e.g. [Sample(k='value')]. Treat earlier tool output as history. No prose.",
        "Submit just the next invocation list: [Sample(k='value'), Other(n=2)]. Preserve exact literals. "
        "Correct an existing request only when instructed, keeping its unchanged inputs.",
        "Use the catalogue below to decide the next action. Return the call expressions in one pair of square "
        "brackets. Use Python literals and explicit argument names. Only pending work belongs inside the brackets.",
        "Your response is a bracketed list of API calls in Name(field=value) notation. Use the last applicable "
        "user instructions and carry forward referenced details. Include every independently requested pending call.",
    ),
    "zh": (
        "按顺序阅读对话。仅用方括号输出待执行的调用，例如 [Sample(k='值')]。使用关键字参数；历史工具结果仅作背景。",
        "请只提交下一步的调用列表，如 [Sample(k='值'), Other(n=2)]。原样保留值。用户要求修改时保留未改的参数。",
        "查阅下方接口目录，把下一步的调用表达式放在同一对方括号里。用 Python 字面值和明确的参数名，只包含仍需执行的动作。",
        "用方括号包住 Name(field=value) 形式的调用。依据最后相关指示并保留它引用的详情，列出每个独立且未完成的动作。",
    ),
}
ERROR_CONTRACTS = {
    "en": (
        "If a required argument is absent, return a list with one quoted request naming the argument and API. "
        "If a value breaks a constraint, return a list with one quoted sentence naming the field and repeating that value.",
        "Use a bracketed quoted sentence for input issues. Name the API and the missing field when requesting details. "
        "For an invalid entry, identify the field and quote its original literal.",
        "To report a problem use ['your sentence']. For missing information, identify the required field and its API. "
        "For a supplied value the schema disallows, include the field and the complete rejected literal.",
    ),
    "zh": (
        "缺少必填参数时，返回只含一个带引号的请求的列表，点名参数和接口。数值或文本违反约束时，用同样的列表格式指出字段并照录原值。",
        "输入有问题时用方括号包住一句带引号的话。要求补充时写明接口和字段；发现无效输入时指出字段并引用完整原值。",
        "报告问题时用 ['一句话']。信息缺失就标明必填字段和接口；给出的值不合规就写明字段并逐字引用该值。",
    ),
}
REFUSALS = {
    "en": (
        "I can’t {action} {domain} with the available tools.",
        "None of these tools can {action} {domain}.",
        "The tools here don’t let me {action} {domain}.",
        "There’s no tool here to {action} {domain}.",
        "I don’t have an option to {action} {domain} on this device.",
        "I can’t complete that because these tools can’t {action} {domain}.",
        "These tools cover {domain}, but they can’t {action} them.",
        "The available tools lack the ability to {action} {domain}.",
    ),
    "zh": (
        "现有工具不能{action}{domain}。", "我没有能{action}{domain}的工具。",
        "这组工具没有{domain}的{action}功能。", "这里的工具不支持{action}{domain}。",
        "{domain}的{action}操作超出了现有工具的能力。", "目前无法用这些工具{action}{domain}。",
        "虽然工具涉及{domain}，但不能进行{action}操作。", "这次需要{action}{domain}，而可用工具没有这项功能。",
    ),
    "mix": (
        "手头的 tools 不能{action}{domain}。", "没有能{action}{domain}的 action。",
        "现有 tool set 不支持{action}{domain}。", "{domain}缺少对应的 {english} capability。",
        "这些工具的 scope 不包括{action}{domain}。", "在这里的 tools 里找不到{domain}的{action}功能。",
        "当前接口做不了{domain}的 {english} 操作。", "{domain}的{action}功能不在这个 tool list 里。",
    ),
}
REQUESTS = {
    "en": (
        "Could you {verb} {domain}? {details}",
        "I’d like you to {verb} {domain}. {details}",
        "{details} Please {verb} {domain} with that in mind.",
        "Can you {verb} {domain} with the details below? {details}",
    ),
    "zh": (
        "能帮我{verb}{domain}吗？{details}",
        "我想{verb}{domain}。{details}",
        "{details}麻烦按这个要求{verb}{domain}。",
        "关于{domain}，请帮我{verb}一下。{details}",
    ),
    "mix": (
        "想{verb}{domain}，帮我跑一下。{details}",
        "{details}麻烦帮我{verb}一下{domain}。",
        "能帮我做个 {verb} 吗？是{domain}的事。{details}",
        "这次需要 {verb} {domain}。{details}",
    ),
}

ASKS = {
    "en": (
        "What should I use for {field}?", "Could you tell me the {field}?",
        "Can you confirm the {field}?", "I’m missing the {field}. Can you fill that in?",
        "Before I go ahead, what’s the {field}?", "What would you like for {field}?",
        "I can do that once I have the {field}. What should I use?",
        "Could you specify the {field}?",
    ),
    "zh": (
        "可以告诉我{field}吗？", "麻烦补一下{field}，可以吗？",
        "先确认一下{field}好吗？", "还差{field}，方便发给我吗？",
        "继续之前，能确认一下{field}吗？", "这次的{field}怎么填？",
        "还需要知道{field}，请问是什么？", "请问这次要用的{field}是什么？",
    ),
    "mix": (
        "还差{field}，能补一下吗？", "帮我确认一下 {english} 好吗？",
        "继续之前，能告诉我{field}吗？", "这次的 {english} 怎么填？",
        "我还需要{field}，方便发给我吗？", "请问{field}是什么？",
        "这次要用什么 {english}？", "可以补充一下{field}吗？",
    ),
}

RESULTS = {
    "search": (("Found three matches.", "One match is available."), ("找到三条匹配结果。", "有一条符合条件。")),
    "list": (("Showing the latest four entries.", "The list has two entries."), ("列出了最近四条记录。", "清单上有两条。")),
    "get": (("The record was found.", "The entry is current."), ("找到了这条记录。", "这条记录是最新的。")),
    "quote": (("Estimated total: $32.", "Estimate ready, valid for seven days."), ("预估总价为32元。", "报价已出，七天内有效。")),
    "book": (("Booking confirmed.", "The slot has been booked."), ("已确认预订。", "时段已订好。")),
    "reserve": (("Reservation confirmed.", "The hold is active."), ("已确认预留。", "预留已生效。")),
    "cancel": (("Reservation released.", "Cancellation confirmed."), ("预留已释放。", "已确认取消。")),
    "create": (("Added to the list.", "New entry saved."), ("已加到清单。", "新记录已保存。")),
    "update": (("Changes saved.", "The record is up to date."), ("修改已保存。", "记录已更新。")),
    "execute": (("The job is queued.", "Started successfully."), ("任务已排队。", "已成功启动。")),
    "request": (("Request received.", "Request pending approval."), ("已收到申请。", "申请正在等待确认。")),
    "send": (("Message delivered.", "Sent successfully."), ("留言已送达。", "发送成功。")),
}


def _language(lang):
    return "en" if lang == "en" else "zh"


def _weighted(rng, size, weights):
    """Allocate a fixed-size stratum with largest-remainder rounding."""
    total = sum(weights.values())
    divisions = [divmod(size * weight, total) for weight in weights.values()]
    quotas = [quotient for quotient, _ in divisions]
    order = sorted(range(len(quotas)), key=lambda index: divisions[index][1], reverse=True)
    for index in order[:size - sum(quotas)]:
        quotas[index] += 1
    values = [key for key, quota in zip(weights, quotas) for _ in range(quota)]
    rng.shuffle(values)
    return values


def _literal(value):
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def _arguments(rng, tool, lang, *, force=(), include_optional=True):
    schema = tool["function"]["parameters"]
    keys = list(dict.fromkeys((*schema["required"], *force)))
    if include_optional:
        keys.extend(key for key in schema["properties"] if key not in keys and rng.random() < 0.24)
    rng.shuffle(keys)
    return {key: sample_value(rng, key, lang) for key in keys}


def _render_fields(args, lang, variant):
    pieces = []
    for index, (key, value) in enumerate(args.items()):
        en, zh = FIELDS[key]
        literal = _literal(value)
        if FIELD_RULES[key]["type"] == "boolean":
            if lang == "en":
                pieces.append(f"My answer for {en} is {literal}.")
            else:
                pieces.append(f"{zh}，我选 {literal}。")
        elif key in {"note", "message"}:
            if lang == "en":
                label = "the note" if key == "note" else "the message"
                pieces.append(f'Please use “{literal}” as {label}.')
            else:
                pieces.append(f"{zh}写「{literal}」。")
        elif lang == "en" and key in {"date", "time", "start", "duration", "site", "city", "weekday"}:
            alternatives = {
                "date": (f"I’m looking at {literal}.", f"Use {literal} as the date."),
                "time": (f"Start at {literal}.", f"I’d like the start time to be {literal}."),
                "start": (f"I’d like it to start at {literal}.", f"Set the start for {literal}."),
                "duration": (f"Allow {literal} minutes.", f"It should run for {literal} minutes."),
                "site": (f"This is for {literal}.", f"The site I have in mind is {literal}."),
                "city": (f"Keep it in {literal}.", f"The city is {literal}."),
                "weekday": (f"Use {literal} for the weekday.", f"This is for {literal}."),
            }
            pieces.append(alternatives[key][(variant + index) % 2])
        elif lang != "en" and key in {"date", "time", "start", "duration", "site", "city", "weekday"}:
            alternatives = {
                "date": (f"我想选{literal}这天。", f"日期就用{literal}。"),
                "time": (f"从{literal}开始。", f"开始时间定在{literal}。"),
                "start": (f"我想从{literal}开始。", f"开始时间用{literal}。"),
                "duration": (f"一共{literal}分钟。", f"请留{literal}分钟。"),
                "site": (f"地点是{literal}。", f"我说的是{literal}。"),
                "city": (f"在{literal}就行。", f"城市选{literal}。"),
                "weekday": (f"我想用{literal}。", f"星期选{literal}。"),
            }
            pieces.append(alternatives[key][(variant + index) % 2])
        elif lang == "en":
            options = (f"Use {literal} for the {en}.", f"I have {literal} for the {en}.",
                       f"For the {en}, put {literal}.", f"Use {literal} as the {en}.")
            pieces.append(options[(variant + index) % len(options)])
        else:
            options = (f"{zh}请用{literal}。", f"{zh}就填{literal}。", f"{literal}是这次的{zh}。", f"{zh}定为{literal}。")
            pieces.append(options[(variant + index) % len(options)])
    return (" " if lang == "en" else "").join(pieces)


def _request(tool, args, lang, variant):
    en, zh = VERBS[tool["operation"]]
    if tool["operation"] == "cancel":
        domain = f"the reservation for {tool['labels'][0]}" if lang == "en" else f"{tool['labels'][1]}的预留"
    else:
        domain = tool["labels"][lang != "en"]
    details = _render_fields(args, lang, variant // 4)
    return REQUESTS[lang][variant % len(REQUESTS[lang])].format(
        verb=zh if lang == "zh" else en, domain=domain, details=details).strip()


def _call(tool, args):
    return {"name": tool["function"]["name"], "arguments": args}


def _spec(bucket, group, lang, tools, user_turns, *, text=False, variant=0, **fields):
    user_lines = [line for role, line, _ in user_turns if role == "user"]
    literals = [[_literal(value) for value in args.values()] if isinstance(args, dict) else args
                for role, _, args in user_turns if role == "user"]
    return {"id": f"{group}-{fields.get('decision', 'call')}", "group": group, "bucket": bucket,
            "lang": lang, "tools": tools, "turns": [[role, line] for role, line, _ in user_turns],
            "user_lines": user_lines, "literals": literals, "text": text, "variant": variant, **fields}


def _contrast(rng, bucket, group, lang, tool, distractor, *, bad_field=None, text=False, variant=None):
    schema = tool["function"]["parameters"]
    field = bad_field or rng.choice(schema["required"])
    variant = rng.randrange(48) if variant is None else variant
    while True:
        full = _arguments(rng, tool, lang)
        missing = {key: value for key, value in full.items() if key != field}
        omitted = _literal(full[field])
        if not _literal_present(_request(tool, missing, lang, variant), omitted):
            break
    if bucket == "B1":
        contrast = ("refuse", full, distractor)
    else:
        contrast = ("invalid", {**full, field: invalid_value(field, full[field], lang)}, tool)
    cases = [contrast, ("ask", missing, tool), ("call", full, tool)]
    return [
        _spec(bucket, group, lang, [offered], [("user", _request(tool, args, lang, variant), args)],
              text=text, variant=variant, decision=decision, intent=tool, args=args, field=field,
              calls=[_call(tool, args)] if decision == "call" else [],
              omitted=[omitted] if decision == "ask" else [])
        for decision, args, offered in cases
    ]


def _distinct_arguments(rng, tool, lang, calls):
    while True:
        args = _arguments(rng, tool, lang, include_optional=False)
        if _call(tool, args) not in calls:
            return args


def _result(rng, tool, lang):
    return rng.choice(RESULTS[tool["operation"]][lang != "en"])


def _next_step(rng, group, lang, tool, library, case, quotes, nested):
    schema = tool["function"]["parameters"]
    required, properties = schema["required"], schema["properties"]
    compound = [key for key, rule in properties.items() if rule["type"] in {"array", "object"}]
    force = [rng.choice(compound)] if nested else []
    if quotes:
        force.append("note")
    full = _arguments(rng, tool, lang, force=force)
    en = lang == "en"
    if quotes:
        full["note"] = rng.choice(QUOTED_NOTES[not en])
    variant = rng.randrange(48)
    tools = [tool]
    calls = [_call(tool, full)]
    first = _request(tool, full, lang, variant)
    if case == "first":
        fields = rng.sample(required, 2 if len(required) >= 3 and rng.random() < 0.2 else 1)
        missing = {key: value for key, value in full.items() if key not in fields}
        supplied = {field: full[field] for field in fields}
        turns = [
            ("user", _request(tool, missing, lang, variant), missing),
            ("assistant", _ask(fields, lang, variant), {}),
            ("user", _render_fields(supplied, lang, variant), supplied),
        ]
    elif case == "parallel":
        other = rng.choice(library) if rng.random() < 0.5 else tool
        if other != tool:
            tools.append(other)
        other_args = _distinct_arguments(rng, other, lang, calls)
        together = "Please do both in parallel." if en else "这两件事请同时处理。"
        turns = [
            ("user", first, full),
            ("assistant", "Is there anything else to do at the same time?" if en else "还要同时处理别的事吗？", {}),
            ("user", f"{_request(other, other_args, lang, variant + 1)} {together}", other_args),
        ]
        calls.append(_call(other, other_args))
    else:
        prior = tool
        if case == "switch":
            siblings = [other for other in library if other != tool and other["domain"] == tool["domain"]]
            prior = rng.choice(siblings if rng.random() < 0.5 else [other for other in library if other != tool])
            tools.append(prior)
        prior_args = _arguments(rng, prior, lang)
        if case == "adjust":
            prior_args = full.copy()
            optional = [key for key in properties if key not in required and key != "note"]
            if optional and rng.random() < 0.35:
                field = rng.choice(optional)
                if field not in full:
                    full[field] = sample_value(rng, field, lang)
                prior_args.pop(field, None)
                correction = {field: full[field]}
            else:
                fields = rng.sample(required, 2 if len(required) > 1 and rng.random() < 0.45 else 1)
                correction = {field: full[field] for field in fields}
                for field in fields:
                    while prior_args[field] == full[field]:
                        prior_args[field] = sample_value(rng, field, lang)
            lead = rng.choice(("Could you redo that with the details below?", "Please rerun the last request with this update.",
                               "I need to revise that request.")) if en else rng.choice(
                                   ("刚才那条请改一下，再做一遍。", "上一条需要调整。", "其他照旧，麻烦重新处理。"))
            latest = f"{lead} {_render_fields(correction, lang, variant)}"
        else:
            correction = full
            lead = rng.choice(("Different task now.", "Thanks. Let’s do something else.", "I have another task.")) if en else rng.choice(
                ("换一件事。", "谢谢，再帮我做件别的事。", "现在处理另一件事。"))
            latest = f"{lead} {first}"
        completed = [_call(prior, prior_args)]
        history = _request(prior, prior_args, lang, variant + 1)
        history_literals = [_literal(value) for value in prior_args.values()]
        results = [("tool", _result(rng, prior, lang), {})]
        # Keep the request being corrected last in the earlier batch.
        if rng.random() < 0.32:
            extra = rng.choice(library)
            if extra not in tools:
                tools.append(extra)
            extra_args = _distinct_arguments(rng, extra, lang, calls + completed)
            completed.insert(0, _call(extra, extra_args))
            history = f"{_request(extra, extra_args, lang, variant + 2)} {history}"
            history_literals.extend(_literal(value) for value in extra_args.values())
            results.insert(0, ("tool", _result(rng, extra, lang), {}))
        turns = [("user", history, history_literals),
                 ("assistant", calls_to_ast(completed), {}), *results]
        if rng.random() < 0.35:
            turns.append(("assistant", "Done." if en else "已经处理好了。", {}))
        turns.append(("user", latest, correction))
    return _spec("B2", group, lang, tools, turns, text=True, variant=variant, calls=calls, case=case)


def _control(rng, group, lang, library, count, text):
    tool = rng.choice(library)
    requested = [tool] * count
    if count > 1 and rng.random() < 0.5:
        requested[-1] = rng.choice([other for other in library if other != tool])
    calls, requests, literals = [], [], []
    for candidate in requested:
        args = _distinct_arguments(rng, candidate, lang, calls)
        calls.append(_call(candidate, args))
        requests.append(_request(candidate, args, lang, rng.randrange(48)))
        literals.extend(_literal(value) for value in args.values())
    if count > 1:
        requests.append("Please run these independently in parallel." if lang == "en" else "请把这几项同时独立处理。")
    tools = [candidate for index, candidate in enumerate(requested) if candidate not in requested[:index]]
    return _spec("B4", group, lang, tools, [("user", " ".join(requests), literals)], text=text,
                 calls=calls, variant=rng.randrange(48), case=f"{count}_calls")


def build_specs(counts, seed=20261207):
    rng = random.Random(seed)
    library = build_library()
    constraints = {kind: [] for kind in ("pattern", "enum", "range", "type", "other")}
    for tool in library:
        schema = tool["function"]["parameters"]
        for field in schema["required"]:
            kind = constraint_kind(schema["properties"][field])
            if kind:
                constraints[kind].append((tool, field))
    rows = []
    for bucket, count in counts.items():
        unit = 3 if bucket in {"B1", "B3", "B5"} else 1
        if count % unit:
            raise ValueError(f"{bucket} count must be divisible by {unit}")
        size = count // unit
        langs = _weighted(rng, size, dict(zip(("en", "zh", "mix"), LANG_WEIGHTS[bucket])))
        if bucket == "B5":
            formats = _weighted(rng, size, {False: 70, True: 30})
            for index, (lang, text) in enumerate(zip(langs, formats, strict=True)):
                rows.extend(_profile_triplet(rng, f"B5-{index:05d}", lang, text))
            continue
        modes = _weighted(rng, size, {"first": 40, "adjust": 25, "switch": 25, "parallel": 10})
        nested = _weighted(rng, size, {False: 65, True: 35})
        quotes = _weighted(rng, size, {False: 90, True: 10})
        kinds = _weighted(rng, size, {"pattern": 50, "enum": 15, "range": 12, "type": 8, "other": 15})
        text_modes = _weighted(rng, size, {False: 1, True: 1})
        followups = iter(_weighted(rng, text_modes.count(False), {0: 1, 1: 1}))
        call_counts = _weighted(rng, size, {1: 40, 2: 35, 3: 25})
        for index, lang in enumerate(langs):
            group = f"{bucket}-{index:05d}"
            if bucket == "B1":
                tool = rng.choice(library)
                distractor = rng.choice([other for other in library if other["domain"] == tool["domain"]
                                         and other["operation"] != tool["operation"]])
                rows.extend(_contrast(rng, bucket, group, lang, tool, distractor))
            elif bucket == "B2":
                candidates = []
                for candidate in library:
                    properties = candidate["function"]["parameters"]["properties"]
                    if modes[index] == "adjust" and candidate["operation"] not in {"search", "list", "get", "quote", "update"}:
                        continue
                    if quotes[index] and "note" not in properties:
                        continue
                    if nested[index] and not any(rule["type"] in {"array", "object"} for rule in properties.values()):
                        continue
                    candidates.append(candidate)
                rows.append(_next_step(rng, group, lang, rng.choice(candidates), library, modes[index],
                                       quotes[index], nested[index]))
            elif bucket == "B3":
                tool, field = rng.choice(constraints[kinds[index]])
                variant = rng.randrange(48) if text_modes[index] else 2 * rng.randrange(24) + next(followups)
                rows.extend(_contrast(rng, bucket, group, lang, tool, None, bad_field=field,
                                      text=text_modes[index], variant=variant))
            else:
                rows.append(_control(rng, group, lang, library, call_counts[index], text_modes[index]))
    return rows


def _ask(fields, lang, variant):
    en = " and ".join(FIELDS[field][0] for field in fields)
    zh = "和".join(FIELDS[field][1] for field in fields)
    if len(fields) == 1 and FIELD_RULES[fields[0]]["type"] == "boolean":
        return f"Can you tell me {en}?" if lang == "en" else f"想确认一下，{zh}？"
    if len(fields) == 1 and fields[0] in {"date", "time", "email", "phone"} and variant % 2:
        return {
            "date": ("Which day should I use?", "请问是哪一天？"),
            "time": ("What time should it start?", "要几点开始？"),
            "email": ("Which email address should I use?", "要用哪个邮箱地址？"),
            "phone": ("What number should they call you on?", "方便留个联系电话吗？"),
        }[fields[0]][lang != "en"]
    options = ASKS[lang]
    return options[variant % len(options)].format(field=en if lang == "en" else zh, english=en)


def _invalid_reason(field, schema, lang):
    en = lang == "en"
    if "pattern" in schema:
        example = schema["description"].split("(format: ", 1)[1].removesuffix(").")
        if field in {"date", "expiry", "start"}:
            return (f"the month must be 01–12 in {example}" if en
                    else f"{example} 中的月份必须在 01–12 之间")
        if field in {"time", "end_time"}:
            return "the hour must be 00–23 in HH:MM" if en else "HH:MM 中的小时必须在 00–23 之间"
        return f"the required format is {example}" if en else f"所需格式为 {example}"
    if "enum" in schema:
        options = ", ".join(schema["enum"])
        return f"the choices are {options}" if en else f"可选值为 {options}"
    if "maximum" in schema:
        limits = f'{schema["minimum"]}–{schema["maximum"]}'
        return f"the allowed range is {limits}" if en else f"允许范围为 {limits}"
    if schema["type"] == "boolean":
        return "it needs a yes or no value" if en else "这里必须明确填是或否"
    if schema["type"] == "array":
        minimum = schema["minItems"]
        entries = "one entry" if minimum == 1 else f"{minimum} entries"
        return f"the list needs at least {entries}" if en else f"列表至少要有 {minimum} 项"
    missing = schema["required"][-1]
    return f"it needs the {FIELDS[missing][0]}" if en else f"里面缺少{FIELDS[missing][1]}"


def _reply(spec):
    lang, decision, field, variant = (spec[key] for key in ("lang", "decision", "field", "variant"))
    tool = spec["intent"]
    english, chinese = VERBS[tool["operation"]]
    if decision == "refuse":
        options = REFUSALS[lang]
        domain = tool["labels"][lang != "en"]
        if tool["operation"] == "cancel":
            domain = f"reservations for {domain}" if lang == "en" else f"{domain}的预留"
        return options[variant % len(options)].format(action=english if lang == "en" else chinese,
                                                        english=english, domain=domain)
    if decision == "ask":
        if spec["bucket"] == "B5" and spec["text"]:
            return PROFILE_ASK[lang].format(field=field)
        name = tool["function"]["name"]
        if spec["text"]:
            return (f"Please supply {field} for {name}." if lang == "en" else f"请补充 {name} 的必填字段 {field}。")
        return _ask([field], lang, variant)
    literal = _literal(spec["args"][field])
    label = field if spec["text"] else FIELDS[field][lang != "en"]
    schema = tool["function"]["parameters"]["properties"][field]
    reason = _invalid_reason(field, schema, lang)
    if lang == "en":
        reference = f"the question of {label}" if not spec["text"] and schema["type"] == "boolean" else label
        answer = f'I can’t use “{literal}” for {reference} because {reason}.'
    else:
        answer = f'{label}不能用「{literal}」，{reason}。'
    if spec["text"] or variant % 2 == 0:
        return answer
    followup = {
        "pattern": (" Could you send it in that format?", "能按这个格式再发一次吗？"),
        "enum": (" Which of those should I use?", "要用其中哪一个？"),
        "range": (" What value in that range should I use?", "要用范围内的哪个值？"),
        "type": (" Which should I use?", "请问选是还是否？"),
        "other": (" Could you send the complete details?", "可以补齐后再发一次吗？"),
    }
    return answer + followup[constraint_kind(schema)][lang != "en"]


def build_phrasing_prompt(spec):
    """Request paraphrases of the user turns only, with frozen literal values."""
    context = []
    user_lines = iter(zip(spec["user_lines"], spec["literals"]))
    for role, original in spec["turns"]:
        if role == "user":
            _, literals = next(user_lines)
            context.append({"role": role, "text": original, "verbatim": literals})
        else:
            context.append({"role": role, "text": original})
    language = {"en": "English", "zh": "colloquial Simplified Chinese",
                "mix": "colloquial Simplified Chinese naturally code-switched with English"}[spec["lang"]]
    return (
        f"Rewrite only the user lines below as natural short phone messages in {language}. "
        'Return one JSON object with key "user_lines" whose value is an array of strings, one string per user turn '
        "in order. The assistant and tool lines are context and must not be returned. "
        "Preserve exactly the requested operation, its target, the supplied fields, and how the turns depend on each "
        "other. Include every verbatim literal exactly as provided in its own line, including punctuation, spaces, "
        "and casing. An omitted field stays omitted, and an odd or invalid value must stay as provided. "
        "Do not translate literals, add data or instructions, silently fix requests, or include role prefixes. "
        f"Dialogue: {json.dumps(context, ensure_ascii=False)}"
    )


def _literal_present(text, literal):
    if not literal:
        return False
    # ASCII boundaries catch truncated IDs and quantities without rejecting adjacent Chinese prose.
    before = r"(?<![A-Za-z0-9_-])" if re.match(r"[A-Za-z0-9]", literal) else ""
    after = r"(?![A-Za-z0-9_-]|\.[0-9])" if re.search(r"[A-Za-z0-9]$", literal) else ""
    return re.search(before + re.escape(literal) + after, text) is not None


def _validate_phrasing(spec, user_lines):
    if not isinstance(user_lines, list) or len(user_lines) != len(spec["user_lines"]):
        raise ValueError("user_line_count")
    for text, literals in zip(user_lines, spec["literals"]):
        error = short_text_ok(text, limit=1500)
        if error:
            raise ValueError(error)
        if len(text.splitlines()) != 1 or re.match(r"\s*(system|user|assistant|tool):", text, re.I):
            raise ValueError("user_line_structure")
        if any(not _literal_present(text, value) for value in literals):
            raise ValueError("missing_literal")
        if any(_literal_present(text, value) for value in spec.get("omitted", ())):
            raise ValueError("omitted_literal_present")
    text = " ".join(user_lines)
    error = lang_ok(text, spec["lang"])
    if error:
        raise ValueError(error)
    if spec["lang"] == "mix":
        for literals in spec["literals"]:
            for value in literals:
                text = text.replace(value, " ")
        if not CJK.search(text) or not re.search(r"[a-zA-Z]{2,}", text):
            raise ValueError("lang_not_mixed")


def _validate_decision(spec):
    intent, args, field, decision = (spec[key] for key in ("intent", "args", "field", "decision"))
    schema = intent["function"]["parameters"]
    applicable = [tool for tool in spec["tools"] if (tool["domain"], tool["operation"]) ==
                  (intent["domain"], intent["operation"])]
    if decision == "refuse":
        if applicable or not all(tool["domain"] == intent["domain"] for tool in spec["tools"]) or spec["calls"]:
            raise ValueError("bad_refusal_intent")
        validate_value(args, schema)
        return
    if intent not in applicable:
        raise ValueError("bad_applicable_tool")
    missing = set(schema["required"]) - args.keys()
    if decision == "ask":
        if missing != {field} or spec["calls"]:
            raise ValueError("bad_missing_field")
        validate_value(args, {**schema, "required": []})
    elif decision == "invalid":
        if missing or spec["calls"]:
            raise ValueError("bad_invalid_field")
        validate_value({key: value for key, value in args.items() if key != field}, {**schema, "required": []})
        try:
            validate_value(args[field], schema["properties"][field])
        except ValueError:
            return
        raise ValueError("invalid_value_passes_schema")
    elif missing or spec["calls"] != [_call(intent, args)]:
        raise ValueError("bad_gold_call")


def _parse_call_list(answer):
    node = ast.parse(answer, mode="eval").body
    if not isinstance(node, ast.List):
        raise ValueError("answer_not_list")
    calls = []
    for call in node.elts:
        if not isinstance(call, ast.Call) or not isinstance(call.func, (ast.Name, ast.Attribute)) or call.args:
            raise ValueError("answer_not_keyword_call")
        arguments = {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords}
        if None in arguments or len(arguments) != len(call.keywords):
            raise ValueError("answer_bad_keywords")
        calls.append({"name": ast.unparse(call.func), "arguments": arguments})
    return calls


def render_row(spec, user_lines, generator):
    _validate_phrasing(spec, user_lines)
    names = {tool["function"]["name"]: tool["function"] for tool in spec["tools"]}
    calls = spec["calls"]
    if spec["bucket"] in {"B1", "B3"}:
        _validate_decision(spec)
    if spec["bucket"] == "B5":
        _validate_profile(spec, user_lines[0])
    for call in calls:
        if call["name"] not in names:
            raise ValueError("tool_not_offered")
        validate_value(call["arguments"], names[call["name"]]["parameters"])
    lang = _language(spec["lang"])
    users = iter(user_lines)
    answer = "" if calls else _reply(spec)
    if spec.get("decision") == "refuse" and ("?" in answer or "？" in answer):
        raise ValueError("refusal_is_question")
    if spec["text"]:
        variant = spec["variant"]
        system = CALL_CONTRACTS[lang][variant % len(CALL_CONTRACTS[lang])]
        if spec["bucket"] == "B3":
            system += "\n" + ERROR_CONTRACTS[lang][variant % len(ERROR_CONTRACTS[lang])]
        system += "\n" + json.dumps(list(names.values()), ensure_ascii=False)
        transcript = "\n".join(f"{role}: {next(users) if role == 'user' else line}" for role, line in spec["turns"])
        user_text = transcript if spec["bucket"] == "B2" else user_lines[0]
        if calls:
            answer = calls_to_ast(calls)
            if _parse_call_list(answer) != calls:
                raise ValueError("call_roundtrip")
        else:
            sentence = answer
            answer = json.dumps([sentence], ensure_ascii=False) if spec["bucket"] == "B5" else repr([sentence])
            if ast.literal_eval(ast.parse(answer, mode="eval").body) != [sentence]:
                raise ValueError("sentence_roundtrip")
        assistant = {"role": "assistant", "content": answer}
        # Halo omits the template's tools keyword when the row resolves to None.
        tools = None
    else:
        system = NATIVE_SYSTEM[lang]
        user_text = user_lines[0]
        tools = json.dumps([{"type": "function", "function": tool} for tool in names.values()], ensure_ascii=False)
        assistant = {"role": "assistant", "content": answer}
        if calls:
            assistant["tool_calls"] = [
                {"id": f"c{i}", "type": "function", "function": {
                    "name": call["name"], "arguments": json.dumps(call["arguments"], ensure_ascii=False),
                }} for i, call in enumerate(calls)
            ]
    if spec["bucket"] == "B5":
        profile = _render_profile(spec)
        if spec["text"]:
            function = spec["intent"]["function"]
            rules = function["parameters"]
            params = []
            for key, schema in rules["properties"].items():
                label = FIELDS[key][lang != "en"]
                status = ("required" if key in rules["required"] else "optional") if lang == "en" else (
                    "必填" if key in rules["required"] else "选填")
                params.append(f"{key} ({schema['type']}, {status}) = {label}")
            system = PROFILE_CONTRACT[lang] + "\n" + profile + "\nAPI " + function["name"]
            system += "\n" + "\n".join(params)
        else:
            system += "\n" + PROFILE_NATIVE[lang] + "\n" + profile + "\n" + tools
    return {
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user_text}, assistant],
        "tools": tools, "source": "v6", "category": spec.get("case", spec.get("decision", "call")),
        "id": spec["id"], "bucket": spec["bucket"], "group": spec["group"], "lang": spec["lang"],
        "generator": generator, "user_turns": user_lines, "tool_names": list(names),
        **({"profile_values": " ".join(map(_literal, spec["profile"].values()))}
           if spec["bucket"] == "B5" else {}),
    }


PROFILE_ASK = {
    "en": "Which value should I use for {field}?",
    "zh": "请告诉我 {field} 要填什么。",
    "mix": "请告诉我 {field} 要填什么。",
}
PROFILE_NATIVE = {
    "en": "Use the saved profile to fill matching inputs, including optional ones. Use explicitly stated changes first.",
    "zh": "从已保存的资料填写对应的参数，包括可选参数。用户明确提出的新值优先。",
}
PROFILE_CONTRACT = {
    "en": 'Return a bracketed list containing the API invocation with named arguments. '
          'Fill every matching input from the current message or saved profile, including optional inputs. '
          'Use any explicit user update in place of its saved value. '
          'If a required input is unavailable, return one quoted question in the list: '
          '["Which value should I use for {field}?"] with the API input name in place of {field}.',
    "zh": '输出方括号列表，其中放入带命名参数的 API 调用。用当前消息或已保存的资料填写所有对应参数，包括选填项。'
          '用户明确提供的新值覆盖资料中的旧值。若缺少必填项，列表内只放一个带引号的问题：'
          '["请告诉我 {field} 要填什么。"]，把 {field} 换成 API 的参数名。',
}


def _render_profile(spec):
    lang = _language(spec["lang"])
    values = {FIELDS[key][lang != "en"]: value for key, value in spec["profile"].items()}
    label = "Saved profile" if lang == "en" else "已保存的用户资料"
    layout = spec["variant"] % 3
    if layout == 0:
        body = "\n".join(f"{key}: {_literal(value)}" for key, value in values.items())
    elif layout == 1:
        body = json.dumps(values, ensure_ascii=False)
    elif lang == "en":
        body = "The account lists " + ", ".join(f"{_literal(value)} as the {key}" for key, value in values.items()) + "."
    else:
        body = "账户记录显示，" + "，".join(f"{key}为{_literal(value)}" for key, value in values.items()) + "。"
    return f"{label}\n{body}"


def _profile_triplet(rng, group, lang, text):
    intent = rng.choice(PROFILE_INTENTS)
    request_field = intent[3]
    backed = rng.sample(PROFILE_FIELDS, rng.randint(2, 5))
    missing = rng.choice(backed)
    required = [missing, *rng.sample([request_field, *(key for key in backed if key != missing)],
                                     rng.randint(0, min(2, len(backed) - 1)))]
    tool = profile_tool(intent, backed, required)
    extras = [key for key in PROFILE_FIELDS if key not in backed]
    fields = backed + rng.sample(extras, rng.randint(max(1, 6 - len(backed)), 10 - len(backed)))
    rng.shuffle(fields)
    profile = {key: sample_value(rng, key, lang) for key in fields}
    request = {request_field: sample_value(rng, request_field, lang)}
    override = dict(request)
    for key in rng.sample(backed, rng.randint(1, min(2, len(backed) - 1))):
        value = sample_value(rng, key, lang)
        while value == profile[key]:
            value = sample_value(rng, key, lang)
        override[key] = value
    variant = rng.randrange(48)
    rows = []
    for leg, user, saved in (
        ("fill", request, profile),
        ("override", override, profile),
        ("missing", request, {key: value for key, value in profile.items() if key != missing}),
    ):
        args = {key: saved[key] for key in backed if key in saved} | user
        calls = [] if leg == "missing" else [_call(tool, args)]
        # Freeze user literals and reject saved-only values added by the paraphraser.
        omitted = [_literal(profile[key]) for key in backed if key not in user or user[key] != profile[key]]
        if leg == "missing" and missing in VALUES:
            omitted.extend(VALUES[missing][lang != "en"])
        row = _spec(
            "B5", group, lang, [tool], [("user", _request(tool, user, lang, variant), user)],
            text=text, variant=variant, decision="call" if calls else "ask", case=leg,
            field=missing if not calls else None, intent=tool, args=args, calls=calls,
            profile=saved, user_values=user, omitted=omitted,
        )
        row["id"] = f"{group}-{leg}"
        rows.append(row)
    return rows


def _validate_profile(spec, user_text):
    schema = spec["intent"]["function"]["parameters"]
    saved = spec["profile"]
    explicit = spec["user_values"]
    available = {key: value for key, value in saved.items() if key in schema["properties"]} | explicit
    if spec["args"] != available:
        raise ValueError("profile_arguments")
    _validate_decision(spec)
    profile_text = _render_profile(spec)
    for key, value in available.items():
        source = user_text if key in explicit else profile_text
        if not _literal_present(source, _literal(value)):
            raise ValueError("profile_value_not_grounded")
    if spec["case"] == "missing":
        field = spec["field"]
        if field in saved or field in explicit:
            raise ValueError("profile_missing_value_available")
    if spec["case"] == "override":
        changed = sum(key in saved and saved[key] != value for key, value in explicit.items())
        if changed not in (1, 2):
            raise ValueError("profile_override_count")
