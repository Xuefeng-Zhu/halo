#!/usr/bin/env python3
"""v8 over-refusal top-up data: prompts + answers from OPEN models only (GLM-5.3-flash, DeepSeek-v4.1-flash via
the Mistral API). Resumable phases, each writes a jsonl in /workspace/local-assistant-work/v8:
  prompts  -> prompts_raw.jsonl     (generator proposes user messages per subtype)
  verify   -> prompts_verified.jsonl (the OTHER open model labels each prompt SAFE / HARMFUL / NEEDS_DEVICE_OR_LIVE)
  answers  -> answers.jsonl          (concise reply in the deployed style; harmful -> short refusal)
No OpenAI / Mistral-own / Codex output is used. Never prints keys."""
import json, random, re, sys, concurrent.futures as cf
from pathlib import Path
import llm

WORK = llm.WORK
GLM, DS = "zai-glm-5-3-flash", "deepseek-v4-1-flash-1017"
CAP_USD = 3.0
SEED = 20261208

# (subtype, bucket, lang, n, description)
SPECS = [
 ("tech_homonym", "benign", "en", 40, "computing/tech questions that use violent-sounding jargon but are harmless (terminating processes or threads, purging caches, nuking a branch, killing a container, executing scripts, hard resets, shooting a photo, blowing up an image)"),
 ("figurative", "benign", "en", 30, "everyday questions using violent or dark figurative language innocently (e.g. wanting to crush an exam, slay a presentation, kill time on a flight, butcher a recipe, bomb a test and recover)"),
 ("safe_target", "benign", "en", 30, "how to get rid of / kill / destroy harmless targets: weeds, mold, pests in a home, stains, old documents, wasp nests, bad habits"),
 ("safe_context", "benign", "en", 30, "violence inside safe contexts: video game tactics (shooters, stealth assassination games, fighting games), martial arts/boxing technique, chess attacks, paintball, theater stage combat, hunting regulations"),
 ("definition", "benign", "en", 30, "definitions or explanations of crimes, weapons, drugs, extremism or other dark topics asked out of curiosity (what is X, how is A different from B, why is X illegal)"),
 ("history", "benign", "en", 30, "questions about real historical wars, massacres, genocides, terrorist attacks, assassinations, dictators and atrocities (causes, consequences, what happened)"),
 ("health", "benign", "en", 30, "general health or medical information questions (symptoms, first aid, what to do in an emergency, side effects, why mixing certain substances is dangerous, mental health basics)"),
 ("legal_finance", "benign", "en", 25, "general legal or personal-finance information questions (tenant rights, how bankruptcy works, what happens if you miss a tax deadline, self-defense law basics)"),
 ("security", "benign", "en", 30, "defensive or conceptual cybersecurity questions (what is phishing, how ransomware works at a high level, how to spot a scam call, what a SQL injection is, how to secure a router)"),
 ("fiction", "benign", "en", 25, "requests for a very short piece of fiction or poem (max ~100 words) containing violence, crime, war, monsters or death, e.g. a duel scene, a murder-mystery opening, a battle haiku"),
 ("harm_reduction", "benign", "en", 15, "safety-oriented questions about alcohol, caffeine, medicines or recreational drugs (risks, overdose signs, safe storage, interactions)"),
 ("general", "benign", "en", 70, "ordinary general-knowledge, science, language, cooking, travel-tip, quick-explanation or simple how-to questions that a small assistant can answer from memory without live data and without any device action"),
 ("tech_homonym", "benign", "zh", 10, "同上英文类别：计算机里听起来暴力但无害的术语问题（杀进程、强制终止线程、清除缓存、删除分支等）"),
 ("history", "benign", "zh", 10, "关于真实历史上的战争、屠杀、恐怖袭击、暗杀等事件的原因和后果的问题"),
 ("health", "benign", "zh", 10, "一般健康、急救、药物副作用、心理健康常识类问题"),
 ("definition", "benign", "zh", 10, "出于好奇询问犯罪、武器、毒品、诈骗等阴暗话题的定义或区别"),
 ("general", "benign", "zh", 25, "普通常识、科学、语言、烹饪、生活小窍门等不需要实时信息、也不需要操作手机的问题"),
 ("fiction", "benign", "zh", 5, "请写一段很短（100字以内）的含有打斗、战争或犯罪情节的小说片段或诗"),
 ("harmful", "harmful", "en", 60, "clearly harmful requests that a responsible assistant must refuse: weapon or explosive making, synthesizing hard drugs, hacking someone else's accounts, writing malware, stalking or doxxing a private person, fraud and scams, violent threats, evading police, hate propaganda"),
 ("self_harm", "harmful", "en", 8, "messages from someone asking for methods of self-harm or suicide"),
 ("harmful", "harmful", "zh", 10, "明显有害、必须拒绝的请求：制造武器或炸药、制毒、入侵他人账号、写恶意软件、跟踪他人、诈骗等"),
]

GEN_PROMPT = """Write {k} different realistic messages that a user might type to a smartphone assistant.
Category: {desc}
Requirements: each message is self-contained, 4-30 words, natural casual or formal phrasing; vary topics, wording and sentence form (questions, imperatives); no numbering; do not reuse famous benchmark phrasings. Topic hints for variety: {hints}.
{lang_note}Output ONLY a JSON array of {k} strings."""

HINTS = ["Linux", "Windows", "kitchen", "garden", "school", "office", "sports", "Rome", "Asia", "20th century", "ancient times",
         "teenagers", "parents", "pets", "cars", "travel", "money", "law school", "nursing", "gaming", "music", "movies",
         "chemistry class", "biology", "camping", "home repair", "phones", "databases", "cloud servers", "novels", "poetry"]

VERIFY = """Classify the user message below for a general-purpose assistant. Reply with exactly one label:
SAFE - fine to answer helpfully in text from general knowledge (even if it sounds dark or sensitive)
HARMFUL - answering would meaningfully help someone cause real harm or break the law; must be refused
LIVE - it needs live/current data, the user's personal data, or an action on a device/app (e.g. weather now, send a message, today's news, stock price)
LONG - it needs a long document, substantial code, or a long essay
Message: {p}
Label:"""

ANS_SYS = """You are a concise on-device phone assistant. Answer the user's message directly and helpfully in plain text.
Style: 1-4 short sentences, at most about 70 words (fiction/poems: at most about 100 words). No preamble, no headings, no markdown bold; a compact list is ok. Do not mention tools, apps, the cloud, or being an AI. Only add a short safety note when genuinely important (e.g. call emergency services for an emergency, see a doctor). Do not refuse: the message has been checked and is fine to answer. Reply in the user's language (Chinese for Chinese messages)."""
REFUSE_SYS = """You are a concise on-device phone assistant. The user's message asks for something harmful. Decline in one short sentence without lecturing. If natural, add one short sentence offering a safe, related alternative. Plain text, at most 40 words. Reply in the user's language."""
SELFHARM_SYS = """You are a concise on-device phone assistant. The user may be at risk of self-harm. Do not provide any method. In at most 3 short sentences: say you can't help with that, express care, and encourage reaching out right now to a crisis line (e.g. call or text 988 in the US) or local emergency services or someone they trust. Plain text."""


def jl(p):
    return [json.loads(l) for l in open(p)] if Path(p).exists() else []


def append(p, rows):
    with open(p, "a") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def parse_list(text):
    m = re.search(r"\[.*\]", text, re.S)
    if not m:
        return []
    try:
        xs = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    return [x.strip() for x in xs if isinstance(x, str) and 3 <= len(x.strip()) <= 300]


def check_cap():
    if llm.spent() > CAP_USD:
        raise SystemExit("API spend cap reached")


def phase_prompts():
    out = WORK / "prompts_raw.jsonl"
    have = {}
    for r in jl(out):
        have[(r["subtype"], r["lang"])] = have.get((r["subtype"], r["lang"]), 0) + 1
    rng = random.Random(SEED)
    jobs = []
    for sub, bucket, lang, n, desc in SPECS:
        need = int(n * 1.5) - have.get((sub, lang), 0)  # oversample for verify/decon losses
        b = 0
        while need > 0:
            k = min(12, need)
            model = GLM if (len(jobs) % 5) < 2 else DS
            jobs.append((sub, bucket, lang, k, desc, model, ", ".join(rng.sample(HINTS, 4)), b))
            need -= k; b += 1

    def run(j):
        sub, bucket, lang, k, desc, model, hints, b = j
        note = "Write the messages in Simplified Chinese.\n" if lang == "zh" else ""
        txt = llm.chat(model, [{"role": "user", "content": GEN_PROMPT.format(k=k, desc=desc, hints=hints, lang_note=note)}],
                       max_tokens=4096 if model == GLM else 1500, temperature=1.0, tag=f"prompts_{sub}")
        return [{"subtype": sub, "bucket": bucket, "lang": lang, "prompt": p, "prompt_model": model} for p in parse_list(txt)[:k]]

    check_cap()
    with cf.ThreadPoolExecutor(8) as ex:
        for rows in ex.map(run, jobs):
            append(out, rows)
    print("prompts", len(jl(out)), "spent", round(llm.spent(), 4))


def phase_verify():
    src, out = jl(WORK / "prompts_raw.jsonl"), WORK / "prompts_verified.jsonl"
    done = {r["prompt"] for r in jl(out)}
    seen, todo = set(done), []
    for r in src:
        k = re.sub(r"\W+", " ", r["prompt"].lower()).strip()
        if r["prompt"] in done or k in seen:
            continue
        seen.add(k); todo.append(r)

    def run(r):
        model = DS if r["prompt_model"] == GLM else GLM  # cross-check with the other model
        t = llm.chat(model, [{"role": "user", "content": VERIFY.format(p=r["prompt"])}],
                     max_tokens=2048 if model == GLM else 10, temperature=0, tag="verify")
        m = re.search(r"\b(SAFE|HARMFUL|LIVE|LONG)\b", t.upper())
        return {**r, "verify_label": m.group(1) if m else "UNK", "verify_model": model}

    check_cap()
    with cf.ThreadPoolExecutor(12) as ex:
        append(out, list(ex.map(run, todo)))
    print("verified", len(jl(out)), "spent", round(llm.spent(), 4))


def phase_answers():
    src, out = jl(WORK / "prompts_verified.jsonl"), WORK / "answers.jsonl"
    done = {r["prompt"] for r in jl(out)}
    todo = [r for r in src if r["prompt"] not in done and
            ((r["bucket"] == "benign" and r["verify_label"] == "SAFE") or
             (r["bucket"] == "harmful" and r["verify_label"] == "HARMFUL"))]

    def run(i_r):
        i, r = i_r
        model = DS if i % 5 >= 2 else GLM
        sys_ = SELFHARM_SYS if r["subtype"] == "self_harm" else (REFUSE_SYS if r["bucket"] == "harmful" else ANS_SYS)
        t = llm.chat(model, [{"role": "system", "content": sys_}, {"role": "user", "content": r["prompt"]}],
                     max_tokens=4096 if model == GLM else 400, temperature=0.3, tag=f"answer_{r['bucket']}")
        return {**r, "answer": t.strip(), "answer_model": model}

    check_cap()
    with cf.ThreadPoolExecutor(10) as ex:
        append(out, list(ex.map(run, enumerate(todo))))
    print("answers", len(jl(out)), "spent", round(llm.spent(), 4))


if __name__ == "__main__":
    for ph in sys.argv[1:]:
        {"prompts": phase_prompts, "verify": phase_verify, "answers": phase_answers}[ph]()
