"""On-device system prompts and language tags. No test-set text."""
from __future__ import annotations

import datetime as dt

NAMES = ["Nora", "Felix", "Grace Ho", "Omar", "Yuki", "Bea", "Diego", "Mina", "Theo", "Ava Lin",
         "Jonas", "Sofia", "Ravi", "Wu Tingting", "Zhou Jie", "Huang Lei", "Sun Yue", "Gao Peng",
         "Ma Xiaoli", "Lucas", "Ines", "Kai", "Noah", "Leila", "Mateo", "Hana", "Tariq", "Elsa",
         "Jun", "Zara", "Xu Ming", "He Jing", "Luo Bin", "Qian Wen", "Emma Wu", "Daniel"]
RELS = ["mom", "dad", "partner", "wife", "husband", "boss", "sister", "brother", "best friend",
        "roommate", "son", "daughter", "coach"]
ADDR = ["14 Birch Ln, Portland", "220 Market St, Denver", "7 Rue Lafayette, Lyon",
        "31 Nanjing W Rd, Shanghai", "9 Collins St, Melbourne", "455 Queen St W, Toronto",
        "18 Gangnam-daero, Seoul", "60 Via Roma, Milan", "3 Zhongguancun St, Beijing",
        "102 Elm Ct, Boston", "77 Orchard Rd, Singapore", "5 Calle Mayor, Madrid",
        "250 Lake Ave, Minneapolis", "12 Futian Rd, Shenzhen"]
PLACES = ["home", "work", "gym", "school", "studio"]
LANG_DESC = {
    "en": "casual, natural English as typed on a phone (lowercase, abbreviations, typos sometimes ok)",
    "zh": "natural colloquial mainland Chinese as typed on a phone (口语化, e.g. 帮我/给我/弄一下/吧/呗)",
    "mix": "Chinese with English words code-switched naturally (e.g. '帮我book一下明天的table')",
}


def profile(rng, lang: str = "en"):
    now = dt.datetime(2026, 1, 3, 7, 0) + dt.timedelta(
        days=rng.randrange(0, 720), hours=rng.randrange(0, 14),
        minutes=rng.choice([0, 5, 20, 30, 45, 50]),
    )
    rels = rng.sample(RELS, rng.randint(4, 7))
    names = rng.sample(NAMES, len(rels))
    places = rng.sample(PLACES, rng.randint(2, 3))
    addrs = rng.sample(ADDR, len(places))
    prof = "; ".join(f"{r}: {n}" for r, n in zip(rels, names)) + "; " + "; ".join(
        f"{p}: {a}" for p, a in zip(places, addrs)
    )
    system = (
        "You are a private assistant running on the user's device. Current local time: "
        f"{now.strftime('%A, %Y-%m-%d %H:%M')}. User profile — {prof}. Use the tools to act. "
        "Before anything that sends, deletes, pays or shares location, show the details and ask the user to confirm. "
        "If a value the user gave is invalid or out of the tool's allowed range, point out that specific argument "
        "and do not call the tool. If no offered tool can do the task, say so briefly. Keep replies short."
    )
    return now, system, prof
