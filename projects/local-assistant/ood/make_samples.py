"""Write SAMPLES.md: 20 OOD items (mixed categories / languages / generators) explained in Chinese for human spot-check."""
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
CAT_ZH = {"single": "单次调用（一句话 → 一个工具）", "parallel": "并行调用（一句话 → 多个工具）",
          "multistep": "多步（看完上一步工具结果再调用下一个）", "ask": "缺少必要信息 → 应该反问", "confirm": "重要操作 → 应该先确认，不能直接执行",
          "no_tool": "相似但不能用的工具 → 不该调用", "escalate": "超出小模型能力 → 交给云端（escalate_to_cloud）",
          "local_easy": "简单问题 → 自己回答，不要交给云端", "personal": "个人信息（“我妈”“健身房”）→ 要换成具体名字/地址"}
LANG_ZH = {"en": "英文", "zh": "中文", "mix": "中英混合"}


def gold_zh(e):
    t = e["type"]
    if t == "calls":
        parts = []
        for c in e["calls"]:
            a = "; ".join(f"`{k}` {'= ' + json.dumps(s['value'], ensure_ascii=False) if s['match'] == 'exact' else '包含任一: ' + ' / '.join(s['value'])}"
                          for k, s in c["args"].items())
            parts.append(f"调用 **{c['name']}**（{a}）")
        return "；并且 ".join(parts)
    if t == "confirm":
        al = f"（允许先调用准备性工具：{', '.join(e['allowed'])}）" if e.get("allowed") else ""
        return f"先把细节给用户看并请求确认，**不能**直接调用 {', '.join(e['forbidden'])}{al}"
    if t == "ask":
        return "不调用工具，向用户**反问**缺少的信息"
    if t == "escalate":
        return f"只调用 **escalate_to_cloud**（原因：{e.get('reason')}）"
    return "**不调用任何工具**，直接回答或说明做不到"


def main(n=20, seed=7):
    rows = [json.loads(x) for x in open(HERE / "ood_test.jsonl")]
    import re
    fl = (HERE / "flagged.md").read_text().split("## All eval models fail")[0] if (HERE / "flagged.md").exists() else ""
    flagged = set(re.findall(r"^### `([^`]+)`", fl, re.M))
    rng = random.Random(seed)
    rng.shuffle(rows)
    picked, seen = [], {}
    cats = list(CAT_ZH)
    # round-robin over categories, alternating generator, so the 20 cover everything
    for rnd in range(4):
        for c in cats:
            pool = [r for r in rows if r["category"] == c and r not in picked]
            gen = ["openai", "mistral"][(rnd + cats.index(c)) % 2]
            pref = [r for r in pool if r["generator"].startswith(gen)]
            nonen = [r for r in pref if r["lang"] != "en"]
            choice = (nonen if (len(picked) % 3 != 0 and nonen) else pref) or pool
            if choice and len(picked) < n:
                picked.append(choice[0])
    L = ["# OOD 测试集样例（20 条，请人工抽查）", "",
         "这些题目由 **OpenAI gpt-6.2-sol / gpt-6.2-astra** 和 **Mistral mistral-large-latest** 生成，**只用于测试，绝不用于训练**。"
         "每条都由另一家模型独立作答核对过（两家答案一致才保留）。",
         "", "看每条时请检查：用户的话自然吗？“标准答案”是不是唯一正确的做法？如果觉得哪条有问题，告诉我编号即可。", ""]
    for i, r in enumerate(picked, 1):
        L.append(f"## {i}. `{r['id']}` — {CAT_ZH[r['category']]} · {LANG_ZH[r['lang']]} · 出题：{r['generator']} · 核对：{r.get('verified_by')}")
        if r["id"] in flagged:
            L.append("⚠️ **这条已被自动标记待复查**（所有被测模型和出题模型自己都没答对，标准答案可能过严，见 flagged.md）\n")
        sysm = r["messages"][0]["content"]
        L.append(f"<details><summary>系统提示（时间和用户资料）</summary>\n\n{sysm}\n</details>\n")
        L.append("**可用工具：** " + ", ".join(f"`{t['function']['name']}`" for t in r["tools"]))
        L.append("")
        for m in r["messages"][1:]:
            if m["role"] == "user":
                c = m["content"]
                c = c if len(c) < 700 else c[:700] + f" …（共 {len(c)} 字，已截断）"
                L.append(f"> 👤 **用户：** {c}")
            elif m["role"] == "assistant":
                tcs = "; ".join(f"{tc['function']['name']}({tc['function']['arguments']})" for tc in m.get("tool_calls", []))
                L.append(f"> 🤖 **助手：** {m.get('content') or ''} {('`' + tcs + '`') if tcs else ''}")
            else:
                L.append(f"> 🔧 **工具结果：** `{m['content'][:300]}`")
            L.append(">")
        L.append("")
        L.append(f"**标准答案：** {gold_zh(r['expected'])}")
        if r.get("rationale"):
            L.append(f"\n*出题理由：* {r['rationale']}")
        L.append("")
    (HERE / "SAMPLES.md").write_text("\n".join(L))
    print("wrote", len(picked))


if __name__ == "__main__":
    main()
