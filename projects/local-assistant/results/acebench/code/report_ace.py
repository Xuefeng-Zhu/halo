import json, sys
S = json.load(open("scoreout/scores.json")); K = json.load(open("scoreout/output_kinds.json")); ET = json.load(open("scoreout/error_types.json"))
M = ["base-4b", "sft-v2", "sft-v3", "gpt-6.1-terra", "gpt-6-luna", "mistral-small"]
NAME = {"base-4b": "base-4b (Q4)", "sft-v2": "sft-v2 (Q4)", "sft-v3": "sft-v3 (Q4)", "gpt-6.1-terra": "GPT-6.1 Terra (API)", "gpt-6-luna": "GPT-6 Luna (API)", "mistral-small": "Mistral Small (API)"}
cats = [c for c in S["base-4b"]["zh"] if not c.startswith("_")]
def tbl(lang):
    o = [f"| category (n) | " + " | ".join(NAME[m] for m in M) + " |", "|---|" + "---:|" * len(M)]
    for c in cats:
        n = S["base-4b"][lang][c]["total"]; o.append(f"| {c} ({n}) | " + " | ".join(f"{100*S[m][lang][c]['accuracy']:.1f}" for m in M) + " |")
    for k, lab in [("_normal", "**normal** (mean of 12)"), ("_special", "**special** (mean of 3)"), ("_overall_non_agent", "**overall, non-agent**")]:
        o.append(f"| {lab} | " + " | ".join(f"**{100*S[m][lang][k]:.1f}**" for m in M) + " |")
    return "\n".join(o)
def summ():
    o = ["| model | zh normal | zh special | zh overall | en normal | en special | en overall | zh+en overall |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for m in M:
        z, e = S[m]["zh"], S[m]["en"]
        o.append(f"| {NAME[m]} | {100*z['_normal']:.1f} | {100*z['_special']:.1f} | {100*z['_overall_non_agent']:.1f} | {100*e['_normal']:.1f} | {100*e['_special']:.1f} | {100*e['_overall_non_agent']:.1f} | {100*(z['_overall_non_agent']+e['_overall_non_agent'])/2:.1f} |")
    return "\n".join(o)
def kinds():
    o = ["| model | lang | special_irrelevant: refuse / other | special_incomplete: ask-missing / call / other | special_error_param: flag-incorrect / ask-missing / call / other |", "|---|---|---|---|---|"]
    for m in M:
        for l in ["zh", "en"]:
            r = K[f"{m}/{l}"]
            def g(c, k): return r[c].get(k, 0)
            irr = f"{g('special_irrelevant','refuse_limits')} / {50-g('special_irrelevant','refuse_limits')}"
            inc = f"{g('special_incomplete','ask_missing')} / {g('special_incomplete','call')} / {50-g('special_incomplete','ask_missing')-g('special_incomplete','call')}"
            er = f"{g('special_error_param','flag_incorrect')} / {g('special_error_param','ask_missing')} / {g('special_error_param','call')} / {50-g('special_error_param','flag_incorrect')-g('special_error_param','ask_missing')-g('special_error_param','call')}"
            o.append(f"| {NAME[m]} | {l} | {irr} | {inc} | {er} |")
    return "\n".join(o)
open("scoreout/tables.md", "w").write("## Summary\n\n" + summ() + "\n\n## zh\n\n" + tbl("zh") + "\n\n## en\n\n" + tbl("en") + "\n\n## Special-category output kinds (counts out of 50)\n\n" + kinds() + "\n")
print(summ())
