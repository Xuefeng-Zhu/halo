import json, os, re, sys, collections, glob
RAW, OUT = sys.argv[1], sys.argv[2]
MODELS = ["base-4b", "sft-v2", "sft-v3", "gpt-6.1-terra", "gpt-6-luna", "mistral-small"]
NORMAL = [c for c in json.load(open(OUT+"/scores.json"))["base-4b"]["zh"] if c.startswith("normal")]
def kind(t):
    t = t.strip()
    if "Missing necessary parameters" in t: return "ask_missing"
    if "There is incorrect value" in t: return "flag_incorrect"
    if "the limitations of the function" in t: return "refuse_limits"
    if re.search(r"\[\s*[A-Za-z_][\w\.]*\(", t): return "call"
    if t.startswith("[") : return "other_bracket"
    return "other_text"
res = {}
for m in MODELS:
    for lang in ["zh", "en"]:
        d = f"{RAW}/result_{lang}/{m}"
        row = {}
        for cat_file in glob.glob(d + "/data_*_result.json"):
            cat = os.path.basename(cat_file)[5:-12]
            ks = collections.Counter(kind(json.loads(l)["result"]) for l in open(cat_file, encoding="utf-8"))
            row[cat] = dict(ks)
        res[f"{m}/{lang}"] = row
json.dump(res, open(OUT + "/output_kinds.json", "w"), indent=1)
# aggregate: normal-categories no-call rate; special by gold-type
det = json.load(open(OUT + "/error_details.json"))
et = {}
for k, errs in det.items():
    lang, m, c = k.split("/")
    et.setdefault(f"{m}/{lang}", collections.Counter())
    for e in errs: et[f"{m}/{lang}"][e.get("error_type", "?").split(":")[0]] += 1
json.dump({k: dict(v) for k, v in et.items()}, open(OUT + "/error_types.json", "w"), indent=1)
print("== normal categories: share of items where the model did NOT output a function call")
for m in MODELS:
    for lang in ["zh", "en"]:
        r = res[f"{m}/{lang}"]; tot = sum(sum(v.values()) for c, v in r.items() if c.startswith("normal")); nc = {}
        for c, v in r.items():
            if c.startswith("normal"):
                for kk, n in v.items():
                    if kk != "call": nc[kk] = nc.get(kk, 0) + n
        print(m, lang, tot, {k: round(100 * v / tot, 1) for k, v in nc.items()})
print("== special categories output kinds (counts)")
for m in MODELS:
    for lang in ["zh", "en"]:
        r = res[f"{m}/{lang}"]
        print(m, lang, {c.replace("special_", ""): r[c] for c in r if c.startswith("special")})
print("== error types")
for k, v in et.items(): print(k, dict(v.most_common(8)))
