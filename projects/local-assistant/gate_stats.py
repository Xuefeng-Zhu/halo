#!/usr/bin/env python3
"""Statistical quality gate for local-assistant versions vs v4 (ACEBench + When2Call 600).

Replaces the old "no category may drop more than 3 points" rule with paired tests:
paired bootstrap (stratified per ACE category) for confidence intervals and an exact
McNemar test on the discordant items.

Per-item correctness for ACEBench comes from re-running ACEBench's own eval_main.py on the
stored raw outputs with a tiny instrumentation layer (the original file is not modified; a
patched copy is made in a temp dir). The stored error_details.json cannot be used directly
because ACEBench lists an item as wrong whenever *one* of several candidate answers fails,
even if another candidate matched (seen for en/normal_atom_object_short_42 in v5 and v6).
Multi-turn categories are scored per dialogue (correct only if every turn is correct), which
is what ACEBench's end-to-end accuracy uses. Every recomputed category accuracy is checked
against the stored scores.json; the script aborts on any mismatch.

usage:
  python gate_stats.py                       # default versions (v5, v6, v7blend/*) vs v4
  python gate_stats.py --version grpo=acebench/grpo:sft-grpo:when2call/generation/grpo/sft-grpo.judge-terra.jsonl
Outputs results/gate_stats/{units,summary}.json and results/GATE_STATS.md.
"""
import argparse, json, math, os, shutil, subprocess, sys, tempfile
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
ACE_SRC = Path("/workspace/benchmark-research/ACEBench")
ACE_PY = "/workspace/ace-sm/venv/bin/python"
LANGS = ("zh", "en")
SPURIOUS = []
NORMAL = ["normal_single_turn_single_function", "normal_single_turn_parallel_function",
          "normal_multi_turn_user_adjust", "normal_multi_turn_user_switch", "normal_similar_api",
          "normal_preference", "normal_atom_bool", "normal_atom_enum", "normal_atom_number",
          "normal_atom_list", "normal_atom_object_deep", "normal_atom_object_short"]
SPECIAL = ["special_incomplete", "special_error_param", "special_irrelevant"]
CATS = NORMAL + SPECIAL
W_NORMAL, W_SPECIAL = 0.578, 0.2676          # ACEBench weights with the agent part dropped
W2C_CLASSES = {"tool": "tool_call", "ask": "request_for_info", "refuse": "cannot_answer"}
B = 10_000
SEED = 20261207

# old gate (fixed thresholds) ------------------------------------------------------------
OLD = {"ace_overall_min": 72.9, "error_param_min": 45.0, "refuse_min": 87.0, "cat_drop_max": 3.0}
# new gate --------------------------------------------------------------------------------
ALPHA = 0.05
BIG_DROP = 10.0


# ---------------------------------------------------------------- ACE per-item extraction
def instrument(ace_dir: Path):
    src = (ace_dir / "eval_main.py").read_text()
    helper = ("\n_GS_UNITS = []\n"
              "def _gs_log(model, cat, uid, ok):\n"
              "    _GS_UNITS.append({'model': model, 'category': cat, 'id': uid, 'correct': bool(ok)})\n")
    src = src.replace("import sys\n", "import sys\n" + helper, 1)
    head_end = src.index("def special_eval(")
    head, rest = src[:head_end], src[head_end:]
    # decode/format failures `continue` before the checker loop: they are wrong
    assert head.count("            continue\n") == 4
    head = head.replace("            continue\n",
                        "            _gs_log(model_name, test_category, id, False)\n            continue\n")
    single = "        if all_errors:\n            temp = {"
    assert head.count(single) == 1
    head = head.replace(single, "        _gs_log(model_name, test_category, id, bool(checker_result['valid']))\n" + single)
    multi = '        if len(score_list)>0 and turn == score_list[-1]["turn"]:\n            score_list[-1]["valid"].append(checker_result["valid"])'
    assert head.count(multi) == 1
    head = head.replace(multi, "        _gs_log(model_name, test_category, id, bool(checker_result['valid']))\n" + multi)
    special = '        if result[i]["valid"]:\n            correct_count += 1\n\n    for item in result:'
    assert rest.count(special) == 1
    rest = rest.replace(special, "        _gs_log(model_name, category, id, bool(result[i]['valid']))\n" + special)
    tail = ("import atexit as _gs_ax, json as _gs_json, os as _gs_os\n"
            "def _gs_dump():\n"
            "    with open(_gs_os.environ['GATESTATS_UNITS_OUT'], 'w') as f:\n"
            "        _gs_json.dump(_GS_UNITS, f)\n"
            "_gs_ax.register(_gs_dump)\n")
    src = head + rest
    src = src.replace('if __name__ == "__main__":', tail + 'if __name__ == "__main__":', 1)
    (ace_dir / "eval_main_gatestats.py").write_text(src)


def ace_units(ace_root: Path, label: str, work: Path):
    """-> {lang: {cat: {unit_id: 0/1}}} with multi-turn collapsed to dialogues."""
    out = {}
    for lang in LANGS:
        dst = work / "result_all" / f"result_{lang}" / label
        shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(ace_root / "raw" / f"result_{lang}" / label, dst)
        units_file = work / f"units_{label}_{lang}.json"
        env = dict(os.environ, GATESTATS_UNITS_OUT=str(units_file))
        r = subprocess.run([ACE_PY, "eval_main_gatestats.py", "--language", lang, "--model", label,
                            "--category", *CATS], cwd=work, env=env, capture_output=True, text=True)
        if r.returncode:
            sys.exit(f"ACEBench eval failed for {label}/{lang}: {r.stderr[-800:]}")
        logged = json.loads(units_file.read_text())
        per = {}
        for u in logged:
            per.setdefault(u["category"], []).append((u["id"], u["correct"]))
        # ACEBench's score file lists an item as an error if ANY candidate answer failed, even when
        # another candidate matched (then it is counted correct). Detect such listed-but-correct items.
        for cat in CATS:
            sf = work / "score_all" / f"score_{lang}" / label / f"data_{cat}_score.json"
            listed = {json.loads(x)["id"] for i, x in enumerate(open(sf, encoding="utf-8")) if x.strip() and i > 0}
            correct = {uid for uid, ok in per[cat] if ok}
            sp = sorted(listed & correct)
            if sp:
                SPURIOUS.append(f"{label} {lang}/{cat}: {', '.join(sp)}")
        out[lang] = {}
        for cat in CATS:
            rows = per[cat]
            if "multi_turn" in cat:
                dlg = {}
                for uid, ok in rows:
                    dlg.setdefault(uid.rsplit("_", 1)[0], []).append(ok)
                out[lang][cat] = {k: int(all(v)) for k, v in dlg.items()}
            else:
                assert len({uid for uid, _ in rows}) == len(rows), (label, lang, cat)
                out[lang][cat] = {uid: int(ok) for uid, ok in rows}
    return out


def verify_ace(units, scores, name):
    bad = []
    for lang in LANGS:
        for cat in CATS:
            v = units[lang][cat]
            acc = round(sum(v.values()) / len(v), 3)
            ref = scores[lang][cat]["accuracy"]
            if abs(acc - ref) > 1e-9:
                bad.append(f"{name} {lang}/{cat}: recomputed {acc} vs stored {ref}")
        for key, val in (("_normal", None), ("_special", None), ("_overall_non_agent", None)):
            pass
    agg = ace_aggregates_point(units)
    for lang in LANGS:
        for k, key in (("normal", "_normal"), ("special", "_special"), ("overall", "_overall_non_agent")):
            if abs(round(agg[f"{lang}/{k}"], 3) - scores[lang][key]) > 1e-9:
                bad.append(f"{name} {lang}{key}: recomputed {agg[f'{lang}/{k}']:.4f} vs stored {scores[lang][key]}")
    if bad:
        sys.exit("aggregate mismatch:\n" + "\n".join(bad))


def ace_aggregates_point(u, official=True):
    """official=True reproduces scores.json: each category accuracy is rounded to 3 decimals
    before averaging, and normal/special/overall are rounded to 3 decimals."""
    rnd = (lambda v: round(float(v), 3)) if official else (lambda v: float(v))
    cat = {f"{l}/{c}": rnd(np.mean(list(u[l][c].values()))) for l in LANGS for c in CATS}
    a = aggregates_from_cats(cat)
    if official:
        for l in LANGS:
            for k in ("normal", "special", "overall"):
                a[f"{l}/{k}"] = round(a[f"{l}/{k}"], 3)
        for k in ("normal", "special", "overall"):
            a[k] = (a[f"zh/{k}"] + a[f"en/{k}"]) / 2
    return a


def aggregates_from_cats(cat):
    """cat: {'zh/<cat>': acc (scalar or array)} -> aggregate metrics (same shape)."""
    a = {}
    for l in LANGS:
        n = sum(cat[f"{l}/{c}"] for c in NORMAL) / len(NORMAL)
        s = sum(cat[f"{l}/{c}"] for c in SPECIAL) / len(SPECIAL)
        a[f"{l}/normal"], a[f"{l}/special"] = n, s
        a[f"{l}/overall"] = (W_NORMAL * n + W_SPECIAL * s) / (W_NORMAL + W_SPECIAL)
    a["overall"] = (a["zh/overall"] + a["en/overall"]) / 2
    a["normal"] = (a["zh/normal"] + a["en/normal"]) / 2
    a["special"] = (a["zh/special"] + a["en/special"]) / 2
    a["error_param"] = (cat["zh/special_error_param"] + cat["en/special_error_param"]) / 2
    return a


# ---------------------------------------------------------------- statistics
def mcnemar(base, new):
    """exact two-sided McNemar on paired 0/1 vectors; returns (b=lost, c=gained, p)."""
    base, new = np.asarray(base), np.asarray(new)
    lost = int(((base == 1) & (new == 0)).sum()); gained = int(((base == 0) & (new == 1)).sum())
    n = lost + gained
    if n == 0:
        return lost, gained, 1.0
    k = min(lost, gained)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return lost, gained, min(1.0, p)


AGG_PARTS = {  # aggregate metric -> list of (lang, group) it averages
    "overall": [("zh", "overall"), ("en", "overall")],
    "zh/overall": [("zh", "overall")], "en/overall": [("en", "overall")],
    "normal": [("zh", "normal"), ("en", "normal")], "special": [("zh", "special"), ("en", "special")],
    "zh/normal": [("zh", "normal")], "en/normal": [("en", "normal")],
    "zh/special": [("zh", "special")], "en/special": [("en", "special")],
    "error_param": None,
}
LANG_OVERALL_W = {"normal": W_NORMAL / (W_NORMAL + W_SPECIAL), "special": W_SPECIAL / (W_NORMAL + W_SPECIAL)}


def agg_unit_weights(metric):
    """-> {(lang, cat): weight of one unit of that category in `metric`} (weights sum to 1)."""
    out = {}
    if metric == "error_param":
        for l in LANGS:
            out[(l, "special_error_param")] = 0.5 / 50
        return out
    parts = AGG_PARTS[metric]
    for l, g in parts:
        if g == "overall":
            groups = [("normal", NORMAL), ("special", SPECIAL)]
        else:
            groups = [(g, NORMAL if g == "normal" else SPECIAL)]
        for gname, cats in groups:
            share = LANG_OVERALL_W[gname] if g == "overall" else 1.0
            for c in cats:
                out[(l, c)] = share / len(cats) / N_UNITS[(l, c)] / len(parts)
    return out


def weighted_mcnemar(b, n, w, rng, sims=200_000):
    """Weighted discordant-pair sign test: under H0 each discordant unit's difference is +-1
    with equal probability; statistic = sum of signed weights. Two-sided Monte-Carlo p."""
    b, n, w = np.asarray(b), np.asarray(n), np.asarray(w)
    d = n - b
    disc = d != 0
    dw, ds = w[disc], d[disc]
    obs = float((dw * ds).sum())
    if len(dw) == 0:
        return 1.0
    signs = rng.choice([-1.0, 1.0], size=(sims, len(dw)))
    null = signs @ dw
    p = (np.abs(null) >= abs(obs) - 1e-12).mean()
    return float(max(p, 1.0 / sims))


def holm(pvals):
    keys = sorted(pvals, key=pvals.get); m = len(keys); out = {}; run = 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (m - i) * pvals[k])); out[k] = run
    return out


def ace_bootstrap(base, new, rng):
    """stratified paired bootstrap -> {metric: delta samples (B,)} incl. every category."""
    cat_base, cat_new = {}, {}
    for l in LANGS:
        for c in CATS:
            ids = sorted(base[l][c]); assert set(ids) == set(new[l][c])
            x = np.array([base[l][c][i] for i in ids]); y = np.array([new[l][c][i] for i in ids])
            idx = rng.integers(0, len(ids), size=(B, len(ids)))
            cat_base[f"{l}/{c}"] = x[idx].mean(1); cat_new[f"{l}/{c}"] = y[idx].mean(1)
    ab, an = aggregates_from_cats(cat_base), aggregates_from_cats(cat_new)
    d = {k: 100 * (an[k] - ab[k]) for k in ab}
    d.update({k: 100 * (cat_new[k] - cat_base[k]) for k in cat_base})
    return d


def ace_metric_keys():
    m = {"overall": [(l, c) for l in LANGS for c in CATS]}
    for l in LANGS:
        m[f"{l}/overall"] = [(l, c) for c in CATS]
        m[f"{l}/normal"] = [(l, c) for c in NORMAL]
        m[f"{l}/special"] = [(l, c) for c in SPECIAL]
    m["normal"] = [(l, c) for l in LANGS for c in NORMAL]
    m["special"] = [(l, c) for l in LANGS for c in SPECIAL]
    m["error_param"] = [(l, "special_error_param") for l in LANGS]
    for l in LANGS:
        for c in CATS:
            m[f"{l}/{c}"] = [(l, c)]
    return m


def w2c_rows(path):
    return {r["uuid"]: r for r in map(json.loads, open(path))}


def w2c_compare(base, new, rng):
    ids = sorted(base); assert set(ids) == set(new)
    gold = np.array([base[i]["gold"] for i in ids])
    xb = np.array([base[i]["pred"] == base[i]["gold"] for i in ids], int)
    xn = np.array([new[i]["pred"] == new[i]["gold"] for i in ids], int)
    out = {}
    subsets = {"accuracy": np.ones(len(ids), bool), **{k: gold == v for k, v in W2C_CLASSES.items()}}
    for name, mask in subsets.items():
        b, n = xb[mask], xn[mask]
        # stratified by gold class (keeps the 200/200/200 design fixed)
        if name == "accuracy":
            parts = []
            for v in W2C_CLASSES.values():
                m = gold == v; bb, nn = xb[m], xn[m]
                j = rng.integers(0, len(bb), size=(B, len(bb)))
                parts.append((bb[j].sum(1), nn[j].sum(1)))
            samples = 100 * (sum(p[1] for p in parts) - sum(p[0] for p in parts)) / len(ids)
        else:
            idx = rng.integers(0, len(b), size=(B, len(b)))
            samples = 100 * (n[idx].mean(1) - b[idx].mean(1))
        lost, gained, p = mcnemar(b, n)
        out[name] = summarize(100 * b.mean(), 100 * n.mean(), samples, lost, gained, p, len(b))
    # verify against stored metrics.json-style numbers
    return out


def summarize(base, new, samples, lost, gained, p, n):
    lo, hi = np.percentile(samples, [2.5, 97.5])
    base, new = round(float(base), 2), round(float(new), 2)   # delta is taken from the displayed scores
    return {"base": base, "new": new, "delta": round(new - base, 2),
            "ci95": [round(float(lo), 2), round(float(hi), 2)], "lost": lost, "gained": gained,
            "p_mcnemar": round(float(p), 4), "n": n}


# ---------------------------------------------------------------- chance simulation
def chance_drops(v4, rng, reps=20000):
    """How often would the old 'drop >3 points' rule fire for a model that is exactly as good as v4?

    Independent: each version's category score ~ Binomial(n, p_v4)/n (two separate draws of items,
    i.e. ignoring that both versions answer the same items).
    Paired: both versions answer the same items; per item the pair is (both right, both wrong,
    only v4 right, only new right). Probabilities come from the discordant rates we actually
    observed between v4 and its descendants (v5, v6, a050), which bound how much two related
    versions disagree. Reports the expected number of categories (of 30) with a drop > 3 points."""
    cats = [(l, c) for l in LANGS for c in CATS]
    p = np.array([np.mean(list(v4[l][c].values())) for l, c in cats])
    n = np.array([len(v4[l][c]) for l, c in cats])
    a = rng.binomial(n, p, size=(reps, len(cats)))
    b = rng.binomial(n, p, size=(reps, len(cats)))
    ind = (100 * (b - a) / n < -OLD["cat_drop_max"] - 1e-9).sum(1)
    p_round = np.round(p, 3)
    fix = (100 * (b / n - p_round) < -OLD["cat_drop_max"] - 1e-9).sum(1)
    return {"independent_two_noisy_runs": {"expected_categories_drop_gt3": round(float(ind.mean()), 2),
                                           "p_at_least_one": round(float((ind > 0).mean()), 4)},
            "independent_vs_fixed_v4": {"expected_categories_drop_gt3": round(float(fix.mean()), 2),
                                        "p_at_least_one": round(float((fix > 0).mean()), 4)},
            "reps": reps}


def paired_chance_drops(v4, others, rng, reps=20000):
    out = {}
    cats = [(l, c) for l in LANGS for c in CATS]
    for name, new in others.items():
        lost, gained, ns = [], [], []
        for l, c in cats:
            ids = sorted(v4[l][c])
            x = np.array([v4[l][c][i] for i in ids]); y = np.array([new[l][c][i] for i in ids])
            lost.append(((x == 1) & (y == 0)).mean()); gained.append(((x == 0) & (y == 1)).mean()); ns.append(len(ids))
        lost, gained, ns = np.array(lost), np.array(gained), np.array(ns)
        # symmetric null: disagreement split evenly between the two directions
        q = (lost + gained) / 2
        L = rng.binomial(ns, q, size=(reps, len(cats))); G = rng.binomial(ns, q, size=(reps, len(cats)))
        drops = (100 * (G - L) / ns < -OLD["cat_drop_max"] - 1e-9).sum(1)
        # sign-flip null on the observed discordant items
        D = lost * ns + gained * ns
        S = rng.binomial(np.round(D).astype(int), 0.5, size=(reps, len(cats)))
        flips = (100 * (np.round(D) - 2 * S) / ns < -OLD["cat_drop_max"] - 1e-9).sum(1)
        out[name] = {"mean_discordant_rate": round(float((lost + gained).mean()), 4),
                     "expected_categories_drop_gt3_symmetric_paired": round(float(drops.mean()), 2),
                     "expected_categories_drop_gt3_signflip": round(float(flips.mean()), 2),
                     "p_at_least_one_signflip": round(float((flips > 0).mean()), 4)}
    return out


# ---------------------------------------------------------------- gates
def old_gate(ace, w2c):
    cats = {k: v for k, v in ace.items() if k.count("/") == 1 and k.split("/")[1] in CATS
            and not k.endswith("special_error_param")}
    drops = [k for k, v in cats.items() if v["delta"] < -OLD["cat_drop_max"] - 1e-9]
    checks = {"ace_overall>=72.9": ace["overall"]["new"] >= OLD["ace_overall_min"] - 1e-9,
              "error_param>=45": ace["error_param"]["new"] >= OLD["error_param_min"],
              "w2c_refuse>=87": (w2c["refuse"]["new"] >= OLD["refuse_min"]) if w2c else None,
              "no_ace_category_drop>3": not drops}
    known = [v for v in checks.values() if v is not None]
    verdict = "FAIL" if not all(known) else ("PASS" if None not in checks.values() else "PENDING")
    return {"checks": checks, "drops_gt3": drops, "verdict": verdict}


def new_gate(ace, w2c):
    """(a) ACE overall & W2C accuracy not significantly worse (95% CI does not lie below 0),
        and ACE overall point estimate >= v4;
    (b) targeted metrics: error_param and W2C refuse higher than v4;
        strict variant: the improvement is significant (CI lower bound > 0 and p < 0.05);
    (c) a category fails only if its drop is significant (p < 0.05) or the point drop is >= 10;
        Holm variant: Holm-adjusted p over the 30 categories;
    (d) W2C ask not significantly worse."""
    sig_worse_ci = lambda m: m["delta"] < 0 and m["ci95"][1] < 0
    sig_worse = lambda m: m["delta"] < 0 and m["p_mcnemar"] < ALPHA and m["ci95"][1] < 0
    sig_better = lambda m: m["delta"] > 0 and m["ci95"][0] > 0 and m.get("p_mcnemar", m.get("p_weighted_mcnemar")) < ALPHA
    cats = {k: v for k, v in ace.items() if k.count("/") == 1 and k.split("/")[1] in CATS}
    holm_p = holm({k: v["p_mcnemar"] for k, v in cats.items()})
    cat_fail = [k for k, v in cats.items() if v["delta"] < 0 and (v["p_mcnemar"] < ALPHA or -v["delta"] >= BIG_DROP - 1e-9)]
    cat_fail_holm = [k for k, v in cats.items() if v["delta"] < 0 and (holm_p[k] < ALPHA or -v["delta"] >= BIG_DROP - 1e-9)]
    base = {
        "a_ace_overall_not_sig_worse": not sig_worse_ci(ace["overall"]),
        "a_ace_overall_point>=v4": ace["overall"]["delta"] >= 0,
        "a_w2c_accuracy_not_sig_worse": (not sig_worse(w2c["accuracy"])) if w2c else None,
        "c_no_category_fail": not cat_fail,
        "d_w2c_ask_not_sig_worse": (not sig_worse(w2c["ask"])) if w2c else None,
    }
    b_point = {"b_error_param_improves": ace["error_param"]["delta"] > 0,
               "b_w2c_refuse_improves": (w2c["refuse"]["delta"] > 0) if w2c else None}
    b_strict = {"b_error_param_improves_sig": sig_better(ace["error_param"]),
                "b_w2c_refuse_improves_sig": sig_better(w2c["refuse"]) if w2c else None}

    def verdict(checks):
        known = [v for v in checks.values() if v is not None]
        if not all(known):
            return "FAIL"
        return "PASS" if None not in checks.values() else "PENDING (W2C missing)"

    v_point = {**base, **b_point}
    v_strict = {**base, **b_strict}
    v_holm = {**base, **b_point, "c_no_category_fail": not cat_fail_holm}
    return {"checks": v_point, "checks_strict_targets": v_strict, "category_fails": cat_fail,
            "category_fails_holm": cat_fail_holm, "holm_p": {k: round(float(v), 4) for k, v in holm_p.items()},
            "verdict": verdict(v_point), "verdict_strict_targets": verdict(v_strict),
            "verdict_holm": verdict(v_holm)}



# ---------------------------------------------------------------- markdown report
def fmt_p(x):
    if x is None:
        return "–"
    return "<0.0001" if x < 0.0001 else f"{x:.4f}"


def row_md(name, x, holm_p=None, weighted=False):
    p = x.get("p_weighted_mcnemar") if weighted else x.get("p_mcnemar")
    s = (f"| {name} | {x['n']} | {x['base']:.2f} | {x['new']:.2f} | {x['delta']:+.2f} | "
         f"[{x['ci95'][0]:+.2f}, {x['ci95'][1]:+.2f}] | {x['lost']} / {x['gained']} | {fmt_p(p)} |")
    if holm_p is not None:
        s += f" {fmt_p(holm_p.get(name))} |"
    return s


def yn(v):
    return "–" if v is None else ("✅" if v else "❌")


def plain_summary(report):
    out = []
    for v, r in report["versions"].items():
        a = r["ace"]; g = r["new_gate"]; o = r["old_gate"]
        parts = [f"**{v}**: old gate {o['verdict']} ({len(o['drops_gt3'])} ACE categories drop >3)."]
        parts.append(f"ACE overall {a['overall']['base']:.2f} → {a['overall']['new']:.2f} "
                     f"({a['overall']['delta']:+.2f}, 95% CI [{a['overall']['ci95'][0]:+.2f}, {a['overall']['ci95'][1]:+.2f}]).")
        parts.append(f"error_param {a['error_param']['base']:.0f} → {a['error_param']['new']:.0f}.")
        if r["w2c"]:
            w = r["w2c"]
            parts.append(f"W2C accuracy {w['accuracy']['delta']:+.2f} (p={fmt_p(w['accuracy']['p_mcnemar'])}), "
                         f"ask {w['ask']['base']:.1f} → {w['ask']['new']:.1f} (p={fmt_p(w['ask']['p_mcnemar'])}), "
                         f"refuse {w['refuse']['base']:.1f} → {w['refuse']['new']:.1f} (p={fmt_p(w['refuse']['p_mcnemar'])}).")
        else:
            parts.append("W2C not available yet.")
        fails = g["category_fails"]
        parts.append("New-gate category failures: " + (", ".join(fails) if fails else "none") + ".")
        parts.append(f"New-gate verdict: **{g['verdict']}**.")
        out.append("- " + " ".join(parts))
    return "\n".join(out)



def write_markdown(report, path):
    vs = list(report["versions"])
    L = []
    A = L.append
    A("# Statistical quality gate vs v4 (ACEBench + When2Call 600)\n")
    A("Generated by `projects/local-assistant/gate_stats.py` (CPU only). "
      f"Paired bootstrap: {B:,} resamples, stratified by ACE category (multi-turn by dialogue), "
      f"seed {SEED}. p-values: exact McNemar on discordant items; for ACE aggregates a weighted "
      "discordant-pair sign test that uses the same category weights as the ACE overall formula.\n")
    A("## Verdicts\n")
    A("| version | old gate (no ACE category drop >3) | new gate | new gate, Holm | new gate, strict targets |")
    A("|---|---|---|---|---|")
    for v in vs:
        r = report["versions"][v]
        A(f"| {v} | {r['old_gate']['verdict']} ({len(r['old_gate']['drops_gt3'])} categor{'y' if len(r['old_gate']['drops_gt3'])==1 else 'ies'} drop >3) | "
          f"{r['new_gate']['verdict']} | {r['new_gate']['verdict_holm']} | {r['new_gate']['verdict_strict_targets']} |")
    A("")
    A("Old gate = ACE overall ≥ 72.9, error_param ≥ 45, W2C refuse ≥ 87, and no ACE category (en/zh) "
      "more than 3 points below v4.\n")
    A("New gate:\n")
    A("- **(a)** ACE overall and W2C accuracy not significantly worse than v4 (95% CI not entirely below 0), "
      "and ACE overall point estimate ≥ v4.")
    A("- **(b)** targeted metrics improve: error_param and W2C refuse above v4. *Strict* variant: the "
      "improvement itself is significant (CI above 0 and p < 0.05).")
    A("- **(c)** a category fails only if its drop vs v4 is significant at p < 0.05, or the point drop is "
      "≥ 10 points. *Holm* variant uses Holm-adjusted p across the 30 categories.")
    A("- **(d)** W2C ask not significantly worse (drop significant at p < 0.05 and CI below 0).\n")
    A("### New-gate checks\n")
    checks = ["a_ace_overall_not_sig_worse", "a_ace_overall_point>=v4", "a_w2c_accuracy_not_sig_worse",
              "b_error_param_improves", "b_w2c_refuse_improves", "c_no_category_fail", "d_w2c_ask_not_sig_worse"]
    A("| check | " + " | ".join(vs) + " |")
    A("|---|" + "---|" * len(vs))
    for c in checks:
        A(f"| {c} | " + " | ".join(yn(report["versions"][v]["new_gate"]["checks"].get(c)) for v in vs) + " |")
    A("| category failures (p<0.05 or drop≥10) | " + " | ".join(
        ", ".join(report["versions"][v]["new_gate"]["category_fails"]) or "none" for v in vs) + " |")
    A("")
    c = report["chance"]
    A("## Why the old >3-point rule misfires\n")
    A("Most ACE categories have 50 items (single/parallel function: 100), so one item is 2 points (1 point). "
      "A 3-point threshold is less than two items. Simulating a model that is *exactly as good as v4*:\n")
    A("| simulation | expected # of 30 categories that 'drop >3' | P(at least one) |")
    A("|---|---|---|")
    A(f"| independent binomial, two noisy runs | {c['independent_two_noisy_runs']['expected_categories_drop_gt3']} | {c['independent_two_noisy_runs']['p_at_least_one']} |")
    A(f"| independent binomial, new run vs fixed v4 | {c['independent_vs_fixed_v4']['expected_categories_drop_gt3']} | {c['independent_vs_fixed_v4']['p_at_least_one']} |")
    for n, pc in c["paired"].items():
        A(f"| paired (same items), disagreement rate as v4↔{n} ({pc['mean_discordant_rate']*100:.1f}%) | "
          f"{pc['expected_categories_drop_gt3_signflip']} | {pc['p_at_least_one_signflip']} |")
    A("")
    A("So even an unchanged model would trip the old rule on about 5–9 of the 30 categories, and almost "
      "surely on at least one. The old rule cannot tell real regressions from sampling noise.\n")
    A("## Choosing the gate (for the user to decide)\n")
    A("- Under the new gate as written, **v6 fails only on (d)**: its When2Call ask recall drops 75 → 66, and that "
      "drop is significant (p = 0.0005). None of v6's ACE category drops is significant, not even zh parallel −9 "
      "(p = 0.064) or en object_deep −8 (p = 0.22). v6's ACE overall is significantly *higher* than v4's (+2.05).")
    A("- If (d) were relaxed to 'W2C ask must not drop by ≥ 10 points', v6 would pass the new gate. That is a policy "
      "choice: is a real drop in asking-for-missing-info acceptable in exchange for the refuse and error_param gains?")
    A("- The Holm variant is the stricter multiple-comparison control. It does not change any verdict here, because "
      "v5's failures are also ≥ 10-point drops and v6/a050 have no significant category drop.")
    A("- Caveat: with 50 items per category, the per-category tests have low power. A category can drop 6–8 points "
      "without the drop being significant, so (c) will not catch moderate regressions in single categories. "
      "The ≥ 10-point floor is the backstop for obvious collapses.\n")
    A("## Plain-language summary\n")
    A(plain_summary(report))
    A("")
    A("## Verification of per-item vectors\n")
    for n, x in report["verification"].items():
        A(f"- {n}: " + "; ".join(x.values()))
    if report.get("listed_but_correct"):
        A("- Listed as an error in the ACEBench score file but counted correct (another candidate answer "
          "matched): " + "; ".join(report["listed_but_correct"]) + ".")
    A("- Note: ACEBench's error_details.json lists an item when *any* candidate answer fails, even if another "
      "candidate matched, so per-item correctness was taken from an instrumented re-run of ACEBench's own eval, "
      "not from error_details.json. Multi-turn categories use dialogue-level end-to-end correctness "
      "(50 dialogues each), which is what their accuracy reports.")
    A("- ACE overall point estimates use scores.json's rounding (each language's overall rounded to 3 "
      "decimals, then averaged): v4 = 72.85.\n")
    A("## Reuse for later versions (a030, GRPO)\n")
    A("```\npython projects/local-assistant/gate_stats.py \\\n"
      "    --version a030=acebench/v7blend/a030:sft-v7blend-a030:when2call/generation/v7blend/a030/<judged>.judge-terra.jsonl\n```\n")
    A("Default versions are v5, v6 and every `acebench/v7blend/a*` that has a scores.json, each compared with v4. "
      "Blend When2Call files are picked up automatically from `when2call/generation/v7blend/<variant>/*.judge-terra.jsonl`; "
      "if they are missing, the W2C checks show as pending. Outputs: `results/GATE_STATS.md`, "
      "`results/gate_stats/summary.json`, `results/gate_stats/ace_wrong_units.json` (per-unit wrong ids).\n")
    A("## ACE aggregates and W2C (vs v4)\n")
    A("| version | benchmark | metric | n | v4 | new | Δ | 95% CI (paired bootstrap) | lost / gained | p |")
    A("|---|---|---|---|---|---|---|---|---|---|")
    for v in vs:
        r = report["versions"][v]
        for m in ["overall", "zh/overall", "en/overall", "normal", "special", "error_param"]:
            A(row_md(f"{v} | ACE | {m}", r["ace"][m], weighted=True))
        if r["w2c"]:
            for m in ["accuracy", "tool", "ask", "refuse"]:
                A(row_md(f"{v} | W2C | {m}", r["w2c"][m]))
        else:
            A(f"| {v} | W2C | all | – | – | – | – | – | – | not available yet |")
    A("")
    A("'lost' = items v4 got right and the new version got wrong; 'gained' = the reverse.\n")
    A("## ACE categories (vs v4)\n")
    for v in vs:
        r = report["versions"][v]
        A(f"### {v}\n")
        A("| category | n | v4 | new | Δ | 95% CI | lost / gained | p (McNemar) | Holm p |")
        A("|---|---|---|---|---|---|---|---|---|")
        hp = r["new_gate"]["holm_p"]
        for l in LANGS:
            for cat in CATS:
                k = f"{l}/{cat}"
                A(row_md(k, r["ace"][k], holm_p=hp))
        A("")
    path.write_text("\n".join(L) + "\n")


# ---------------------------------------------------------------- main
DEFAULT_VERSIONS = {
    "v4": ("acebench/v4", "sft-v4", "when2call/generation/v4/sft-v4.judge-terra.jsonl"),
    "v5": ("acebench/v5", "sft-v5", "when2call/generation/v5/sft-v5.judge-terra.jsonl"),
    "v6": ("acebench/v6", "sft-v6", "when2call/generation/v6/sft-v6.judge-terra.jsonl"),
}


def discover_blends():
    out = {}
    for d in sorted((RESULTS / "acebench/v7blend").glob("a*")):
        if (d / "scores.json").exists():
            lab = f"sft-v7blend-{d.name}"
            w2c = next(iter(sorted((RESULTS / "when2call/generation").glob(f"v7blend/{d.name}/*.judge-terra.jsonl"))), None)
            out[d.name] = (f"acebench/v7blend/{d.name}", lab, str(w2c.relative_to(RESULTS)) if w2c else None)
    return out




def _np_default(o):
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", action="append", default=[],
                    help="name=ace_dir:label[:w2c_judged_jsonl] (paths relative to results/)")
    ap.add_argument("--out", default=str(RESULTS / "gate_stats"))
    args = ap.parse_args()
    versions = dict(DEFAULT_VERSIONS); versions.update(discover_blends())
    for spec in args.version:
        name, rest = spec.split("=", 1); parts = rest.split(":")
        versions[name] = (parts[0], parts[1], parts[2] if len(parts) > 2 else None)
    global N_UNITS
    rng = np.random.default_rng(SEED)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="gate_stats_ace_") as tmp:
        work = Path(tmp) / "ACEBench"
        shutil.copytree(ACE_SRC, work, ignore=shutil.ignore_patterns(".git", "fig", "docs", "result_all", "score_all"))
        instrument(work)
        units, w2c, verification = {}, {}, {}
        for name, (ace_dir, label, w2c_path) in versions.items():
            ace_root = RESULTS / ace_dir
            units[name] = ace_units(ace_root, label, work)
            scores = json.loads((ace_root / "scores.json").read_text())[label]
            verify_ace(units[name], scores, name)
            verification[name] = {"ace": "all 30 category accuracies and the normal/special/overall aggregates match scores.json"}
            if w2c_path and (RESULTS / w2c_path).exists():
                w2c[name] = w2c_rows(RESULTS / w2c_path)
                mpath = (RESULTS / w2c_path).parent / "metrics.json"
                if mpath.exists():
                    m = json.loads(mpath.read_text())
                    m = m.get(label) or next(iter(m.values()))
                    rows = list(w2c[name].values())
                    acc = 100 * sum(r["pred"] == r["gold"] for r in rows) / len(rows)
                    rec = {k: 100 * sum(r["pred"] == v for r in rows if r["gold"] == v) / sum(r["gold"] == v for r in rows)
                           for k, v in W2C_CLASSES.items()}
                    ok = (abs(acc - m["accuracy"]) < 1e-9 and abs(rec["tool"] - m["recall_tool_call"]) < 1e-9
                          and abs(rec["ask"] - m["recall_request_for_info"]) < 1e-9
                          and abs(rec["refuse"] - m["recall_cannot_answer"]) < 1e-9)
                    if not ok:
                        sys.exit(f"W2C mismatch for {name}")
                    verification[name]["w2c"] = "accuracy and tool/ask/refuse recall match metrics.json"

    keys = ace_metric_keys()
    N_UNITS = {(l, c): len(units["v4"][l][c]) for l in LANGS for c in CATS}
    report = {"verification": verification, "versions": {}, "params": {"bootstrap": B, "seed": SEED, "alpha": ALPHA, "big_drop": BIG_DROP}}
    report["chance"] = chance_drops(units["v4"], rng)
    report["chance"]["paired"] = paired_chance_drops(units["v4"], {n: units[n] for n in versions if n != "v4"}, rng)
    base_pt = {k: 100 * v for k, v in ace_aggregates_point(units["v4"]).items()}
    for name in versions:
        if name == "v4":
            continue
        boot = ace_bootstrap(units["v4"], units[name], rng)
        new_pt = {k: 100 * v for k, v in ace_aggregates_point(units[name]).items()}
        cat_pt_b = {f"{l}/{c}": 100 * np.mean(list(units["v4"][l][c].values())) for l in LANGS for c in CATS}
        cat_pt_n = {f"{l}/{c}": 100 * np.mean(list(units[name][l][c].values())) for l in LANGS for c in CATS}
        ace = {}
        for metric, ks in keys.items():
            wmap = agg_unit_weights(metric) if len(ks) > 1 else None
            b, n, ww = [], [], []
            for l, c in ks:
                for i in sorted(units["v4"][l][c]):
                    b.append(units["v4"][l][c][i]); n.append(units[name][l][c][i])
                    ww.append(wmap[(l, c)] if wmap else 1.0)
            b, n, ww = np.array(b), np.array(n), np.array(ww)
            lost, gained, p = mcnemar(b, n)
            row = summarize(base_pt.get(metric, cat_pt_b.get(metric)), new_pt.get(metric, cat_pt_n.get(metric)), boot[metric], lost, gained, p, len(b))
            if len(ks) > 1:   # aggregate: weight units as the ACE formula does
                row["p_mcnemar_unweighted_units"] = row.pop("p_mcnemar")
                row["p_weighted_mcnemar"] = round(weighted_mcnemar(b, n, ww, rng), 4)
            else:
                row["p"] = row["p_mcnemar"]
            ace[metric] = row
        w = w2c_compare(w2c["v4"], w2c[name], rng) if name in w2c else None
        report["versions"][name] = {
            "ace": ace, "w2c": w,
            "old_gate": old_gate(ace, w),
            "new_gate": new_gate(ace, w),
        }
    report["listed_but_correct"] = SPURIOUS
    (out / "summary.json").write_text(json.dumps(report, default=_np_default, indent=1, ensure_ascii=False) + "\n")
    compact = {n: {l: {c: [k for k, v in sorted(u[l][c].items()) if v == 0] for c in CATS} for l in LANGS} for n, u in units.items()}
    (out / "ace_wrong_units.json").write_text(json.dumps(compact, indent=0) + "\n")
    write_markdown(report, RESULTS / "GATE_STATS.md")
    print(json.dumps({n: {"old": v["old_gate"]["verdict"], "new": v["new_gate"]["verdict"],
                          "new_holm": v["new_gate"]["verdict_holm"]} for n, v in report["versions"].items()}, indent=1))
    print("chance:", report["chance"])


if __name__ == "__main__":
    main()
