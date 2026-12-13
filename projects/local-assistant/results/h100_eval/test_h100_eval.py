"""Offline tests for the H100 evaluation tooling (no GPU, no network, no API key): python -m pytest in this directory."""
import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_w2c_items  # noqa: E402
import summarize  # noqa: E402

LA = HERE.parents[1]
W2C_CODE = LA / "results/when2call/generation/code"
sys.path.insert(0, str(W2C_CODE))
import w2c_sample  # noqa: E402

PUBLISHED = {"base-4b": [0, 1, 2], "sft-v4": [0, 1, 2]}


def copy_run(tmp_path, name="run"):
    """A private copy of the saved evidence (manifest.json plus runs/)."""
    dest = tmp_path / name
    dest.mkdir()
    shutil.copy(HERE / "manifest.json", dest / "manifest.json")
    shutil.copy(HERE / "labels_manifest.json", dest / "labels_manifest.json")
    shutil.copytree(HERE / "runs", dest / "runs")
    return dest


def strip_cost(summary):
    summary = copy.deepcopy(summary)
    summary.pop("judge_usd", None)
    for row in summary["runs"]:
        row["when2call"].pop("judge_usd", None)
    return summary


def test_published_runs_reproduce_summary_from_saved_labels(tmp_path):
    out = tmp_path / "out"
    summary = summarize.summarize(HERE, out)
    assert strip_cost(summary) == strip_cost(json.loads((HERE / "summary.json").read_text()))
    assert (out / "table.md").read_text() == (HERE / "table.md").read_text()
    assert summary["aggregate"]["sft-v4"]["acebench.overall"]["mean"] == 73.03
    assert summary["aggregate"]["base-4b"]["when2call.accuracy"]["mean"] == 60.28


def test_one_complete_pair_with_all_seeds_declared_is_rejected(tmp_path):
    run = copy_run(tmp_path)
    manifest = json.loads((run / "manifest.json").read_text())
    manifest["runs"] = [r for r in manifest["runs"] if r["seed"] == 0]  # the reviewer's case: one pair, seeds 0-2 declared
    (run / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(summarize.RunError, match="missing runs"):
        summarize.summarize(run, tmp_path / "out")


def test_duplicate_run_is_rejected(tmp_path):
    run = copy_run(tmp_path)
    manifest = json.loads((run / "manifest.json").read_text())
    manifest["runs"].append(copy.deepcopy(manifest["runs"][0]))
    (run / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(summarize.RunError, match="duplicate model/seed"):
        summarize.summarize(run, tmp_path / "out")


def test_wrong_seed_set_is_rejected(tmp_path):
    run = copy_run(tmp_path)
    manifest = json.loads((run / "manifest.json").read_text())
    manifest["seeds"] = [0, 1]
    (run / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(summarize.RunError, match="manifest seeds"):
        summarize.summarize(run, tmp_path / "out")


def test_unexpected_extra_run_is_rejected(tmp_path):
    run = copy_run(tmp_path)
    manifest = json.loads((run / "manifest.json").read_text())
    extra = copy.deepcopy(manifest["runs"][0])
    extra["seed"] = 7
    manifest["runs"].append(extra)
    (run / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(summarize.RunError, match="unexpected runs"):
        summarize.summarize(run, tmp_path / "out")


def labels_path(run, tag="sft-v4_seed1"):
    return run / "runs" / tag / f"{tag}.judge-terra.jsonl"


def test_duplicate_sample_uuid_is_rejected(tmp_path):
    run = copy_run(tmp_path)
    path = labels_path(run)
    lines = path.read_text().splitlines()
    lines[1] = lines[0]  # 600 rows, but one UUID twice and another missing
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(summarize.RunError, match="duplicate UUIDs"):
        summarize.summarize(run, tmp_path / "out")


def test_partial_label_file_is_rejected(tmp_path):
    run = copy_run(tmp_path)
    path = labels_path(run)
    path.write_text("\n".join(path.read_text().splitlines()[:599]) + "\n")
    with pytest.raises(summarize.RunError, match="1 sample UUIDs missing"):
        summarize.summarize(run, tmp_path / "out")


def test_foreign_uuid_is_rejected(tmp_path):
    run = copy_run(tmp_path)
    path = labels_path(run)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["uuid"] = "not-in-the-sample"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(summarize.RunError, match="not in the sample"):
        summarize.summarize(run, tmp_path / "out")


def test_failed_label_is_rejected(tmp_path):
    run = copy_run(tmp_path)
    path = labels_path(run)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[3]["pred"] = "judge_fail"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(summarize.RunError, match="labels failed"):
        summarize.summarize(run, tmp_path / "out")


def test_missing_labels_need_judge_flag_and_nothing_is_judged(tmp_path, monkeypatch):
    run = copy_run(tmp_path)
    labels_path(run).unlink()
    with pytest.raises(summarize.RunError, match="neither saved labels nor raw replies"):
        summarize.summarize(run, tmp_path / "out")
    # An incomplete run is refused before a paid judge call can start.
    manifest = json.loads((run / "manifest.json").read_text())
    manifest["runs"] = manifest["runs"][:2]
    (run / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(summarize.subprocess, "run", lambda *a, **k: pytest.fail("judge started"))
    with pytest.raises(summarize.RunError, match="missing runs"):
        summarize.summarize(run, tmp_path / "out", judge=True)


def test_acebench_only_summary_needs_no_labels(tmp_path):
    run = copy_run(tmp_path)
    for tag_dir in (run / "runs").iterdir():
        for f in tag_dir.glob("*.jsonl"):
            f.unlink()
    summary = summarize.summarize(run, tmp_path / "out", skip_w2c=True)
    assert summary["aggregate"]["sft-v4"]["acebench.overall"]["mean"] == 73.03
    assert "when2call.accuracy" not in summary["aggregate"]["sft-v4"]


def run_script(script, *args):
    env = {k: v for k, v in os.environ.items() if k not in {"OPENAI_API_KEY", "PYTHONPATH"}}
    return subprocess.run([sys.executable, str(script), *args], cwd="/", env=env, capture_output=True, text=True)


def test_judge_and_summarize_help_work_without_key_or_checkout_path():
    for script in (W2C_CODE / "judge.py", HERE / "summarize.py"):
        result = run_script(script, "--help")
        assert result.returncode == 0, result.stderr
        assert "usage" in result.stdout


def test_judge_without_key_fails_clearly_only_when_text_needs_judging(tmp_path):
    items = tmp_path / "items.jsonl"
    items.write_text(json.dumps({"uuid": "a", "question": "q", "correct_answer": "tool_call", "n_tools": 1,
                                 "orig_tools": []}) + "\n")
    call = tmp_path / "call.jsonl"
    call.write_text(json.dumps({"uuid": "a", "content": "", "tool_calls": [{"x": 1}], "finish": "tool_calls"}) + "\n")
    ok = run_script(W2C_CODE / "judge.py", "--items", str(items), "--resp", str(call), "--out", str(tmp_path / "o1.jsonl"))
    assert ok.returncode == 0, ok.stderr
    assert json.loads((tmp_path / "o1.jsonl").read_text())["pred"] == "tool_call"
    text = tmp_path / "text.jsonl"
    text.write_text(json.dumps({"uuid": "a", "content": "Which city?", "tool_calls": [], "finish": "stop"}) + "\n")
    bad = run_script(W2C_CODE / "judge.py", "--items", str(items), "--resp", str(text), "--out", str(tmp_path / "o2.jsonl"))
    assert bad.returncode != 0 and "OPENAI_API_KEY" in bad.stderr and "Traceback" not in bad.stderr


MCQ_ROWS = [
    {"uuid": "u1", "question": "Weather?", "correct_answer": "tool_call", "source": "s",
     "tools": [json.dumps({"name": "get.weather", "parameters": {"type": "dict", "properties": {
         "t": {"type": "float"}, "l": {"type": "tuple", "items": {"type": "any"}}}}})]},
    {"uuid": "u2", "question": "Hi", "correct_answer": "cannot_answer", "source": "s", "tools": []},
]


def write_mcq(root):
    (root / "data/test").mkdir(parents=True)
    (root / "data/test/when2call_test_mcq.jsonl").write_text("".join(json.dumps(r) + "\n" for r in MCQ_ROWS))


def test_sample_builders_share_one_normalization(tmp_path):
    write_mcq(tmp_path)
    meta = tmp_path / "meta.json"
    meta.write_text(json.dumps({"uuids": ["u2", "u1"]}))
    built = build_w2c_items.build(tmp_path, meta)
    assert built == w2c_sample.build_items(tmp_path / "data/test/when2call_test_mcq.jsonl", ["u2", "u1"])
    first, second = [json.loads(line) for line in built.splitlines()]
    assert (first["uuid"], first["n_tools"], first["tools"]) == ("u2", 0, [])
    fn = second["tools"][0]["function"]
    assert fn["name"] == "get_weather"
    assert fn["parameters"]["type"] == "object" and fn["parameters"]["properties"]["t"]["type"] == "number"
    assert fn["parameters"]["properties"]["l"] == {"type": "array", "items": {"type": "string"}}
    assert second["orig_tools"][0]["name"] == "get.weather"  # the original tool list is kept untouched
    out = tmp_path / "prep_out.jsonl"
    result = run_script(W2C_CODE / "prep.py", str(tmp_path), str(out))  # prep.py reads the real sample_meta.json
    assert result.returncode != 0  # the fixture lacks the 600 real UUIDs: it must fail loudly, not write a partial sample
    assert not out.exists()


def when2call_checkout():
    for candidate in (os.environ.get("W2C_CHECKOUT"), "/workspace/benchmark-research/When2Call"):
        if candidate and (Path(candidate) / "data/test/when2call_test_mcq.jsonl").is_file():
            return Path(candidate)
    return None


@pytest.mark.skipif(when2call_checkout() is None, reason="set W2C_CHECKOUT to a When2Call checkout at ecc8d42")
def test_sample_matches_published_sha256(tmp_path):
    checkout = when2call_checkout()
    text = build_w2c_items.build(checkout)
    assert hashlib.sha256(text.encode()).hexdigest() == build_w2c_items.EXPECTED_SHA256
    prep_out = tmp_path / "prep_items.jsonl"
    result = run_script(W2C_CODE / "prep.py", str(checkout), str(prep_out))
    assert result.returncode == 0, result.stderr
    assert prep_out.read_text() == text  # the original builder and the H100 builder produce the same file


def test_rerun_dry_run_prints_plan_and_runs_nothing(tmp_path):
    out = tmp_path / "run"
    result = run_script(HERE / "rerun_local.py", "--dry-run", "--cpu", "--llama-server", "/nonexistent/llama-server", "--out", str(out))
    assert "plan: seeds [0, 1, 2]" in result.stdout and "--seed <seed>" in result.stdout
    assert "nothing downloaded or run" in result.stdout
    assert not out.exists()
    assert "--jinja -ngl 0 -c 49152 -np 4 -cram 0" in result.stdout  # the published server flags (-ngl 0 only with --cpu)


def test_rerun_refuses_a_wrong_base_gguf(tmp_path):
    import rerun_local
    fake = tmp_path / "base.gguf"
    fake.write_bytes(b"not the published model")
    with pytest.raises(SystemExit, match="MISMATCH"):
        rerun_local.check_sha("base-4b", fake)


def test_rerun_constants_match_modal_launcher_and_provenance():
    import rerun_local
    text = (HERE / "modal_eval.py").read_text()
    for value in (rerun_local.ACEBENCH_COMMIT, rerun_local.WHEN2CALL_COMMIT, rerun_local.LLAMA_TAG,
                  *(m["sha256"] for m in rerun_local.MODELS.values())):
        assert value in text
    flags = json.loads((HERE / "manifest.json").read_text())["server_flags"]
    assert rerun_local.SERVER_FLAGS == flags  # the rerun serves with exactly the flags recorded for the published runs
    provenance = (LA / "results/BASE_GGUF_PROVENANCE.md").read_text()
    assert all(m["sha256"] in provenance for m in rerun_local.MODELS.values())


# ---- review 5 ---------------------------------------------------------------------------------------------

RAW_RUN = Path("/workspace/h100-eval/results/full-20261213-h100")


def modal_layout_copy(tmp_path):
    """A copy of the downloaded Modal run (raw replies, labels, items) when it is on this machine, else None."""
    if not (RAW_RUN / "when2call").is_dir():
        return None
    dest = tmp_path / "modal"
    shutil.copytree(RAW_RUN, dest, ignore=shutil.ignore_patterns("logs"))
    shutil.copy(HERE / "labels_manifest.json", dest / "labels_manifest.json")
    return dest


needs_raw = pytest.mark.skipif(not (RAW_RUN / "when2call").is_dir(), reason="downloaded Modal run not on this machine")


def forbid_judge(monkeypatch):
    monkeypatch.setattr(summarize, "run_judge", lambda *a, **k: pytest.fail("the paid judge was called"))


def test_swapped_label_file_is_rejected(tmp_path):
    run = copy_run(tmp_path)
    base = run / "runs/base-4b_seed0/base-4b_seed0.judge-terra.jsonl"
    v4 = run / "runs/sft-v4_seed0/sft-v4_seed0.judge-terra.jsonl"
    shutil.copy(base, v4)  # a base label file put in place of the v4 one: same UUIDs, different answers
    with pytest.raises(summarize.RunError, match="does not match labels_manifest.json"):
        summarize.summarize(run, tmp_path / "out")


def test_missing_binding_is_rejected_unless_allowed(tmp_path):
    run = copy_run(tmp_path)
    (run / "labels_manifest.json").unlink()
    with pytest.raises(summarize.RunError, match="no labels_manifest.json"):
        summarize.summarize(run, tmp_path / "out")
    summary = summarize.summarize(run, tmp_path / "out", allow_unbound=True)
    assert summary["aggregate"]["sft-v4"]["when2call.accuracy"]["mean"] == 81.22


def test_unknown_label_value_is_rejected(tmp_path):
    run = copy_run(tmp_path)
    path = labels_path(run)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[5]["pred"] = "maybe"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(summarize.RunError, match="unknown label values"):
        summarize.summarize(run, tmp_path / "out")


@needs_raw
def test_later_run_without_labels_or_raw_replies_is_rejected_before_judging(tmp_path, monkeypatch):
    run = modal_layout_copy(tmp_path)
    for f in (run / "when2call").glob("sft-v4_seed2*"):
        f.unlink()  # the last run of the manifest order has neither labels nor raw replies
    forbid_judge(monkeypatch)
    with pytest.raises(summarize.RunError, match="neither saved labels nor raw replies"):
        summarize.summarize(run, tmp_path / "out", judge=True)


@needs_raw
def test_failed_labels_in_a_later_run_stop_judging_of_earlier_runs(tmp_path, monkeypatch):
    run = modal_layout_copy(tmp_path)
    path = run / "when2call/sft-v4_seed2.judge-terra.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[2]["pred"] = "judge_fail"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    forbid_judge(monkeypatch)
    with pytest.raises(summarize.RunError, match="labels failed"):
        summarize.summarize(run, tmp_path / "out")  # judging is off


def fake_judge(calls):
    def judge(items, resp, out, cap):
        calls.append(Path(resp).name)
        source = Path(resp).name.replace(".jsonl", ".judge-terra.jsonl")
        saved = RAW_RUN / "when2call" / source
        shutil.copy(saved, out)
    return judge


@needs_raw
def test_failed_labels_are_retried_only_when_judging_is_on(tmp_path, monkeypatch):
    run = modal_layout_copy(tmp_path)
    path = run / "when2call/sft-v4_seed1.judge-terra.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[2]["pred"] = "judge_fail"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    calls = []
    monkeypatch.setattr(summarize, "run_judge", fake_judge(calls))
    summary = summarize.summarize(run, tmp_path / "out", judge=True)
    assert calls == ["sft-v4_seed1.jsonl"]
    assert summary["aggregate"]["sft-v4"]["when2call.accuracy"]["mean"] == 81.22
    bound = json.loads((tmp_path / "out/labels_manifest.json").read_text())["runs"]
    assert sorted(bound) == sorted(f"{m}_seed{s}" for m in ("base-4b", "sft-v4") for s in range(3))
    # the manifest written by the summary binds the labels: a later recompute into the same out dir checks it
    summarize.summarize(run, tmp_path / "out")


@needs_raw
def test_fresh_judging_binds_labels_and_recompute_detects_a_swap(tmp_path, monkeypatch):
    run = modal_layout_copy(tmp_path)
    for f in (run / "when2call").glob("*.judge-terra.jsonl*"):
        f.unlink()
    calls = []
    monkeypatch.setattr(summarize, "run_judge", fake_judge(calls))
    summarize.summarize(run, tmp_path / "out", judge=True)
    assert len(calls) == 6
    shutil.copy(run / "when2call/base-4b_seed1.judge-terra.jsonl", run / "when2call/sft-v4_seed1.judge-terra.jsonl")
    with pytest.raises(summarize.RunError, match="does not match labels_manifest.json"):
        summarize.summarize(run, tmp_path / "out")


def test_container_layout_helper_imports_and_rebuilds_the_sample(tmp_path):
    """The Modal container puts w2c_sample.py at /code/w2c/, where parents[4] does not exist."""
    code = tmp_path / "code"
    (code / "w2c").mkdir(parents=True)
    (code / "when2call").mkdir()
    shutil.copy(W2C_CODE / "w2c_sample.py", code / "w2c/w2c_sample.py")
    shutil.copy(LA / "results/when2call/sample_meta.json", code / "when2call/sample_meta.json")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["W2C_META"] = str(code / "when2call/sample_meta.json")
    probe = ("import sys, hashlib; sys.path.insert(0, sys.argv[1]); import w2c_sample; "
             "print(hashlib.sha256(w2c_sample.build_items(sys.argv[2]).encode()).hexdigest())")
    checkout = when2call_checkout()
    if checkout is None:
        pytest.skip("set W2C_CHECKOUT")
    result = subprocess.run([sys.executable, "-c", probe, str(code / "w2c"),
                             str(checkout / "data/test/when2call_test_mcq.jsonl")], cwd="/", env=env,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == build_w2c_items.EXPECTED_SHA256
    env.pop("W2C_META")
    result = subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0, sys.argv[1]); import w2c_sample; "
                             "w2c_sample.sample_meta_path()", str(code / "w2c")], cwd="/", env=env,
                            capture_output=True, text=True)
    assert "IndexError" not in result.stderr and "Traceback" not in result.stderr  # import and lookup never index parents


def test_rerun_preflight_requires_python_312(monkeypatch):
    import rerun_local
    args = type("A", (), {"acebench": None, "when2call": None, "llama_server": Path("/x"), "cpu": True})()
    monkeypatch.setattr(rerun_local.sys, "version_info", (3, 14, 0, "final", 0))
    assert any("Python 3.12 is needed" in p for p in rerun_local.prerequisites(args))
    monkeypatch.setattr(rerun_local.sys, "version_info", (3, 12, 13, "final", 0))
    assert not any("Python 3.12" in p for p in rerun_local.prerequisites(args))


def test_rerun_rejects_python_314_before_any_download(tmp_path, monkeypatch):
    import rerun_local
    monkeypatch.setattr(rerun_local.sys, "version_info", (3, 14, 0, "final", 0))
    monkeypatch.setattr(rerun_local, "download", lambda *a, **k: pytest.fail("download started"))
    monkeypatch.setattr(rerun_local, "clone_pinned", lambda *a, **k: pytest.fail("clone started"))
    monkeypatch.setattr(sys, "argv", ["rerun_local.py"])
    with pytest.raises(SystemExit):
        rerun_local.main(["--out", str(tmp_path / "o"), "--work", str(tmp_path / "w"), "--cpu", "--llama-server", "/x"])
    assert not (tmp_path / "w").exists()


def test_rerun_summary_command_passes_seeds_and_needs_explicit_judge(tmp_path, monkeypatch):
    """Runs main() with every heavy step stubbed and records the summarize.py command line."""
    import rerun_local
    seen = []
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"x")
    monkeypatch.setenv("ALLOW_SHA_MISMATCH", "1")
    monkeypatch.setenv("OPENAI_API_KEY", "not-a-real-key")
    monkeypatch.setattr(rerun_local, "prerequisites", lambda a: [])
    monkeypatch.setattr(rerun_local, "check_checkout", lambda *a: None)
    monkeypatch.setattr(rerun_local, "get_v4", lambda a, w: gguf)
    monkeypatch.setattr(rerun_local, "get_base", lambda a, w, s, b: gguf)
    monkeypatch.setattr(rerun_local, "gpu_name", lambda cpu: "stub")
    monkeypatch.setattr(rerun_local, "sh", lambda cmd, **k: seen.append([str(c) for c in cmd]))

    class FakeServer:
        url = "http://127.0.0.1:1"

        def __init__(self, *a, **k):
            pass

        def stop(self):
            pass

    def fake_logged(cmd, logfile, timeout):
        Path(logfile).parent.mkdir(parents=True, exist_ok=True)
        Path(logfile).write_text('{"base-4b": {"overall": 1}, "sft-v4": {"overall": 1}}\n')
        out = Path(cmd[cmd.index("--out") + 1]) if "--out" in cmd else Path(cmd[cmd.index("--out") + 1])
        if str(out).endswith(".jsonl"):
            out.write_text("")
        return 0.0

    monkeypatch.setattr(rerun_local, "Server", FakeServer)
    monkeypatch.setattr(rerun_local, "run_logged", fake_logged)
    monkeypatch.setattr(rerun_local.subprocess, "run", lambda *a, **k: type("R", (), {"stdout": "", "stderr": ""})())
    for judge in (False, True):
        out = tmp_path / f"run{int(judge)}"
        argv = ["--out", str(out), "--work", str(tmp_path / "w"), "--seeds", "0,1", "--cpu", "--llama-server", "/x",
                "--acebench", str(tmp_path), "--when2call", str(tmp_path)] + (["--judge"] if judge else [])
        rerun_local.main(argv)
        summary = [c for c in seen if any(x.endswith("summarize.py") for x in c)][-1]
        assert summary[summary.index("--seeds") + 1] == "0,1"
        assert ("--judge" in summary) is judge and ("--skip-w2c" in summary) is (not judge)
        manifest = json.loads((out / "manifest.json").read_text())
        assert manifest["seeds"] == [0, 1] and manifest["sha256_override"] is True
        assert manifest["models"]["base-4b"]["sha256"] == hashlib.sha256(b"x").hexdigest()
        assert manifest["models"]["base-4b"]["sha256_matches"] is False


def test_sha_mismatch_override_never_prints_ok(tmp_path, monkeypatch, capsys):
    import rerun_local
    fake = tmp_path / "base.gguf"
    fake.write_bytes(b"not the published model")
    monkeypatch.setenv("ALLOW_SHA_MISMATCH", "1")
    record = rerun_local.check_sha("base-4b", fake)
    out = capsys.readouterr().out
    assert "MISMATCH" in out and "sha256 ok" not in out
    assert record["sha256_override"] is True and record["sha256_matches"] is False
    assert record["sha256"] == hashlib.sha256(b"not the published model").hexdigest()
    monkeypatch.delenv("ALLOW_SHA_MISMATCH")
    real = tmp_path / "real.gguf"
    real.write_bytes(b"x")
    monkeypatch.setitem(rerun_local.MODELS["base-4b"], "sha256", hashlib.sha256(b"x").hexdigest())
    assert rerun_local.check_sha("base-4b", real)["sha256_matches"] is True
