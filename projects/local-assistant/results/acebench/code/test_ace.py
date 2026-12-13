"""Offline regression tests for cached generation and bilingual aggregation."""

import io
import json
from pathlib import Path

import ace_gen
import pytest
import verify_ace


def generate_one(tmp_path, monkeypatch, reply):
    cat = "normal_atom_bool"
    cases = tmp_path / "data_all/data_en"
    cases.mkdir(parents=True)
    case = {"id": "one", "question": "Question", "function": []}
    (cases / f"data_{cat}.json").write_text(json.dumps(case) + "\n")
    prompts = tmp_path / "model_inference"
    prompts.mkdir()
    (prompts / "utils.py").write_text(
        "def decode_ast(model, call):\n"
        "    assert call == \"[lookup(city='Paris')]\"\n"
        "    return [{'lookup': {'city': 'Paris'}}]\n")
    (prompts / "prompt_en.py").write_text(
        'SYSTEM_PROMPT_FOR_NORMAL_DATA_EN = "{function}"\nUSER_PROMPT_EN = "{question}"\n')
    monkeypatch.setattr(ace_gen.urllib.request, "urlopen", reply)
    monkeypatch.setattr(ace_gen.time, "sleep", lambda _: None)
    out = tmp_path / "answers"
    return (["--root", str(tmp_path), "--out", str(out), "--model", "v4", "--langs", "en",
             "--cats", cat], out / f"result_en/v4/data_{cat}_result.json")


def test_cached_answers_require_matching_identity_and_explicit_resume(tmp_path, monkeypatch):
    identities = ["v4.gguf"]
    chats = []

    def reply(request, timeout):
        if isinstance(request, str):
            return io.BytesIO(json.dumps({"data": [{"id": identities[0]}]}).encode())
        chats.append(json.loads(request.data)["model"])
        return io.BytesIO(b'{"choices":[{"message":{"content":"[v4()]"}}]}')

    argv, answers = generate_one(tmp_path, monkeypatch, reply)
    ace_gen.main(argv)
    with pytest.raises(ValueError, match="--resume"):
        ace_gen.main(argv)
    ace_gen.main([*argv, "--resume"])
    with pytest.raises(ValueError, match="manifest differs"):
        ace_gen.main([*argv, "--model", "base", "--resume"])
    identities[0] = "base.gguf"
    with pytest.raises(ValueError, match="manifest differs"):
        ace_gen.main([*argv, "--resume"])
    (tmp_path / "answers/ace_gen_manifest.json").unlink()
    with pytest.raises(ValueError, match="manifest"):
        ace_gen.main([*argv, "--resume"])
    assert chats == ["v4.gguf"]
    assert ace_gen.read_rows(answers) == [{"id": "one", "result": "[v4()]"}]


def test_three_failed_attempts_leave_answer_missing_and_retryable(tmp_path, monkeypatch):
    chats = []

    def reply(request, timeout):
        if isinstance(request, str):
            return io.BytesIO(b'{"data":[{"id":"v4.gguf"}]}')
        chats.append(1)
        if len(chats) <= 2:
            raise OSError("test disconnect")
        if len(chats) == 3:
            return io.BytesIO(b'{"choices":[{"message":{"content":"<think>x</think> "}}]}')
        return io.BytesIO(b'{"choices":[{"message":{"content":"[ok()]"}}]}')

    argv, answers = generate_one(tmp_path, monkeypatch, reply)
    with pytest.raises(RuntimeError, match="one failed after 3 attempts"):
        ace_gen.main(argv)
    assert len(chats) == 3
    assert ace_gen.read_rows(answers) == []
    answers.write_text('{"id":"one","result":"  "}\n')
    ace_gen.main([*argv, "--resume"])
    assert len(chats) == 4
    assert ace_gen.read_rows(answers) == [{"id": "one", "result": "[ok()]"}]


def test_score_only_recomputes_v4_and_base_from_categories(tmp_path, capsys):
    root = Path(__file__).resolve().parents[1]
    for model, source, expected in (
        ("sft-v4", root / "v4/scores.json", {"zh": 70.2, "en": 75.5, "overall": 72.85}),
        ("base-4b", root / "scores.json", {"zh": 62.9, "en": 59.3, "overall": 61.1}),
    ):
        scores = json.loads(source.read_text())
        for lang in ("zh", "en"):
            scores[model][lang]["_overall_non_agent"] = 0
        path = tmp_path / "scores.json"
        path.write_text(json.dumps(scores))
        verify_ace.main(["--model", model, "--from-scores", str(path)])
        assert json.loads(capsys.readouterr().out) == {model: expected}


@pytest.mark.parametrize("main", [ace_gen.main, verify_ace.main])
@pytest.mark.parametrize("version", [(3, 11), (3, 13), (3, 14)])
def test_python_pin(main, version, monkeypatch, capsys):
    monkeypatch.setattr(ace_gen.sys, "version_info", version)
    with pytest.raises(SystemExit, match="2"):
        main(["--model", "sft-v4", "--root", ".", "--out", "unused"])
    assert "Halo's Python 3.12" in capsys.readouterr().err


@pytest.mark.parametrize("main", [ace_gen.main, verify_ace.main])
@pytest.mark.parametrize("label", ["agent-v4", "my-AGent"])
def test_reserved_label(main, label, capsys):
    with pytest.raises(SystemExit, match="2"):
        main(["--model", label, "--root", ".", "--out", "unused"])
    assert "base-4b or sft-v4" in capsys.readouterr().err


@pytest.mark.parametrize("decoder", ["return []", "raise AttributeError('NameConstant')"])
def test_override_still_checks_decoder_before_inference(tmp_path, monkeypatch, decoder):
    monkeypatch.setattr(ace_gen.sys, "version_info", (3, 14))
    monkeypatch.setattr(verify_ace.subprocess, "check_output", lambda *a, **kw: verify_ace.REVISION)
    monkeypatch.setattr(verify_ace.subprocess, "run", lambda *a, **kw: None)
    monkeypatch.setattr(ace_gen, "model_id", lambda url: pytest.fail("contacted server"))
    root = tmp_path / "ace"
    (root / "model_inference").mkdir(parents=True)
    (root / "model_inference/utils.py").write_text(f"def decode_ast(model, call): {decoder}")
    with pytest.raises(SystemExit, match="parser preflight failed"):
        verify_ace.main(["--allow-python-other", "--model", "sft-v4", "--url", "http://localhost",
                         "--root", str(root), "--out", str(tmp_path / "out")])
