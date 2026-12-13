"""Gemma's raw text batches must match the scalar document map, including rejection and packing boundaries."""

import copy
import logging
import random
import string

import pytest
import torch
from datasets import Dataset
from tokenizers import normalizers
from transformers import Gemma4ForCausalLM, Gemma4TextConfig, GemmaTokenizer

from halo.data.pipeline.coordinated_map import coordinated_pack
from halo.data.pipeline.rejected_rows import is_valid_example
from halo.data.pipeline.text_rows import build_text_row_processor, tokenize_text_batch
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset
from tests.common.models import TINY_GEMMA4_MOE_CONFIG

logger = logging.getLogger(__name__)


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))


def _tokenizer(**kwargs):
    pieces = ["<eos>", "<unk>", "<bos>", "<pad>", "<mask>", "▁", "▁a", "▁▁", "▁<", "▁</", ">▁</"]
    pieces += list(string.ascii_letters + string.digits + string.punctuation + "\t\n中文é")
    vocab = {piece: i for i, piece in enumerate(pieces)}
    merges = [("▁", "a"), ("▁", "▁"), ("▁", "<"), ("▁<", "/"), (">", "▁</")]
    return GemmaTokenizer(vocab=vocab, merges=merges, **kwargs)


def _config(**kwargs):
    return PreprocessingConfig(**{"model_name_or_path": "local", "mode": "text", "num_proc": 1, **kwargs})


def _expected(dataset, tok, config):
    process = build_text_row_processor(
        tok, config.max_length, config.text_field, config.append_eos, truncate=not config.pack_sequences
    )
    return [row for doc in dataset if is_valid_example(row := process(doc))]


@pytest.mark.parametrize("seed", [0, 17, 42])
@pytest.mark.parametrize(
    "pack,append,length", [(False, True, 1), (False, False, 7), (False, True, 13), (True, True, 9)]
)
def test_scalar_parity(seed, pack, append, length, monkeypatch):
    rng = random.Random(seed)
    texts = [None, "", " ", "a", "a a  a", "é 中\n文 💬", "▁▁", "> </", "x<eos> y", "\x00", "x" * 1025]
    texts += ["".join(rng.choices("ab c !?\n▁\t中é🫠\\<>/", k=rng.randrange(1, 200))) for _ in range(129)]
    ds = Dataset.from_dict({"body": texts, "labels": [[0]] * len(texts), "input_ids": [[42]] * len(texts)})
    config = _config(text_field="body", max_length=length, pack_sequences=pack, append_eos=append)
    tok = _tokenizer()
    before = tok.backend_tokenizer.to_str()
    expected = _expected(ds, tok, config)

    def unexpected_filter(*args, **kwargs):
        pytest.fail("The batched text map already rejected invalid documents")

    monkeypatch.setattr("halo.data.preprocessed.tokenization.coordinated_filter", unexpected_filter)
    out = tokenize_dataset(ds, tok, config)
    assert out.to_list() == expected
    assert out.features["input_ids"].feature.dtype == "int32"
    assert out.features["attention_mask"].feature.dtype == "int8"
    assert tok.backend_tokenizer.to_str() == before


@pytest.mark.parametrize("strategy", ["bfd", "bfd_split", "wrapped"])
def test_packing_after_rejected_batches(strategy):
    tok = _tokenizer()
    ds = Dataset.from_dict({"text": [None] * 128 + ["x", "long document" * 6, " ", "", "a a"] * 324})
    config = _config(max_length=16, pack_sequences=True, packing_strategy=strategy)
    reference = Dataset.from_list(_expected(ds, tok, config))
    out = tokenize_dataset(ds, tok, config)
    assert (
        coordinated_pack(out, 16, strategy, num_proc=1).to_list()
        == coordinated_pack(reference, 16, strategy, num_proc=1).to_list()
    )


def test_empty_worker_and_first_writer_batch():
    ds = Dataset.from_dict({"text": [""] * 384 + ["a a", "abc", "x"] * 64})
    config = _config(num_proc=2)
    tok = _tokenizer()
    assert tokenize_dataset(ds, tok, config).to_list() == _expected(ds, tok, config)


def test_missing_eos_and_normalized_empty(caplog):
    tok = _tokenizer()
    tok.eos_token = None
    tok.backend_tokenizer.normalizer = normalizers.Strip()
    ds = Dataset.from_dict({"text": [" ", "", None, "abc"]})
    out = tokenize_dataset(ds, tok, _config())
    assert out.to_list() == _expected(ds, tok, _config())
    assert "Filtered out 3/4" in caplog.text


@pytest.mark.parametrize("values", [[None, ""], [12, 34]])
def test_all_rejected(values):
    with pytest.raises(ValueError, match="Every example in the 'train' split was dropped"):
        tokenize_dataset(Dataset.from_dict({"text": values}), _tokenizer(), _config())


def test_cache_keys_and_stateful_fallback():
    ds = Dataset.from_dict({"text": ["A A a", "<eos>"]})
    tok = _tokenizer()
    for config in [_config(), _config(append_eos=False), _config(max_length=2), _config(pack_sequences=True)]:
        assert tokenize_dataset(ds, tok, config).to_list() == _expected(ds, tok, config)
    tok.backend_tokenizer.normalizer = normalizers.Lowercase()
    assert tokenize_dataset(ds, tok, _config()).to_list() == _expected(ds, tok, _config())
    tok.backend_tokenizer.enable_truncation(1)
    tok.backend_tokenizer.enable_padding(length=20)
    assert tokenize_dataset(ds, tok, _config()).to_list() == _expected(ds, tok, _config())
    tok.split_special_tokens = True
    assert tokenize_dataset(ds, tok, _config()).to_list() == _expected(ds, tok, _config())


def test_subclass_keeps_custom_call():
    class CustomGemma(GemmaTokenizer):
        def __call__(self, *args, **kwargs):
            return {"input_ids": [7]}

    out = tokenize_dataset(Dataset.from_dict({"text": ["abc"]}), CustomGemma(), _config(append_eos=False))
    assert out[0]["input_ids"] == [7]


@pytest.mark.parametrize("state", ["padding", "truncation", "dropout", "format", "split_special_tokens"])
def test_unsupported_state_uses_scalar_map(monkeypatch, state):
    ds = Dataset.from_dict({"text": ["abc", "x"]})
    tok = _tokenizer()
    if state == "padding":
        tok.backend_tokenizer.enable_padding(length=32)
    elif state == "truncation":
        tok.backend_tokenizer.enable_truncation(1)
    elif state == "dropout":
        tok.backend_tokenizer.model.dropout = 0.25
    elif state == "format":
        ds = ds.with_format("numpy")
    else:
        tok.split_special_tokens = True

    def unexpected_batch(*args, **kwargs):
        pytest.fail("State requires per-document tokenizer calls")

    monkeypatch.setattr("halo.data.preprocessed.tokenization.tokenize_text_batch", unexpected_batch)
    assert len(tokenize_dataset(ds, tok, _config())) == 2


def test_eos_reservation_and_packed_overflow():
    ds = Dataset.from_dict({"text": ["abc", "", "x", None]})
    tok = _tokenizer()
    a, b, c, x = [tok.convert_tokens_to_ids(token) for token in "abcx"]
    eos = tok.eos_token_id
    for packed, append, expected in [
        (False, True, [[a, eos], [x, eos]]),
        (False, False, [[a, b], [x]]),
        (True, True, [[a, b, c, eos], [x, eos]]),
    ]:
        config = _config(max_length=2, pack_sequences=packed, append_eos=append)
        assert list(tokenize_dataset(ds, tok, config)["input_ids"]) == expected


def test_oversized_document_runs_alone_without_changing_order(monkeypatch):
    monkeypatch.setattr("halo.data.pipeline.text_rows._DOCUMENT_BATCH_CHARS", 5)
    tok = _tokenizer()
    texts = ["a", "a a", "", None, "a long document", "c", "a", "a a", "b"]
    groups = []

    class RecordingEncoder:
        def encode_batch_fast(self, documents, **kwargs):
            groups.append(documents)
            return tok.backend_tokenizer.encode_batch_fast(documents, **kwargs)

    result = tokenize_text_batch(
        {"text": texts}, backend=RecordingEncoder(), text_field="text", max_length=3, eos_id=0
    )
    assert groups == [["a", "a a"], ["a long document"], ["c", "a", "a a"], ["b"]]
    assert result.to_pylist() == _expected(Dataset.from_dict({"text": texts}), tok, _config(max_length=3))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("seed,checkpoint", [(11, False), (23, True)])
def test_tiny_gemma_training_parity(dtype, seed, checkpoint):
    """Exercise the tied head and accumulated gradients on both streams, including a truncated and a padded row."""
    tok = _tokenizer()
    ds = Dataset.from_dict({"text": ["a a", None, "a long example " * 3, "中 a!\n", "a <eos> b", "abc", "a  a"]})
    config = _config(max_length=23)
    streams = [_expected(ds, tok, config), tokenize_dataset(ds, tok, config).to_list()]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = (
            Gemma4ForCausalLM(
                Gemma4TextConfig(
                    **TINY_GEMMA4_MOE_CONFIG,
                    layer_types=["sliding_attention", "full_attention"],
                    use_cache=False,
                    final_logit_softcapping=30.0,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id,
                )
            )
            .to(dtype)
            .train()
        )
    if checkpoint:
        model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    models = [model, copy.deepcopy(model)]
    optimizers = [torch.optim.AdamW(m.parameters(), lr=1e-3) for m in models]
    trajectory = []
    for step in range(16):
        losses = []
        for rows, net, optimizer in zip(streams, models, optimizers, strict=True):
            optimizer.zero_grad(set_to_none=True)
            loss_sum = 0.0
            for offset, batch_size in [(0, 2), (2, 1)]:
                seqs = [
                    torch.tensor(rows[(3 * step + offset + j) % len(rows)]["input_ids"]) for j in range(batch_size)
                ]
                ids = torch.nn.utils.rnn.pad_sequence(seqs, batch_first=True, padding_value=tok.pad_token_id)
                mask = ids.ne(tok.pad_token_id)
                labels = ids.masked_fill(~mask, -100)
                loss = net(input_ids=ids, attention_mask=mask, labels=labels).loss / 2
                assert torch.isfinite(loss)
                loss.backward()
                loss_sum += loss.item()
            losses.append(loss_sum)
        assert losses[0] == losses[1]
        trajectory.append(losses[0])
        assert model.get_input_embeddings().weight is model.get_output_embeddings().weight
        assert model.get_input_embeddings().weight.grad.count_nonzero() > 0
        for left, right in zip(models[0].parameters(), models[1].parameters(), strict=True):
            if left.grad is None:
                assert right.grad is None
            else:
                assert torch.isfinite(left.grad).all() and torch.equal(left.grad, right.grad)
        for optimizer in optimizers:
            optimizer.step()
        for left, right in zip(models[0].parameters(), models[1].parameters(), strict=True):
            assert torch.equal(left, right)
    logger.info("Tiny Gemma seed=%d dtype=%s checkpoint=%s loss=%s", seed, dtype, checkpoint, trajectory)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
