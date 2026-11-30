import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from matchcake_opt.lightning_callbacks import DEFAULT_PROMPTS, SamplingCallback
from matchcake_opt.modules import LanguageModel
from tests.tiny_lm import ByteTokenizer, TinyLM


@pytest.fixture(scope="module")
def tokenizer():
    return ByteTokenizer()


@pytest.fixture
def model(tokenizer):
    return LanguageModel(TinyLM(tokenizer.vocab_size), tokenizer=tokenizer)


class TextLogger:
    """TensorBoard-like logger: ``experiment.add_text``."""

    def __init__(self):
        self.experiment = MagicMock(spec=["add_text"])


class TableLogger:
    """W&B-like logger: ``log_text``, experiment without ``add_text``."""

    def __init__(self):
        self.experiment = object()
        self.log_text = MagicMock()


def fake_trainer(tmp_path, step=3, rank_zero=True, loggers=(), datamodule=None):
    return SimpleNamespace(
        global_step=step, is_global_zero=rank_zero, loggers=list(loggers), log_dir=str(tmp_path), datamodule=datamodule
    )


class TestSample:
    def test_greedy_samples_are_reproducible(self, model, tokenizer):
        callback = SamplingCallback(prompts=["Hello", "The sky is"], max_new_tokens=5, stop_at_bos=False)
        first = callback.sample(model, tokenizer)
        second = callback.sample(model, tokenizer)
        assert first == second
        assert [s["prompt"] for s in first] == ["Hello", "The sky is"]
        for sample in first:
            text = sample["completion"]
            for special in tokenizer.special_tokens:  # a random model may emit special tokens (one token each)
                text = text.replace(special, "#")
            assert len(text.encode("utf-8", errors="replace")) <= 5 * 3

    def test_completion_is_decoded_new_tokens(self, model, tokenizer):
        callback = SamplingCallback(prompts=["ab"], max_new_tokens=4, stop_at_bos=False)
        (sample,) = callback.sample(model, tokenizer)
        prompt_ids = tokenizer.encode("ab", prepend=tokenizer.bos_token_id)
        out = model.generate(prompt_ids, max_new_tokens=4, temperature=0.0, seed=42)
        assert sample["completion"] == tokenizer.decode(out[0, len(prompt_ids) :].tolist())

    def test_stop_at_bos_truncates(self, tokenizer):
        bos = tokenizer.bos_token_id

        class AlwaysBos:
            def generate(self, ids, max_new_tokens, **kwargs):
                import torch

                return torch.tensor([list(ids) + [65, bos, bos]])

        callback = SamplingCallback(prompts=["x"], max_new_tokens=3)
        assert callback.sample(AlwaysBos(), tokenizer) == [{"prompt": "x", "completion": "A"}]

    def test_needs_generate(self, tokenizer):
        with pytest.raises(TypeError):
            SamplingCallback().sample(object(), tokenizer)

    def test_default_prompts(self):
        assert SamplingCallback().prompts == list(DEFAULT_PROMPTS)


class TestValidation:
    @pytest.mark.parametrize("kwargs", [{"every_n_steps": -1}, {"max_new_tokens": -1}])
    def test_invalid(self, kwargs):
        with pytest.raises(ValueError):
            SamplingCallback(**kwargs)


class TestTokenizerResolution:
    def test_explicit_then_model_then_datamodule(self, tmp_path, tokenizer):
        other = ByteTokenizer()
        callback = SamplingCallback(tokenizer=other)
        module = SimpleNamespace(tokenizer=tokenizer)
        trainer = fake_trainer(tmp_path, datamodule=SimpleNamespace(tokenizer=ByteTokenizer()))
        assert callback._resolve_tokenizer(trainer, module) is other
        assert SamplingCallback()._resolve_tokenizer(trainer, module) is tokenizer
        assert SamplingCallback()._resolve_tokenizer(trainer, SimpleNamespace()) is trainer.datamodule.tokenizer

    def test_missing(self, tmp_path):
        with pytest.raises(ValueError):
            SamplingCallback()._resolve_tokenizer(fake_trainer(tmp_path), SimpleNamespace())


class TestHooks:
    def test_every_n_steps_and_once_per_step(self, model, tmp_path):
        callback = SamplingCallback(every_n_steps=2, prompts=["a"], max_new_tokens=2)
        for step in [0, 1, 2, 2, 3, 4]:  # repeated step = micro-batches of one optimizer step
            callback.on_train_batch_end(fake_trainer(tmp_path, step=step), model, None, None, 0)
        assert [h["step"] for h in callback.history] == [2, 4]
        callback.on_train_end(fake_trainer(tmp_path, step=4), model)  # same step: no new round
        callback.on_train_end(fake_trainer(tmp_path, step=5), model)
        assert [h["step"] for h in callback.history] == [2, 4, 5]

    def test_disabled(self, model, tmp_path):
        callback = SamplingCallback(every_n_steps=0, prompts=["a"], max_new_tokens=1, on_train_end=False)
        callback.on_train_batch_end(fake_trainer(tmp_path, step=10), model, None, None, 0)
        callback.on_train_end(fake_trainer(tmp_path, step=10), model)
        assert callback.history == []

    def test_only_rank_zero(self, model, tmp_path):
        callback = SamplingCallback(every_n_steps=1, prompts=["a"], max_new_tokens=1)
        callback.on_train_batch_end(fake_trainer(tmp_path, step=1, rank_zero=False), model, None, None, 0)
        assert callback.history == []
        assert not (tmp_path / "samples.jsonl").exists()

    def test_logs_to_loggers_and_file(self, model, tmp_path):
        text_logger, table_logger = TextLogger(), TableLogger()
        callback = SamplingCallback(every_n_steps=1, prompts=["a", "b"], max_new_tokens=2, verbose=True)
        trainer = fake_trainer(tmp_path, step=1, loggers=[text_logger, table_logger])
        callback.on_train_batch_end(trainer, model, None, None, 0)

        text_logger.experiment.add_text.assert_called_once()
        tag, text = text_logger.experiment.add_text.call_args.args
        assert tag == "samples" and "**a**" in text and "**b**" in text
        assert text_logger.experiment.add_text.call_args.kwargs["global_step"] == 1

        table_logger.log_text.assert_called_once()
        kwargs = table_logger.log_text.call_args.kwargs
        assert kwargs["columns"] == ["step", "prompt", "completion"]
        assert [row[:2] for row in kwargs["data"]] == [[1, "a"], [1, "b"]]

        (line,) = (tmp_path / "samples.jsonl").read_text(encoding="utf-8").splitlines()
        assert json.loads(line) == callback.history[0]

    def test_no_file(self, model, tmp_path):
        callback = SamplingCallback(every_n_steps=1, prompts=["a"], max_new_tokens=1, save_to_file=False)
        callback.on_train_batch_end(fake_trainer(tmp_path, step=1), model, None, None, 0)
        assert len(callback.history) == 1
        assert not (tmp_path / "samples.jsonl").exists()
