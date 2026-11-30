"""Calculator tool: safe evaluation (same accept / reject behaviour as nanochat) and the tool-use state machine."""

import pytest
import torch

from matchcake_opt.generation import CalculatorTool, safe_eval, use_calculator
from matchcake_opt.generation.tools import UnsafeExpression
from matchcake_opt.modules import LanguageModel
from matchcake_opt.tokenizers.chat_template import (
    ASSISTANT_END,
    ASSISTANT_START,
    OUTPUT_END,
    OUTPUT_START,
    PYTHON_END,
    PYTHON_START,
)
from tests.tiny_lm import ByteTokenizer, ScriptedLM


@pytest.mark.parametrize(
    "expression, expected",
    [
        ("12/60", 0.2),
        ("0.2*50", 10.0),
        ("1,000 + 2", 1002),
        ("(3 + 4) * 2", 14),
        ("-5 + 2", -3),
        ("7 // 2", 3),
        ("10 - 2 - 3", 5),
        ("'strawberry'.count('r')", 3),
        ('"banana".count("an")', 2),
    ],
)
def test_use_calculator_valid(expression, expected):
    result = use_calculator(expression)
    assert result == pytest.approx(expected)
    assert type(result) is type(expected)


@pytest.mark.parametrize(
    "expression",
    [
        "2**10",  # power is disallowed (nanochat)
        "1/0",
        "",
        "   ",
        "abc",  # names
        "__import__('os')",
        "'a'.upper()",  # only .count()
        "open('x').count('a')",
        "'x'.count('a') + 1",  # '+' is not allowed in string expressions
        "len('abc')",
        "3 % 2",
        "1 2",
        "(1)(2)",
        "x.count('a')",
        "'a'.count(1)",
        "'aaa'.count('a', 1)",
        "9" * 1001,
    ],
)
def test_use_calculator_rejects(expression):
    assert use_calculator(expression) is None


def test_safe_eval_rejects_strings_without_count():
    with pytest.raises(UnsafeExpression):
        safe_eval("'a'")
    with pytest.raises(UnsafeExpression):
        safe_eval("'a'", allow_count=True)  # a string result is not a number
    with pytest.raises(UnsafeExpression):
        safe_eval("True + 1")


def test_matches_nanochat_on_gsm8k_style_expressions():
    """Results are those of Python's eval on the accepted expressions, as in nanochat."""
    for expression in ["12/60", "0.2*50", "48/2", "48+24", "3*(2+5)-1", "100-25*2"]:
        assert use_calculator(expression) == eval(expression)  # noqa: S307 - reference only


@pytest.fixture
def tokenizer():
    return ByteTokenizer()


def ids(tokenizer, *parts):
    out = []
    for part in parts:
        out += [tokenizer.encode_special(part)] if part.startswith("<|") else tokenizer.encode(part)
    return out


class TestCalculatorTool:
    def test_forces_result_after_python_end(self, tokenizer):
        tool = CalculatorTool(tokenizer)
        forced = []
        for token in ids(tokenizer, "x ", PYTHON_START, "12/60", PYTHON_END):
            forced.append(list(tool(0, token)))
        assert all(f == [] for f in forced[:-1])
        assert forced[-1] == ids(tokenizer, OUTPUT_START, "0.2", OUTPUT_END)
        assert tool.calls == [{"row": 0, "expression": "12/60", "result": 0.2}]

    def test_invalid_expression_forces_nothing(self, tokenizer):
        tool = CalculatorTool(tokenizer)
        out = [list(tool(0, t)) for t in ids(tokenizer, PYTHON_START, "2**3", PYTHON_END)]
        assert out[-1] == []
        assert tool.calls[0]["result"] is None

    def test_rows_are_independent(self, tokenizer):
        tool = CalculatorTool(tokenizer)
        tool(0, tokenizer.encode_special(PYTHON_START))
        tool(1, tokenizer.encode(" ")[0])
        for token in tokenizer.encode("1+1"):
            tool(0, token)
        assert tool(1, tokenizer.encode_special(PYTHON_END)) == []  # row 1 never opened a block
        assert list(tool(0, tokenizer.encode_special(PYTHON_END))) == ids(tokenizer, OUTPUT_START, "2", OUTPUT_END)

    def test_empty_block_and_reset(self, tokenizer):
        tool = CalculatorTool(tokenizer)
        tool(0, tokenizer.encode_special(PYTHON_START))
        assert tool(0, tokenizer.encode_special(PYTHON_END)) == []
        assert tool.calls == []
        tool.reset()
        assert tool._rows == {}


class TestGenerateWithTool:
    def make_model(self, tokenizer, script):
        backbone = ScriptedLM(
            tokenizer.vocab_size,
            anchor=tokenizer.encode_special(ASSISTANT_START),
            script=script,
            fallback=tokenizer.encode_special(ASSISTANT_END),
        )
        return LanguageModel(backbone=backbone)

    def test_result_is_forced_into_the_sequence(self, tokenizer):
        placeholder = tokenizer.encode("?")  # sampled positions replaced by the forced tool output
        script = ids(tokenizer, "a ", PYTHON_START, "3*2", PYTHON_END) + placeholder * 3 + ids(tokenizer, " done")
        model = self.make_model(tokenizer, script)
        prompt = ids(tokenizer, "q", ASSISTANT_START)
        stop = [tokenizer.encode_special(ASSISTANT_END)]
        tool = CalculatorTool(tokenizer)
        out = model.generate(prompt, max_new_tokens=40, temperature=0.0, stop_token_ids=stop, on_token=tool)
        text = tokenizer.decode(out[0, len(prompt) :].tolist())
        assert text == "a <|python_start|>3*2<|python_end|><|output_start|>6<|output_end|> done<|assistant_end|>"
        assert tool.calls == [{"row": 0, "expression": "3*2", "result": 6}]

    def test_without_tool_the_script_is_replayed(self, tokenizer):
        script = ids(tokenizer, PYTHON_START, "3*2", PYTHON_END, "?")
        model = self.make_model(tokenizer, script)
        prompt = ids(tokenizer, "q", ASSISTANT_START)
        out = model.generate(prompt, max_new_tokens=6, temperature=0.0)
        assert out[0, len(prompt) :].tolist() == script

    def test_forced_tokens_take_precedence_over_a_sampled_stop(self, tokenizer):
        end = tokenizer.encode_special(ASSISTANT_END)
        script = ids(tokenizer, PYTHON_START, "1+1", PYTHON_END) + [end] * 3 + ids(tokenizer, "!")
        model = self.make_model(tokenizer, script)
        prompt = ids(tokenizer, "q", ASSISTANT_START)
        out = model.generate(
            prompt, max_new_tokens=20, temperature=0.0, stop_token_ids=[end], on_token=CalculatorTool(tokenizer)
        )
        generated = out[0, len(prompt) :].tolist()
        assert generated[-5:] == ids(tokenizer, OUTPUT_START, "2", OUTPUT_END, "!") + [end]  # the 3 ends were replaced

    def test_hook_is_called_for_active_rows_only(self, tokenizer):
        end = tokenizer.encode_special(ASSISTANT_END)
        model = self.make_model(tokenizer, ids(tokenizer, "ab"))
        calls = []
        prompt = ids(tokenizer, "q", ASSISTANT_START)
        model.generate(
            [prompt, prompt],
            max_new_tokens=10,
            temperature=0.0,
            stop_token_ids=[end],
            on_token=lambda row, token: calls.append((row, token)) or [],
        )
        assert calls == [(0, ord("a")), (1, ord("a")), (0, ord("b")), (1, ord("b")), (0, end), (1, end)]

    def test_works_with_generate_step_backbone(self, tokenizer):
        from tests.tiny_lm import TinyLMWithHooks

        model = LanguageModel(backbone=TinyLMWithHooks(vocab_size=tokenizer.vocab_size))
        prompt = ids(tokenizer, "q", ASSISTANT_START)
        tool = CalculatorTool(tokenizer)
        out = model.generate(prompt, max_new_tokens=5, temperature=1.0, seed=0, on_token=tool)
        assert out.shape == (1, len(prompt) + 5)
        assert model.backbone.generate_step_calls == 5
        assert torch.all(out[0, : len(prompt)] == torch.tensor(prompt))
