"""SFT packing of conversations (``PackedConversationStream``), compared with nanochat's chat_sft.py loader."""

import re
from typing import List, Set, Tuple

import pytest
import torch

from matchcake_opt.datasets.text import (
    PackedConversationStream,
    PackedTokenLoader,
    best_fit_index,
)
from matchcake_opt.tokenizers import Conversation
from tests.tiny_lm import ByteTokenizer


def make_conversations(n: int) -> List[Conversation]:
    """``n`` distinct conversations of varying lengths; the assistant repeats its index."""
    return [
        {
            "messages": [
                {"role": "user", "content": f"<q{i}>" + "?" * (i % 5)},
                {"role": "assistant", "content": f"<a{i}>" + "!" * ((i * 7) % 11)},
            ]
        }
        for i in range(n)
    ]


def nanochat_sft_batches(conversations, tokenizer, seq_len, batch_size, buffer_size, num_batches, rank=0, world=1):
    """nanochat's ``sft_data_generator_bos_bestfit`` (scripts/chat_sft.py), stripped of the progress globals."""
    dataset_size = len(conversations)
    row_capacity = seq_len + 1
    bos_token = tokenizer.bos_token_id
    conv_buffer: List[Tuple[List[int], List[int]]] = []
    cursor = rank
    out = []

    def refill_buffer():
        nonlocal cursor
        while len(conv_buffer) < buffer_size:
            ids, mask = tokenizer.render_conversation(conversations[cursor])
            conv_buffer.append((ids, mask))
            cursor += world
            if cursor >= dataset_size:
                cursor = cursor % dataset_size

    for _ in range(num_batches):
        rows, mask_rows, row_lengths = [], [], []
        for _ in range(batch_size):
            row: List[int] = []
            mask_row: List[int] = []
            padded = False
            content_len = 0
            while len(row) < row_capacity:
                while len(conv_buffer) < buffer_size:
                    refill_buffer()
                remaining = row_capacity - len(row)
                best_idx, best_len = -1, 0
                for i, (conv, _) in enumerate(conv_buffer):
                    if len(conv) <= remaining and len(conv) > best_len:
                        best_idx, best_len = i, len(conv)
                if best_idx >= 0:
                    conv, conv_mask = conv_buffer.pop(best_idx)
                    row.extend(conv)
                    mask_row.extend(conv_mask)
                else:
                    content_len = len(row)
                    row.extend([bos_token] * remaining)
                    mask_row.extend([0] * remaining)
                    padded = True
                    break
            row_lengths.append(content_len if padded else row_capacity)
            rows.append(row[:row_capacity])
            mask_rows.append(mask_row[:row_capacity])
        batch = torch.tensor(rows, dtype=torch.long)
        inputs, targets = batch[:, :-1].contiguous(), batch[:, 1:].contiguous()
        mask_targets = torch.tensor(mask_rows, dtype=torch.int8)[:, 1:]
        targets[mask_targets == 0] = -1
        for i, length in enumerate(row_lengths):
            if length < row_capacity:
                targets[i, length - 1 :] = -1
        out.append((inputs, targets))
    return out


def answer_ids(tokenizer, batches) -> Set[int]:
    """Indices of the assistant answers ``<aI>`` present in the inputs of ``batches``."""
    text = tokenizer.decode([t for inputs, _ in batches for t in inputs.reshape(-1).tolist() if t < 256])
    return {int(i) for i in re.findall(r"<a(\d+)>", text)}


@pytest.fixture
def tokenizer() -> ByteTokenizer:
    return ByteTokenizer()


def test_best_fit_index():
    assert best_fit_index([3, 5, 4, 5], 5) == 1
    assert best_fit_index([6, 7], 5) == -1
    assert best_fit_index([], 5) == -1
    assert best_fit_index([0, 2], 5) == 1


class TestPacking:
    def test_matches_nanochat(self, tokenizer):
        conversations = make_conversations(60)
        stream = PackedConversationStream(conversations, tokenizer, seq_len=40, batch_size=3, buffer_size=10)
        ours = []
        for batch in stream:
            ours.append(batch)
            if len(ours) == 4:
                break
        reference = nanochat_sft_batches(conversations, tokenizer, 40, 3, 10, 4)
        for (inputs, targets), (ref_inputs, ref_targets) in zip(ours, reference):
            torch.testing.assert_close(inputs, ref_inputs)
            torch.testing.assert_close(targets, ref_targets)

    def test_shapes_mask_and_padding(self, tokenizer):
        conversations = make_conversations(20)
        stream = PackedConversationStream(conversations, tokenizer, seq_len=24, batch_size=2, infinite=False)
        bos = tokenizer.bos_token_id
        assistant_end = tokenizer.encode_special("<|assistant_end|>")
        for inputs, targets in stream:
            assert inputs.shape == targets.shape == (2, 24)
            assert inputs.dtype == targets.dtype == torch.long
            assert (inputs[:, 0] == bos).all()  # every row starts with a conversation
            valid = targets != -1
            # supervised targets are the next input tokens
            assert (targets[:, :-1][valid[:, :-1]] == inputs[:, 1:][valid[:, :-1]]).all()
            # only assistant text and <|assistant_end|> are supervised (never BOS / padding / other specials)
            assert ((targets == assistant_end) | ((targets >= 0) & (targets < 256)) | ~valid).all()

    def test_targets_follow_the_loss_mask(self, tokenizer):
        conversation = make_conversations(1)[0]
        ids, mask = tokenizer.render_conversation(conversation)
        stream = PackedConversationStream([conversation], tokenizer, seq_len=len(ids) + 5, batch_size=1, infinite=False)
        ((inputs, targets),) = list(stream)
        n = len(ids)
        assert inputs[0, :n].tolist() == ids
        assert inputs[0, n:].tolist() == [tokenizer.bos_token_id] * 5  # BOS padding
        expected = [t if m else -1 for t, m in zip(ids[1:], mask[1:])] + [-1] * 6
        assert targets[0].tolist() == expected

    def test_no_conversation_is_cropped_or_lost(self, tokenizer):
        conversations = make_conversations(30)
        stream = PackedConversationStream(conversations, tokenizer, seq_len=48, batch_size=2, infinite=False)
        batches = list(stream)
        targets = torch.cat([t for _, t in batches])
        assistant_end = tokenizer.encode_special("<|assistant_end|>")
        # every conversation is there once, whole: all its supervised tokens are targets
        assert answer_ids(tokenizer, batches) == set(range(30))
        assert int((targets == assistant_end).sum()) == 30
        assert int((targets != -1).sum()) == sum(sum(tokenizer.render_conversation(c)[1]) for c in conversations)

    def test_long_conversations_are_truncated_to_a_row(self, tokenizer):
        long = {"messages": [{"role": "user", "content": "x" * 50}, {"role": "assistant", "content": "y" * 50}]}
        stream = PackedConversationStream([long, long], tokenizer, seq_len=16, batch_size=1, infinite=False)
        batches = list(stream)
        assert len(batches) == 2  # one truncated conversation per row, no infinite padding loop
        for inputs, targets in batches:
            assert inputs[0, 0] == tokenizer.bos_token_id
            assert (targets == -1).all()  # only the user turn fits: nothing to learn

    def test_finite_pads_last_batch(self, tokenizer):
        conversation = make_conversations(1)[0]
        stream = PackedConversationStream([conversation], tokenizer, seq_len=64, batch_size=3, infinite=False)
        ((inputs, targets),) = list(stream)
        assert inputs.shape == (3, 64)
        assert (targets[1:] == -1).all() and (inputs[1:] == tokenizer.bos_token_id).all()

    def test_buffer_capped_by_dataset_size(self, tokenizer):
        stream = PackedConversationStream(make_conversations(3), tokenizer, seq_len=8, batch_size=1, buffer_size=100)
        state = []
        for _ in zip(range(3), stream):
            state.append(stream.state_dict())
        assert state[0]["epoch"] == 1  # nanochat would have buffered 33 epochs of the 3 conversations

    @pytest.mark.parametrize("kwargs", [{"seq_len": 0}, {"batch_size": 0}, {"buffer_size": 0}])
    def test_invalid_arguments(self, tokenizer, kwargs):
        args = {"seq_len": 8, "batch_size": 1, **kwargs}
        with pytest.raises(ValueError):
            PackedConversationStream(make_conversations(2), tokenizer, **args)


class TestShardingAndState:
    def test_ranks_read_disjoint_conversations(self, tokenizer):
        conversations = make_conversations(20)
        for rank in range(2):
            stream = PackedConversationStream(
                conversations, tokenizer, seq_len=200, batch_size=1, infinite=False, rank=rank, world_size=2
            )
            assert answer_ids(tokenizer, list(stream)) == set(range(rank, 20, 2))

    def test_too_few_conversations_for_shards(self, tokenizer):
        stream = PackedConversationStream(
            make_conversations(1), tokenizer, seq_len=8, batch_size=1, rank=1, world_size=2
        )
        with pytest.raises(RuntimeError, match="no conversations"):
            next(iter(stream))

    def test_state_and_resume(self, tokenizer):
        conversations = make_conversations(40)
        stream = PackedConversationStream(conversations, tokenizer, seq_len=32, batch_size=2, buffer_size=4)
        loader = PackedTokenLoader(stream)
        iterator = iter(loader)
        next(iterator), next(iterator)
        state = loader.state_dict()
        assert set(state) == {"epoch", "index"} and state["epoch"] == 1

        resumed = PackedConversationStream(conversations, tokenizer, seq_len=32, batch_size=2, buffer_size=4)
        resumed.load_state_dict(state)
        first_index = next(resumed._rendered(0, 1))[2]["index"]
        assert first_index == state["index"] + 1  # starts right after the last buffered conversation

        with pytest.raises(KeyError):
            resumed.load_state_dict({"epoch": 1})

    def test_epochs_restart_shards(self, tokenizer):
        stream = PackedConversationStream(make_conversations(5), tokenizer, seq_len=8, batch_size=1)
        rendered = stream._rendered(1, 2)
        positions = [next(rendered)[2] for _ in range(5)]
        assert [(p["epoch"], p["index"]) for p in positions] == [(1, 1), (1, 3), (2, 1), (2, 3), (3, 1)]

    def test_loader_with_workers(self, tokenizer):
        conversations = make_conversations(16)
        stream = PackedConversationStream(
            conversations, tokenizer, seq_len=200, batch_size=1, infinite=False, rank=0, world_size=1
        )
        loader = PackedTokenLoader(stream, num_workers=2)
        assert answer_ids(tokenizer, list(loader)) == set(range(16))  # each worker reads its own half
        assert loader.state_dict()["epoch"] == 1
