"""TextTokenizer: the single tokenizer used in training and serving (Reference section 4).

Words are the whitespace pieces of the cleaned text and go to the model with
`is_split_into_words=True`, so every token knows its word index. That makes merging token
attributions back into whole words exact (section 6).

Truncation is done here, not by the library, so that:
  * "head"       keeps the first tokens;
  * "head_tail"  keeps the first and last tokens (section 4, ablation A6: calls to action
                 often sit at the end of an email). At max_length 256 with tail_tokens 64 this
                 is the doc's "first 192 and last 64", both counts including the special tokens;
  * word_ids stay aligned with the kept tokens, and words cut off get no token at all.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Encoded:
    input_ids: list[int]
    attention_mask: list[int]
    word_ids: list[int | None]       # word index per token; None for <s> and </s>
    n_words: int
    truncated: bool


class TextTokenizer:
    def __init__(self, hf_tokenizer, max_length: int = 256, truncation: str = "head", tail_tokens: int = 64):
        if truncation not in ("head", "head_tail"):
            raise ValueError("truncation must be 'head' or 'head_tail'")
        if max_length < 8:
            raise ValueError("max_length is too small")
        self.tok = hf_tokenizer
        try:                                   # we cut to max_length ourselves; silence the library's length warning
            hf_tokenizer.model_max_length = 10**9
        except Exception:
            pass
        self.max_length = max_length
        self.truncation = truncation
        self.tail_tokens = tail_tokens
        self.cls_id = hf_tokenizer.cls_token_id
        self.sep_id = hf_tokenizer.sep_token_id
        self.pad_id = hf_tokenizer.pad_token_id

    @classmethod
    def from_pretrained(cls, name: str = "xlm-roberta-base", **kwargs) -> "TextTokenizer":
        from transformers import AutoTokenizer

        return cls(AutoTokenizer.from_pretrained(name, use_fast=True), **kwargs)

    def encode(self, text: str) -> Encoded:
        words = text.split()
        ids: list[int] = []
        wids: list[int | None] = []
        if words:
            enc = self.tok(words, is_split_into_words=True, add_special_tokens=False, truncation=False)
            ids, wids = list(enc["input_ids"]), list(enc.word_ids())

        budget = self.max_length - 2                      # room for <s> and </s>
        truncated = len(ids) > budget
        if truncated:
            tail = self.tail_tokens - 1                   # tail_tokens counts </s>
            if self.truncation == "head" or tail >= budget:
                keep = list(range(budget))
            else:
                head = budget - tail                      # head_tokens - 1 (for <s>) is what remains
                keep = list(range(head)) + list(range(len(ids) - tail, len(ids)))
            ids = [ids[i] for i in keep]
            wids = [wids[i] for i in keep]

        input_ids = [self.cls_id] + ids + [self.sep_id]
        return Encoded(input_ids=input_ids, attention_mask=[1] * len(input_ids),
                       word_ids=[None] + wids + [None], n_words=len(words), truncated=truncated)

    def encode_many(self, texts) -> list[Encoded]:
        return [self.encode(t) for t in texts]

    def pad(self, batch: list[Encoded]) -> dict[str, list[list[int]]]:
        """Dynamic padding to the longest item in the batch."""
        longest = max(len(e.input_ids) for e in batch)
        return {
            "input_ids": [e.input_ids + [self.pad_id] * (longest - len(e.input_ids)) for e in batch],
            "attention_mask": [e.attention_mask + [0] * (longest - len(e.attention_mask)) for e in batch],
        }
