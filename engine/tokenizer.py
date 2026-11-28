"""Tokenization.

The tokenizer is the only piece we borrow from HuggingFace: it is a byte-pair /
unigram model with a vocabulary file, and re-implementing it teaches nothing
about inference engines.  Everything downstream of `ids` is ours.

Two things this wrapper adds over the raw tokenizer:

  * a stable, tiny API (`encode` / `decode` / `eos_token_ids`) so the rest of
    the engine never imports `transformers`;
  * `IncrementalDecoder`, which is what makes streaming text possible without
    re-decoding the whole sequence on every token (and without splitting
    multi-byte UTF-8 characters, a classic streaming bug).
"""

from __future__ import annotations

from pathlib import Path

from transformers import AutoTokenizer

# Tokens that mean "stop generating".  Qwen3 ends turns with <|im_end|>.
_EXTRA_EOS = ["<|im_end|>", "<|endoftext|>", "<|eot_id|>"]


class Tokenizer:
    def __init__(self, path: str | Path):
        self._tok = AutoTokenizer.from_pretrained(str(path), use_fast=True)
        eos = {self._tok.eos_token_id} if self._tok.eos_token_id is not None else set()
        for name in _EXTRA_EOS:
            tid = self._tok.convert_tokens_to_ids(name)
            # unknown tokens come back as unk_token_id; ignore those
            if tid is not None and tid != self._tok.unk_token_id:
                eos.add(tid)
        self.eos_token_ids: set[int] = {t for t in eos if t is not None}

    @property
    def vocab_size(self) -> int:
        return len(self._tok)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return self._tok.encode(text, add_special_tokens=add_special_tokens)

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return self._tok.decode(ids, skip_special_tokens=skip_special_tokens)

    def __len__(self) -> int:
        return len(self._tok)

    def __repr__(self) -> str:  # pragma: no cover
        return f"Tokenizer(vocab={self.vocab_size}, eos={sorted(self.eos_token_ids)})"


class IncrementalDecoder:
    """Turn a growing list of token ids into a stream of text chunks.

    Naively calling `decode(all_ids)` every step is O(n^2) work, and slicing the
    decoded string by character count is wrong because one token can be a
    partial UTF-8 sequence (or a whole word).  The safe approach: remember how
    many *characters* were already emitted, and only emit the newly decoded
    suffix.  When a token is an incomplete byte sequence the fast tokenizer
    emits U+FFFD; we hold that back until the next token completes it.
    """

    def __init__(self, tokenizer: Tokenizer):
        self.tok = tokenizer
        self._ids: list[int] = []
        self._printed = 0

    def push(self, token_id: int) -> str:
        self._ids.append(token_id)
        text = self.tok.decode(self._ids, skip_special_tokens=True)
        # hold back a trailing replacement char: the character is incomplete
        if text.endswith("\ufffd"):
            return ""
        chunk = text[self._printed :]
        self._printed = len(text)
        return chunk

    def flush(self) -> str:
        text = self.tok.decode(self._ids, skip_special_tokens=True)
        chunk = text[self._printed :]
        self._printed = len(text)
        return chunk
