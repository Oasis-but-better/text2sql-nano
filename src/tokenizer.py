"""
Byte-level BPE tokenizer for llm-training (Chinook SQL + NL question pairs).

encode_pair format
------------------
Returns dict with keys:
  input_ids  : list[int]  — [<BOS>, *question_tokens, <SEP>, *sql_tokens, <EOS>]
  loss_mask  : list[int]  — 0 for <BOS>/question/<SEP> span; 1 for sql_tokens + <EOS>

The loss_mask lets downstream training compute cross-entropy only on the SQL response.
len(input_ids) == len(loss_mask) is always true.
"""

import os
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
from tokenizers.processors import TemplateProcessing


def train_tokenizer(
    corpus_paths: list[str],
    vocab_size: int = 3000,
    out_path: str = "data/tokenizer.json",
) -> Tokenizer:
    """
    Train a ByteLevel BPE tokenizer on text files (one string per line).

    Special tokens reserved (low ids): <PAD>=0, <BOS>=1, <SEP>=2, <EOS>=3.
    Saves to out_path and returns the trained Tokenizer.
    """
    tok = Tokenizer(models.BPE())

    # add_prefix_space=False + ByteLevel decoder = lossless round-trip
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["<PAD>", "<BOS>", "<SEP>", "<EOS>"],
        # seed all 256 bytes so unseen bytes never become UNK
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )

    tok.train(files=corpus_paths, trainer=trainer)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    tok.save(out_path)
    return tok


def load_tokenizer(path: str) -> "TokenizerWrapper":
    """Load a saved tokenizer from path. Returns a TokenizerWrapper."""
    raw = Tokenizer.from_file(path)
    return TokenizerWrapper(raw)


class TokenizerWrapper:
    """
    Thin wrapper around HuggingFace Tokenizer exposing encode/decode helpers
    and special-token ids.

    Attributes
    ----------
    vocab_size : int
    pad_id     : int  — id of <PAD>
    bos_id     : int  — id of <BOS>
    sep_id     : int  — id of <SEP>
    eos_id     : int  — id of <EOS>
    """

    def __init__(self, tokenizer: Tokenizer):
        self._tok = tokenizer
        self.pad_id = tokenizer.token_to_id("<PAD>")
        self.bos_id = tokenizer.token_to_id("<BOS>")
        self.sep_id = tokenizer.token_to_id("<SEP>")
        self.eos_id = tokenizer.token_to_id("<EOS>")
        self.vocab_size = tokenizer.get_vocab_size()

    def encode(self, text: str) -> list[int]:
        """Encode text to token ids. No special tokens added."""
        return self._tok.encode(text).ids

    def decode(self, ids: list[int]) -> str:
        """Decode token ids to string. Skips special tokens."""
        return self._tok.decode(ids, skip_special_tokens=True)

    def encode_pair(self, question: str, sql: str) -> dict:
        """
        Encode a (question, sql) pair as a training sequence.

        Returns
        -------
        dict with:
          input_ids : list[int]
              [<BOS>, *q_ids, <SEP>, *sql_ids, <EOS>]
          loss_mask : list[int]
              0 for <BOS> + question + <SEP> tokens (not trained on)
              1 for sql tokens + <EOS> token (trained on)

        len(input_ids) == len(loss_mask) is guaranteed.
        """
        q_ids = self._tok.encode(question).ids
        sql_ids = self._tok.encode(sql).ids

        input_ids = [self.bos_id] + q_ids + [self.sep_id] + sql_ids + [self.eos_id]
        loss_mask = (
            [0] * (1 + len(q_ids) + 1)   # <BOS>, question, <SEP>
            + [1] * len(sql_ids)           # sql tokens
            + [1]                          # <EOS>
        )

        assert len(input_ids) == len(loss_mask), "encode_pair: length mismatch"
        return {"input_ids": input_ids, "loss_mask": loss_mask}
