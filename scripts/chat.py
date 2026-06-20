"""
chat.py — Interactive REPL: natural-language question → streamed SQL → query results.

Usage:
    .venv/bin/python3 scripts/chat.py
    .venv/bin/python3 scripts/chat.py --checkpoint data/checkpoints/best_r3.pt
    .venv/bin/python3 scripts/chat.py --checkpoint data/checkpoints/best_r3.pt \
        --db data/chinook.sqlite --temperature 0.8 --max-new-tokens 200
"""

import argparse
import os
import sys

import torch

# Allow running from repo root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.generate import load_model
from src.evaluate import run_query


def parse_args():
    p = argparse.ArgumentParser(description="Interactive SQL-generation chat REPL")
    p.add_argument(
        "--checkpoint",
        default="data/checkpoints/best_r3.pt",
        help="Path to .pt checkpoint (default: data/checkpoints/best_r3.pt)",
    )
    p.add_argument(
        "--db",
        default="data/chinook.sqlite",
        help="Path to SQLite database (default: data/chinook.sqlite)",
    )
    p.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature; 0.0 = greedy (default: 0.0)",
    )
    p.add_argument(
        "--max-new-tokens",
        type=int,
        default=160,
        help="Max tokens to generate (default: 160)",
    )
    p.add_argument(
        "--tokenizer",
        default=None,
        help="Override tokenizer path from checkpoint (default: auto-resolve)",
    )
    return p.parse_args()


def stream_generate(model, tokenizer, question: str, max_new_tokens: int, temperature: float):
    """
    Autoregressively generate SQL one token at a time, streaming text deltas.

    Yields str deltas as tokens are produced. Returns final SQL string.
    Decodes the FULL generated-id list after each new token to handle
    multi-byte BPE chars correctly — never decodes single tokens in isolation.
    """
    device = next(model.parameters()).device

    # Build prefix: [BOS] + question_tokens + [SEP]
    q_ids = tokenizer.encode(question)
    prefix = [tokenizer.bos_id] + q_ids + [tokenizer.sep_id]
    prefix_len = len(prefix)

    idx = torch.tensor([prefix], dtype=torch.long, device=device)  # (1, T)

    greedy = temperature == 0.0
    generated_ids = []
    prev_text = ""

    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.cfg.max_seq_len:]
        logits, _ = model.forward(idx_cond)
        logits = logits[:, -1, :]  # (1, vocab_size)

        if greedy:
            next_token = logits.argmax(dim=-1, keepdim=True)
        else:
            logits = logits / temperature
            import torch.nn.functional as F
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

        token_id = next_token.item()

        # Stop at EOS
        if token_id == tokenizer.eos_id:
            break

        generated_ids.append(token_id)
        idx = torch.cat([idx, next_token], dim=1)

        # Decode full generated span → compute delta
        current_text = tokenizer.decode(generated_ids)
        delta = current_text[len(prev_text):]
        prev_text = current_text

        if delta:
            yield delta

    return prev_text


def run_repl(args):
    print(f"Loading checkpoint: {args.checkpoint}")
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}")

    model, tokenizer = load_model(args.checkpoint, device=device, tokenizer_path=args.tokenizer)
    print(f"Model loaded. DB: {args.db}")
    print(f"Temperature: {args.temperature}  Max-new-tokens: {args.max_new_tokens}")
    print("Type a question (or 'exit'/'quit' to leave).\n")

    while True:
        try:
            question = input("Q> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not question:
            continue
        if question.lower() in ("exit", "quit"):
            break

        # Stream SQL tokens
        print("SQL> ", end="", flush=True)

        sql = ""
        gen = stream_generate(
            model, tokenizer, question,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        )
        # Collect deltas; generator returns via StopIteration value
        # but we iterate to exhaust and capture full sql
        deltas = []
        for delta in gen:
            print(delta, end="", flush=True)
            deltas.append(delta)
        sql = "".join(deltas).strip()

        print()  # newline after streamed SQL

        # Print final clean SQL
        print(f"\nFinal SQL: {sql}")

        # Execute against DB
        rows, error = run_query(args.db, sql)
        if error:
            print(f"Error: {error}")
        else:
            print(f"Rows ({min(len(rows), 10)} of {len(rows)}):")
            for row in rows[:10]:
                print(" ", row)

        print()


if __name__ == "__main__":
    args = parse_args()
    run_repl(args)
