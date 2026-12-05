"""
calib_data.py - Builds the four calibration conditions.

  c4_plain   C4 web text, plain                (the literature default)
  c4_chat    the SAME C4 windows, split into a user turn and an assistant turn
  inst_plain Alpaca request + response, plain   (blank line between them)
  inst_chat  the SAME Alpaca examples, in the chat template

Design rules (see experiment log):
  * Every condition uses the same budget: nsamples sequences of at most seqlen
    tokens (default 128 x 2048 = 262,144 tokens).
  * Plain and chat versions of the same content use the same source items in
    the same seeded order; only the format differs. Chat versions therefore fit
    fewer content tokens into the budget. This is measured and recorded.
  * C4: one document window per sequence (no packing), exactly as in the
    original Wanda / SparseGPT code. c4_plain is unchanged from the first runs.
  * Alpaca: examples are short, so they are packed in order until a sequence is
    full; the example that does not fit is cut at the sequence end and the next
    sequence starts with the next example.
  * Chat template: explicit EMPTY system message (otherwise Qwen2.5 inserts its
    default "You are Qwen..." system prompt) and add_generation_prompt=False
    (the assistant answer is already present).

Check on your machine (no GPU needed):
    python calib_data.py --check --model Qwen/Qwen2.5-0.5B-Instruct
"""

import random
import re

C4_FILE = "en/c4-train.00000-of-01024.json.gz"


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def enc(tokenizer, text):
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def render_chat(tokenizer, user, assistant):
    messages = [
        {"role": "system", "content": ""},
        {"role": "user", "content": user},
        {"role": "assistant", "content": assistant},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)


def split_near_middle(text):
    """Split at the sentence boundary closest to the middle of the text.
    Falls back to the closest whitespace if the text has no sentence ending."""
    mid = len(text) / 2
    cands = [m.end() for m in re.finditer(r"[.!?][\"')\]]*\s+", text)]
    cands = [c for c in cands if 0 < c < len(text)]
    if not cands:
        cands = [m.end() for m in re.finditer(r"\s+", text) if 0 < m.end() < len(text)]
    if not cands:
        cands = [len(text) // 2]
    cut = min(cands, key=lambda c: abs(c - mid))
    return text[:cut].rstrip(), text[cut:].lstrip()


def alpaca_request(ex):
    req = ex["instruction"].strip()
    if ex.get("input", "").strip():
        req += "\n\n" + ex["input"].strip()
    return req


# ----------------------------------------------------------------------------
# C4
# ----------------------------------------------------------------------------
def c4_windows(ds, tokenizer, nsamples, seqlen, seed):
    """Same sampling as the first c4_plain runs (identical random calls):
    random documents longer than seqlen tokens, one random window from each."""
    rng = random.Random(seed)
    windows = []
    while len(windows) < nsamples:
        i = rng.randrange(len(ds))
        ids = enc(tokenizer, ds[i]["text"])
        if len(ids) <= seqlen:
            continue
        start = rng.randrange(len(ids) - seqlen)
        windows.append({"doc": i, "start": start, "ids": ids[start:start + seqlen]})
    return windows


def build_c4(ds, tokenizer, nsamples, seqlen, seed, chat):
    seqs, prov = [], []
    content_tokens = 0
    trimmed = 0
    for w in c4_windows(ds, tokenizer, nsamples, seqlen, seed):
        if not chat:
            seqs.append(w["ids"])
            content_tokens += len(w["ids"])
        else:
            user, asst = split_near_middle(tokenizer.decode(w["ids"]))
            ids = enc(tokenizer, render_chat(tokenizer, user, asst))
            tries = 0
            while len(ids) > seqlen and tries < 10:      # template adds tokens: shorten the assistant part
                a_ids = enc(tokenizer, asst)
                asst = tokenizer.decode(a_ids[: len(a_ids) - (len(ids) - seqlen)])
                ids = enc(tokenizer, render_chat(tokenizer, user, asst))
                tries += 1
            if len(ids) > seqlen:
                ids = ids[:seqlen]
            trimmed += 1 if tries else 0
            seqs.append(ids)
            content_tokens += len(enc(tokenizer, user)) + len(enc(tokenizer, asst))
        prov.append({"doc": w["doc"], "start": w["start"]})
    total = sum(len(s) for s in seqs)
    stats = {
        "sequences": len(seqs), "total_tokens": total,
        "content_tokens": content_tokens, "format_tokens": total - content_tokens,
        "source_items": len(seqs), "complete_items": len(seqs),
        "sequences_shortened_to_fit": trimmed,
    }
    return seqs, stats, prov


# ----------------------------------------------------------------------------
# Alpaca
# ----------------------------------------------------------------------------
def build_alpaca(ds, tokenizer, nsamples, seqlen, seed, chat):
    order = list(range(len(ds)))
    random.Random(seed).shuffle(order)

    seqs, prov = [], []
    cur, cur_items = [], []
    content_tokens = 0.0
    started = complete = 0
    pos = 0
    while len(seqs) < nsamples:
        ex = ds[order[pos]]
        req, out = alpaca_request(ex), ex["output"].strip()
        if chat:
            unit = enc(tokenizer, render_chat(tokenizer, req, out))
        else:
            unit = enc(tokenizer, req + "\n\n" + out + "\n\n")   # blank line between request, response and next example
        unit_content = len(enc(tokenizer, req)) + len(enc(tokenizer, out))
        started += 1
        room = seqlen - len(cur)
        if len(unit) <= room:
            cur += unit
            complete += 1
            content_tokens += unit_content
            cur_items.append(order[pos])
        else:                                            # cut the example at the end of the sequence
            cur += unit[:room]
            content_tokens += unit_content * room / len(unit)
            cur_items.append(order[pos])
        if len(cur) == seqlen:
            seqs.append(cur)
            prov.append({"examples": cur_items})
            cur, cur_items = [], []
        pos += 1
    total = sum(len(s) for s in seqs)
    stats = {
        "sequences": len(seqs), "total_tokens": total,
        "content_tokens": int(round(content_tokens)), "format_tokens": total - int(round(content_tokens)),
        "source_items": started, "complete_items": complete,
        "sequences_shortened_to_fit": 0,
    }
    return seqs, stats, prov


# ----------------------------------------------------------------------------
# Entry point used by compress.py
# ----------------------------------------------------------------------------
CONDITIONS = ["c4_plain", "c4_chat", "inst_plain", "inst_chat"]


def load_source(condition):
    from datasets import load_dataset
    if condition.startswith("c4"):
        return load_dataset("allenai/c4", data_files={"train": C4_FILE}, split="train")
    return load_dataset("tatsu-lab/alpaca", split="train")


def build(condition, tokenizer, nsamples, seqlen, seed, ds=None):
    """Returns (list of token-id lists, stats dict, provenance list)."""
    if ds is None:
        ds = load_source(condition)
    chat = condition.endswith("_chat")
    if condition.startswith("c4"):
        return build_c4(ds, tokenizer, nsamples, seqlen, seed, chat)
    return build_alpaca(ds, tokenizer, nsamples, seqlen, seed, chat)


if __name__ == "__main__":
    import argparse
    import json
    from transformers import AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nsamples", type=int, default=128)
    ap.add_argument("--seqlen", type=int, default=2048)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    sources = {}
    for cond in CONDITIONS:
        key = "c4" if cond.startswith("c4") else "alpaca"
        if key not in sources:
            sources[key] = load_source(cond)
        seqs, stats, prov = build(cond, tok, args.nsamples, args.seqlen, args.seed, ds=sources[key])
        print("=" * 80)
        print(cond, json.dumps(stats))
        print("first source items:", json.dumps(prov[:2])[:300])
        print("--- start of sequence 0 (special tokens shown) ---")
        print(tok.decode(seqs[0][:200]))
        print("--- end of sequence 0 ---")
        print(tok.decode(seqs[0][-60:]))
