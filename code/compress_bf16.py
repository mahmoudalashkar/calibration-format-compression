"""
compress.py - Compress one model with one method and one calibration set.

Methods: Wanda or SparseGPT (llmcompressor 0.14.0). Calibration conditions from calib_data.py
(the default from the literature: random 2048-token windows of C4 web text).
Later conditions (instruction data, chat template) will be added as new
functions in the CALIBRATION section without changing the rest.

Usage (inside ~/calib with the .venv active):
    python compress.py --model Qwen/Qwen2.5-0.5B-Instruct --method wanda \
        --condition c4_plain --seed 0
"""

import argparse
import json
import os
import random
import time

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from llmcompressor import oneshot
from llmcompressor.modifiers.pruning import SparseGPTModifier, WandaPruningModifier

import calib_data


# ----------------------------------------------------------------------------
# 1. Command-line arguments: what to compress and how
# ----------------------------------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True, help="Hugging Face model ID")
parser.add_argument("--method", default="wanda", choices=["wanda", "sparsegpt"])
parser.add_argument("--condition", default="c4_plain", choices=calib_data.CONDITIONS)
parser.add_argument("--seed", type=int, default=0, help="which random calibration draw")
parser.add_argument("--sparsity", type=float, default=0.5)
parser.add_argument("--nsamples", type=int, default=128, help="number of calibration sequences")
parser.add_argument("--seqlen", type=int, default=2048, help="tokens per calibration sequence")
args = parser.parse_args()

short = args.model.split("/")[-1].replace("Qwen2.5-", "qwen").replace("-Instruct", "").lower()
run_name = f"{short}_{args.method}{int(args.sparsity*100)}_{args.condition}_s{args.seed}"
out_dir = os.path.join("models", run_name)
print(f"Run name: {run_name}")

random.seed(args.seed)
torch.manual_seed(args.seed)


# ----------------------------------------------------------------------------
# 2. Calibration data: built by calib_data.py (four conditions:
#    c4_plain, c4_chat, inst_plain, inst_chat; see that file for the rules)
# ----------------------------------------------------------------------------


# ----------------------------------------------------------------------------
# 3. Compression recipe
# ----------------------------------------------------------------------------
def build_recipe(method, sparsity):
    if method == "wanda":
        # Unstructured sparsity ("0:0" mask) on every Linear layer inside the
        # transformer blocks. lm_head is skipped: in Qwen2.5-0.5B it shares its
        # weights with the input embeddings, and the papers never prune it.
        return WandaPruningModifier(
            sparsity=sparsity,
            mask_structure="0:0",
            targets=['re:^model\\.layers\\.\\d+\\.(?:self_attn\\.(?:q_proj|k_proj|v_proj|o_proj)|mlp\\.(?:gate_proj|up_proj|down_proj))\\.?$'],
            ignore=["lm_head"],
        )
    if method == "sparsegpt":
        # Same layers and sparsity; SparseGPT also updates the remaining
        # weights to compensate for the removed ones (block size 128,
        # 1% dampening, as in the original paper).
        return SparseGPTModifier(
            sparsity=sparsity,
            mask_structure="0:0",
            block_size=128,
            dampening_frac=0.01,
            targets=["Linear"],
            ignore=["lm_head"],
        )
    raise ValueError(method)


# ----------------------------------------------------------------------------
# 4. Run: load model -> build calibration set -> compress -> save
# ----------------------------------------------------------------------------
t0 = time.time()
tokenizer = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)

seqs, calib_stats, calib_prov = calib_data.build(args.condition, tokenizer, args.nsamples, args.seqlen, args.seed)
calib = Dataset.from_dict({
    "input_ids": seqs,
    "attention_mask": [[1] * len(x) for x in seqs],
})
print(f"Calibration set ({args.condition}): {json.dumps(calib_stats)}")
t_data = time.time() - t0

t1 = time.time()
oneshot(
    model=model,
    tokenizer=tokenizer,
    dataset=calib,
    recipe=build_recipe(args.method, args.sparsity),
    num_calibration_samples=args.nsamples,
    max_seq_length=args.seqlen,
    shuffle_calibration_samples=False,   # order is already random and seeded
)
t_compress = time.time() - t1


# ----------------------------------------------------------------------------
# 5. Check that the model really is 50% sparse
# ----------------------------------------------------------------------------
zeros, total = 0, 0
for name, module in model.named_modules():
    if isinstance(module, torch.nn.Linear) and "lm_head" not in name:
        w = module.weight.data
        zeros += (w == 0).sum().item()
        total += w.numel()
measured = zeros / total
print(f"Measured sparsity of pruned Linear layers: {measured:.4f}")


# ----------------------------------------------------------------------------
# 6. Save as a normal (uncompressed-format) Hugging Face model so lm_eval can
#    load it exactly like the dense model. The zeros are stored explicitly.
# ----------------------------------------------------------------------------
model.save_pretrained(out_dir, save_compressed=False)
tokenizer.save_pretrained(out_dir)

info = {
    "run_name": run_name,
    "model": args.model,
    "method": args.method,
    "condition": args.condition,
    "seed": args.seed,
    "target_sparsity": args.sparsity,
    "measured_sparsity": measured,
    "nsamples": args.nsamples,
    "seqlen": args.seqlen,
    "calibration": calib_stats,
    "seconds_building_calibration": round(t_data, 1),
    "seconds_compressing": round(t_compress, 1),
}
with open(os.path.join(out_dir, "run_info.json"), "w") as f:
    json.dump(info, f, indent=2)
# which C4 windows / Alpaca examples were used, in order (for the report)
with open(os.path.join(out_dir, "calib_items.json"), "w") as f:
    json.dump(calib_prov, f)
print(json.dumps(info, indent=2))
print(f"Saved to {out_dir}")
