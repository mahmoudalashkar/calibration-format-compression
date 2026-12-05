#!/usr/bin/env bash
# eval.sh - Run the three standard evaluations on one model, with the exact
# settings used for the dense baselines.
#
# Usage:  bash eval.sh <model path or HF ID> <run name>
# Example: bash eval.sh models/qwen0.5b_wanda50_c4_plain_s0 qwen0.5b_wanda50_c4_plain_s0

M="$1"
N="$2"
if [ -z "$M" ] || [ -z "$N" ]; then
  echo "Usage: bash eval.sh <model> <run_name>"; exit 1
fi
mkdir -p results logs

# IFEval: generation, chat template, greedy decoding, answers saved
{ time lm_eval --model hf --model_args pretrained=$M,dtype=float16 \
  --tasks ifeval --apply_chat_template --batch_size 8 \
  --output_path results/${N}_ifeval --log_samples ; } 2>&1 | tee logs/${N}_ifeval.log

# ARC-Challenge: multiple choice, no template
{ time lm_eval --model hf --model_args pretrained=$M,dtype=float16,max_length=2048 \
  --tasks arc_challenge --batch_size 8 \
  --output_path results/${N}_arc ; } 2>&1 | tee logs/${N}_arc.log

# WikiText-2 perplexity: batch size 1 (batch 8 runs out of GPU memory on 1.5B)
{ time lm_eval --model hf --model_args pretrained=$M,dtype=float16,max_length=2048 \
  --tasks wikitext --batch_size 1 \
  --output_path results/${N}_wikitext ; } 2>&1 | tee logs/${N}_wikitext.log
