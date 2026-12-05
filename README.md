# Calibration Content and Chat-Template Format in One-Shot Compression of Small Instruction-Tuned LLMs

Code and results for the COE749 (Advanced Large Language Models, Lebanese American University) final paper:
*Calibration Content and Chat-Template Format in One-Shot Pruning and 4-bit Quantization of Small Instruction-Tuned LLMs: Effects on Instruction-Following* — Mahmoud Al Ashkar, 2026.

## What this study does
One-shot compression methods estimate layer statistics from a small calibration set, by default plain C4 web text. We test whether calibration **content** (C4 vs. Alpaca instruction data) and **format** (plain text vs. the Qwen2.5 chat template) change how well instruction-following survives compression.

- **Design:** 2 × 2 calibration conditions (`c4_plain`, `c4_chat`, `inst_plain`, `inst_chat`), 128 sequences × 2,048 tokens, 3 seeds each
- **Models:** Qwen2.5-0.5B-Instruct, Qwen2.5-1.5B-Instruct
- **Methods:** Wanda and SparseGPT (50% unstructured sparsity); AWQ and GPTQ (W4A16, group size 128)
- **Evaluation:** IFEval (prompt-level strict, main metric), ARC-Challenge, WikiText-2 perplexity, degenerate (looping) answers
- **Statistics:** exact McNemar tests pooled over seed pairs, Holm correction per method
- **Scale:** 96 compressed models + 2 dense baselines

## Main results
- 50% pruning keeps 0.62–0.78 of dense IFEval accuracy; 4-bit quantization keeps 0.87–1.05.
- Instruction-data calibration improves pruned models: Wanda 0.5B +4.37 points with `inst_chat` (Holm p < 0.0001); SparseGPT +2.96 (0.5B) and +3.14 (1.5B) points. These gains coincide with far fewer repetition loops.
- AWQ 1.5B reverses: `inst_chat` is 3.14 points below the C4 default (Holm p = 0.033).
- Perplexity ranks calibration conditions differently from IFEval in most settings.
- 5 of 40 paired comparisons are significant after correction.

## Repository contents
| Path | Content |
|---|---|
| `code/` | Frozen scripts exactly as run (SHA-256 prefixes below) |
| `results/all_runs.csv` | One row per compressed model (96): perplexity, IFEval strict/loose, ARC, degenerate count |
| `results/paired_mcnemar.csv` | All 40 paired tests |
| `results/summary_by_condition.csv` | Means and SDs by method, size and condition |
| `results/compression_times.csv` | Compression time per run |
| Release `v1.0` | `calib_results_clean.zip`: full results incl. per-prompt IFEval answers |

### Frozen code (SHA-256, first 16 hex digits)
| File | Role | SHA-256 |
|---|---|---|
| `calib_data.py` | builds the four calibration conditions | `67fa4deb97190819` |
| `wanda_study.py` | Wanda runner + shared `evaluate()` | `ef4d6d5773390d02` |
| `compress_bf16.py` | Wanda compression | `7dbf13de8556309d` |
| `sparsegpt_study.py` | SparseGPT runner with checks | `755d711425ba6a34` |
| `awq_study.py` | AWQ runner with checks | `ce338e4d6d6be44a` |
| `gptq_study.py` | GPTQ runner with checks | `feb08d5d463c32c7` |
| `eval.sh` | dense-baseline evaluation | `3d475850dfbb8fed` |
| `analyze.py` | statistics | – |
| `compression_times.py` | compression times | – |

Verify with: `sha256sum code/* | cut -c1-16`

## Environment
One NVIDIA RTX 4060 Laptop GPU (8 GB), 16 GB RAM, Windows WSL2 Ubuntu. Python 3.12, torch 2.14.0+cu130, transformers 5.17.0, llmcompressor 0.14.0, compressed-tensors 0.19.0, datasets 5.0.1, lm_eval 0.4.13, huggingface-hub 1.33.0.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Model revisions:
- `Qwen/Qwen2.5-0.5B-Instruct` @ `7ae557604adf67be50417f59c2c2f167def9a775`
- `Qwen/Qwen2.5-1.5B-Instruct` @ `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`

## Reproduce
Run from `code/`, in this order:
```bash
bash eval.sh <model> <name>          # dense baselines
python wanda_study.py all
python sparsegpt_study.py all
python awq_study.py queue
python gptq_study.py all
python analyze.py                    # statistics from the exported results
python compression_times.py
```
Approximate cost on the GPU above: compression 2–56 minutes per model (AWQ slowest); evaluation about 30–35 minutes per 1.5B model.

## Data
- C4: `allenai/c4`, shard `en/c4-train.00000-of-01024`
- Alpaca: `tatsu-lab/alpaca` (52,002 examples)
- Evaluation: lm-eval tasks `ifeval`, `arc_challenge`, `wikitext`

## Citation
```
Al Ashkar, M. (2026). Calibration content and chat-template format in one-shot pruning and 4-bit
quantization of small instruction-tuned LLMs: Effects on instruction-following. COE749 Final Paper,
Lebanese American University.
```

## License
MIT
