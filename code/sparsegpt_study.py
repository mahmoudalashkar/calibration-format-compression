"""SparseGPT study for the completed Qwen Wanda experiment. WSL: pilot, all, status."""
import argparse
import csv
import fcntl
import gc
import hashlib
import inspect
import json
import math
import os
import random
import runpy
import shutil
import subprocess
import sys
import tempfile
from importlib.metadata import version
from itertools import product
from pathlib import Path
from unittest.mock import patch

PROJECT = Path.home() / "calib"
WANDA = PROJECT / "wanda_study_v1"
ROOT = PROJECT / "sparsegpt_study_v1"
SCRIPT = Path(__file__).resolve()
SIZES = ("1.5B", "0.5B")
CONDITIONS = ("c4_plain", "c4_chat", "inst_plain", "inst_chat")
GRID = [(s, c, i) for s, i, c in product(SIZES, range(3), CONDITIONS)]
PROJECTIONS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
               "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
TARGET = r"re:^model\.layers\.\d+\.(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|mlp\.(?:gate_proj|up_proj|down_proj))\.?$"
CODE = ROOT / "code"
TASKS = ("wikitext", "ifeval", "arc_challenge")


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def run_name(size, cond, seed, method="sparsegpt"):
    return f"qwen{size.lower()}_{method}50_{cond}_s{seed}"


PACKAGES = ("torch", "llmcompressor", "compressed-tensors", "transformers", "datasets", "lm_eval")


def installed_versions():
    return {package: version(package) for package in PACKAGES}


def initialize():
    if ROOT.exists():
        if not (CODE / "sparsegpt_study.py").is_file():
            raise RuntimeError(f"Incomplete or unrelated directory: {ROOT}")
        if installed_versions() != read(ROOT / "protocol.json")["package_versions"]:
            raise RuntimeError("The study environment changed. Activate the original Wanda virtual environment.")
        return
    if version("llmcompressor").split("+")[0] != "0.14.0":
        raise RuntimeError("This runner was reviewed for llmcompressor 0.14.0.")
    if not shutil.which("lm_eval"):
        raise RuntimeError("Activate the Wanda virtual environment first.")
    with tempfile.TemporaryDirectory(dir=PROJECT) as tmp:
        stage = Path(tmp) / "study"
        code = stage / "code"
        code.mkdir(parents=True)
        for name in ("calib_data.py", "wanda_study.py"):
            shutil.copy2(WANDA / "code" / name, code / name)
        shutil.copy2(SCRIPT, code / "sparsegpt_study.py")
        shutil.copy2(WANDA / "dense" / "baselines.csv", stage / "dense_baselines.csv")
        (stage / "runs").mkdir()
        write_json(stage / "protocol.json", {
            "method": "SparseGPT", "sparsity": 0.5, "mask_structure": "0:0",
            "block_size": 128, "dampening_frac": 0.01, "targets": TARGET,
            "compression_dtype": "bfloat16", "evaluation_dtype": "float16",
            "samples": 128, "sequence_length": 2048, "seeds": [0, 1, 2],
            "conditions": CONDITIONS, "package_versions": installed_versions(),
        })
        stage.rename(ROOT)


def tensor_hash(t):
    import torch
    raw = t.detach().contiguous().view(-1)
    digest = hashlib.sha256()
    for chunk in raw.split(1024 * 1024):
        digest.update(chunk.cpu().view(torch.uint8).numpy())
    return digest.hexdigest()


def ensure_finite(t, label):
    import torch
    # Bound temporary allocations on laptop GPUs.
    for chunk in t.detach().reshape(-1).split(1024 * 1024):
        if not torch.isfinite(chunk).all().item():
            raise ValueError(f"NaN/Inf in {label}")


class StrictLogger:
    def __init__(self, original, name):
        self.original = original
        self.name = name

    def __getattr__(self, key):
        return getattr(self.original, key)

    def warning(self, message, *args, **kwargs):
        if "failed to invert hessian" in str(message).lower():
            raise RuntimeError(f"Hessian inversion failed in {self.name}; stopped before identity fallback")
        return self.original.warning(message, *args, **kwargs)


def validate_calibration(seqs, stats, items, condition):
    lengths = [len(seq) for seq in seqs]
    if len(lengths) != 128 or len(items) != 128 or stats["sequences"] != 128:
        raise ValueError(f"Incomplete calibration draw: {stats}")
    if any(n < 1 or n > 2048 for n in lengths) or stats["total_tokens"] != sum(lengths):
        raise ValueError(f"Invalid calibration token counts: {stats}")
    # Rendering a C4 window as chat can legitimately leave it a few tokens short.
    if condition != "c4_chat" and min(lengths) != 2048:
        raise ValueError(f"Unexpected short sequence in {condition}")


def compress(size, cond, seed):
    import torch
    from datasets import Dataset
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from llmcompressor import oneshot
    from llmcompressor.modifiers.pruning.sparsegpt import base as sg
    sys.path.insert(0, str(CODE))
    import calib_data

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A BF16-capable CUDA device is required for this protocol.")
    original = sg.sparsify_weight
    if "hessians_dict" not in inspect.signature(original).parameters:
        raise RuntimeError("Unexpected SparseGPT hook signature.")
    random.seed(seed)
    torch.manual_seed(seed)
    model_id = f"Qwen/Qwen2.5-{size}-Instruct"
    revision_file = ROOT / f"qwen{size.lower()}_revision.json"
    if revision_file.is_file():
        revision = read(revision_file)["revision"]
    else:
        revision = AutoConfig.from_pretrained(model_id)._commit_hash
        if not revision:
            raise RuntimeError(f"Could not resolve the source checkpoint revision for {model_id}.")
        write_json(revision_file, {"model": model_id, "revision": revision})
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=torch.bfloat16).eval()
    expected = {f"model.layers.{i}.{p}" for i in range(model.config.num_hidden_layers)
                for p in PROJECTIONS}
    target_keys = {n + ".weight" for n in expected}
    protected = {k: tensor_hash(v) for k, v in model.state_dict().items() if k not in target_keys}
    seqs, stats, items = calib_data.build(cond, tokenizer, 128, 2048, seed)
    validate_calibration(seqs, stats, items, cond)

    ref_name = run_name(size, cond, seed, "wanda")
    paired = WANDA / "wanda" / ref_name / "models" / ref_name / "calib_items.json"
    if paired.exists() and read(paired) != items:
        raise ValueError(f"Calibration source items differ from {paired}")
    wanda_marker = WANDA / "wanda" / ref_name / "compression_pass.json"
    if wanda_marker.is_file() and read(wanda_marker)["run_info"]["calibration"] != stats:
        raise ValueError(f"Calibration counts differ from {wanda_marker}")
    if not paired.is_file():
        print(f"Paired Wanda item list unavailable: {paired}", flush=True)
    write_json(Path("calibration.json"), dict(stats=stats, items=items, paired_items_verified=paired.is_file(),
               paired_counts_verified=wanda_marker.is_file()))
    data = Dataset.from_dict({"input_ids": seqs, "attention_mask": [[1]*len(s) for s in seqs]})
    recipe = sg.SparseGPTModifier(targets=[TARGET], ignore=["lm_head"], sparsity=0.5,
        mask_structure="0:0", block_size=128, dampening_frac=0.01, preserve_sparsity_mask=False)
    names, audit, hashes = {}, {}, {}
    original_compress = sg.SparseGPTModifier.compress_modules

    original_calibrate = sg.SparseGPTModifier.calibrate_module
    observed = {}

    def count_inputs(modifier, module, args, output):
        inputs = args[0]
        # Qwen linear layers take [batch, tokens, features] or a single [tokens, features].
        if inputs.ndim not in (2, 3):
            raise ValueError(f"Unexpected calibration input shape: {inputs.shape}")
        batch = inputs.shape[0] if inputs.ndim == 3 else 1
        observed[module] = observed.get(module, 0) + batch
        return original_calibrate(modifier, module, args, output)

    def track(modifier):
        names.update(modifier._module_names)
        return original_compress(modifier)

    def validate(module, hessians_dict, **options):
        name = names[module].rstrip(".")
        if name not in expected or name in audit:
            raise ValueError(f"Unexpected or repeated pruning target: {name}")
        if observed.get(module) != 128:
            raise ValueError(f"{name} saw {observed.get(module, 0)} calibration samples instead of 128")
        h = hessians_dict[module]
        width = module.weight.shape[1]
        if tuple(h.shape) != (width, width):
            raise ValueError(f"Wrong Hessian shape for {name}: {h.shape}")
        ensure_finite(h, f"{name} Hessian")
        diag = h.diagonal()
        if (diag < 0).any().item() or not (diag > 0).any().item():
            raise ValueError(f"Invalid Hessian diagonal in {name}")
        dead = int((diag == 0).sum().item())
        del diag, h
        implementation = inspect.getmodule(original)
        with patch.object(implementation, "logger", StrictLogger(implementation.logger, name)):
            loss, weights = original(module=module, hessians_dict=hessians_dict, **options)
        if not math.isfinite(float(loss)):
            raise ValueError(f"Nonfinite SparseGPT reconstruction loss in {name}")
        ensure_finite(weights, name)
        # Evaluation casts to FP16; check that cast too.
        for chunk in weights.detach().reshape(-1).split(1024 * 1024):
            ensure_finite(chunk.to(torch.float16), f"{name} cast to FP16")
        zeros = weights.numel() - int(torch.count_nonzero(weights).item())
        if name.split(".")[-2] == "mlp":
            half = weights.shape[1] // 2
            if any(torch.count_nonzero(side).item() == 0 for side in (weights[:, :half], weights[:, half:])):
                raise ValueError(f"All weights in an entire input half are zero: {name}")
        fraction = zeros / weights.numel()
        # Threshold ties can produce slightly more zeros than the requested 50%.
        if not .499 <= fraction <= .501:
            raise ValueError(f"{name} has unexpected sparsity {fraction:.6f}")
        audit[name] = dict(zeros=zeros, elements=weights.numel(), loss=float(loss), dead_inputs=dead)
        hashes[name] = tensor_hash(weights)
        return loss, weights

    with (
        patch.object(sg.SparseGPTModifier, "calibrate_module", count_inputs),
        patch.object(sg.SparseGPTModifier, "compress_modules", track),
        patch.object(sg, "sparsify_weight", validate),
    ):
        oneshot(model=model, tokenizer=tokenizer, dataset=data, recipe=recipe,
                num_calibration_samples=128, max_seq_length=2048, shuffle_calibration_samples=False)
    if set(audit) != expected:
        raise ValueError(f"Missing pruning targets: {sorted(expected - set(audit))}")
    dest = Path("model").resolve()
    model.save_pretrained(dest, save_compressed=False)
    tokenizer.save_pretrained(dest)
    del model, recipe, names, observed
    gc.collect()
    torch.cuda.empty_cache()
    saved = AutoModelForCausalLM.from_pretrained(dest, dtype=torch.bfloat16).eval()
    emb, head = saved.get_input_embeddings().weight, saved.get_output_embeddings().weight
    if emb.data_ptr() != head.data_ptr():
        raise ValueError("Reloaded input embeddings and output head are untied.")
    wanted = dict(protected)
    wanted.update({name+".weight": digest for name, digest in hashes.items()})
    saved_state = saved.state_dict()
    if set(saved_state) != set(wanted):
        raise ValueError("Reloaded checkpoint has unexpected tensor keys.")
    for key, value in saved_state.items():
        if tensor_hash(value) != wanted[key]:
            raise ValueError(f"Checkpoint verification failed: {key}")
    measured = sum(a["zeros"] for a in audit.values()) / sum(a["elements"] for a in audit.values())
    write_json(Path("compression_pass.json"), dict(model=str(dest), measured_sparsity=measured,
               verified_projections=len(audit), layers=audit, protected_and_pruned_weights_verified=True))


def publish():
    rows = [read(f) for f in sorted((ROOT / "runs").glob("*/record.json"))]
    if rows:
        tmp = ROOT / "sparsegpt_results.tmp"
        with tmp.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(ROOT / "sparsegpt_results.csv")
    return len(rows)


def execute(action):
    initialize()
    with (ROOT / "study.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another SparseGPT runner is active. Use status to check progress.")
        # Reuse the exact evaluator that produced the user's 24 Wanda results.
        evaluate = runpy.run_path(str(CODE/"wanda_study.py"))["evaluate"]
        first = ROOT / "runs" / run_name(*GRID[0]) / "record.json"
        if action == "all" and not first.is_file():
            raise SystemExit("Run pilot first, then review its metrics before starting all.")
        with (ROOT/"dense_baselines.csv").open() as f:
            baselines = {r["run"]: float(r["wikitext_word_perplexity"]) for r in csv.DictReader(f)}
        for size, cond, seed in (GRID[:1] if action == "pilot" else GRID):
            folder = ROOT / "runs" / run_name(size, cond, seed)
            folder.mkdir(exist_ok=True)
            record = folder / "record.json"
            if record.exists():
                if action == "pilot":
                    print(json.dumps(read(record), indent=2))
                continue
            marker = folder / "compression_pass.json"
            if not marker.exists():
                log = folder / "compression.log"
                print(f"Compressing {folder.name}; log: {log}", flush=True)
                with log.open("a") as out:
                    subprocess.run([sys.executable, "-u", str(CODE/"sparsegpt_study.py"), "_compress",
                                    size, cond, str(seed)], cwd=folder, stdout=out,
                                   stderr=subprocess.STDOUT, check=True)
            passed = read(marker)
            print(f"Checkpoint verified: {passed['verified_projections']} projections, "
                  f"{passed['measured_sparsity']:.4%} zeros, shared table matches dense.", flush=True)
            row = dict(run=folder.name, size=size, condition=cond, seed=seed,
                       measured_sparsity=passed["measured_sparsity"])
            for task in TASKS:
                row.update(evaluate(task, passed["model"], folder))
                if task == "wikitext":
                    ppl = row["wikitext_word_perplexity"]
                    dense = baselines[{"1.5B":"qwen15b_dense_v2", "0.5B":"qwen05b_dense_v2"}[size]]
                    print(f"WikiText {ppl:.4f} | dense {dense:.4f}", flush=True)
                    if ppl < 1 or ppl > 100*dense:
                        raise RuntimeError(f"Review extreme WikiText result in {folder}. Raw metrics retained.")
            write_json(record, row)
            print(f"{publish()}/24 complete | {folder.name}", flush=True)
            if action == "pilot":
                print(json.dumps(row, indent=2))
        publish()


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "_compress":
        compress(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("action", choices=["pilot","all","status"])
        action = parser.parse_args().action
        if action == "status":
            print(f"{len(list((ROOT/'runs').glob('*/record.json')))}/24 complete | {ROOT}")
        else:
            snapshot = CODE/"sparsegpt_study.py"
            if snapshot.exists() and SCRIPT != snapshot.resolve():
                os.execv(sys.executable, [sys.executable, "-u", str(snapshot), action])
            execute(action)
