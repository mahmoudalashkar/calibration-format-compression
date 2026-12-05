"""Run from the project's WSL virtual environment. See --help."""
import argparse
import csv
import fcntl
import json
import math
import os
import runpy
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PROJECT = Path.home() / "calib"
ROOT = PROJECT / "wanda_study_v1"
SOURCE = PROJECT / "wanda-bf16-test-d4itw7ei" / "compress_bf16.py"
HERE = Path(__file__).resolve()
CONDITIONS = ("c4_plain", "c4_chat", "inst_plain", "inst_chat")
METRICS = {
    "ifeval": ("prompt_level_strict_acc", "prompt_level_loose_acc",
               "inst_level_strict_acc", "inst_level_loose_acc"),
    "arc_challenge": ("acc", "acc_norm"),
    "wikitext": ("word_perplexity", "byte_perplexity", "bits_per_byte"),
}

def save_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)

def write_csv(path, fields, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)

def init():
    if ROOT.exists():
        raise SystemExit(f"{ROOT} already exists. Use all to resume.")
    script = SOURCE.read_text()
    if "dtype=torch.bfloat16" not in script or "q_proj" not in script:
        raise SystemExit(f"Check the corrected compression script: {SOURCE}")
    with tempfile.TemporaryDirectory(dir=PROJECT) as temp:
        stage = Path(temp) / "study"
        code = stage / "code"
        dense = stage / "dense"
        for folder in (code, dense, stage / "wanda"):
            folder.mkdir(parents=True)
        for source in (SOURCE, PROJECT / "calib_data.py", HERE):
            shutil.copy2(source, code / source.name)
        # Official dense_v2 rows verified in the user's original all_runs(2).csv.
        fields = ["run", "arc_acc", "arc_acc_norm", "ifeval_inst_level_loose_acc",
                  "ifeval_inst_level_strict_acc", "ifeval_prompt_level_loose_acc",
                  "ifeval_prompt_level_strict_acc", "wikitext_bits_per_byte",
                  "wikitext_byte_perplexity", "wikitext_word_perplexity"]
        rows = [
            ("qwen05b_dense_v2", .3072,.3387,.3897,.3669,.2902,.2680,.8114,1.7549,20.2375),
            ("qwen15b_dense_v2", .4334,.4650,.5432,.4988,.4473,.4011,.7015,1.6262,13.4678),
        ]
        write_csv(dense / "baselines.csv", fields, [dict(zip(fields,r)) for r in rows])
        for run, *_ in rows:
            for kind in ("logs", "results"):
                for src in (PROJECT / kind).glob(run + "_*"):
                    dst = dense / kind / src.name
                    dst.parent.mkdir(exist_ok=True)
                    if src.is_dir():
                        shutil.copytree(src, dst)
                    else:
                        shutil.copy2(src, dst)
        save_json(stage / "protocol.json", dict(method="wanda", sparsity=.5,
                  compression_dtype="bfloat16", evaluation_dtype="float16",
                  calibration_sequences=128, sequence_length=2048, seeds=[0,1,2],
                  conditions=CONDITIONS, dense_source="all_runs(2).csv, dense_v2 rows"))
        stage.rename(ROOT)
    print(f"Created {ROOT}. Official Wanda runs completed: 0/24.")

def compress(size, cond, seed):
    import torch
    from transformers import AutoModelForCausalLM
    from llmcompressor.modifiers.pruning.wanda import base as wanda
    recipe = ROOT / "code/compress_bf16.py"
    sys.path.insert(0, str(recipe.parent))
    names, seen = {}, set()
    orig_compress = wanda.WandaPruningModifier.compress_modules
    orig_sparse = wanda.sparsify_weight
    def tracked(self, *args, **kwargs):
        names.update(self._module_names)
        return orig_compress(self, *args, **kwargs)
    def checked(module, row_scalars_dict, sparsity, prune_n, prune_m):
        s = row_scalars_dict[module]
        name = names[module].rstrip(".")
        if not torch.isfinite(s).all() or (s < 0).any() or not (s > 0).any():
            raise ValueError(f"Invalid activation statistics: {name}")
        seen.add(name)
        return orig_sparse(module, row_scalars_dict, sparsity, prune_n, prune_m)
    wanda.WandaPruningModifier.compress_modules = tracked
    wanda.sparsify_weight = checked
    model_id = f"Qwen/Qwen2.5-{size}-Instruct"
    sys.argv = [str(recipe), "--model", model_id, "--method", "wanda",
                "--condition", cond, "--seed", str(seed)]
    state = runpy.run_path(str(recipe), run_name="__main__")
    blocks = state["model"].config.num_hidden_layers
    model_path = Path(state["out_dir"]).resolve()
    del state
    proj = ("self_attn.q_proj","self_attn.k_proj","self_attn.v_proj","self_attn.o_proj",
            "mlp.gate_proj","mlp.up_proj","mlp.down_proj")
    expected = {f"model.layers.{i}.{p}" for i in range(blocks) for p in proj}
    if seen != expected:
        raise ValueError(f"Target mismatch: missing {expected-seen}, extra {seen-expected}")
    reference_model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16)
    reference = reference_model.get_input_embeddings().weight.detach()
    del reference_model
    saved = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16)
    emb, head = saved.get_input_embeddings().weight, saved.get_output_embeddings().weight
    if emb.data_ptr() != head.data_ptr() or not torch.equal(emb, reference):
        raise ValueError("Reloaded shared table failed dense comparison")
    info = json.loads((model_path / "run_info.json").read_text())
    if abs(info["measured_sparsity"] - .5) > .0001:
        raise ValueError("Unexpected measured sparsity")
    save_json(Path("compression_pass.json"), dict(model=str(model_path),
              targets=sorted(seen), shared_table_matches_dense=True, **{"run_info":info}))

def logged(cmd, folder, log):
    print(f"Starting {folder.name}: {log.name}", flush=True)
    with log.open("a") as out:
        subprocess.run(cmd, cwd=folder, stdout=out, stderr=subprocess.STDOUT, check=True)

def evaluate(task, model, folder):
    result_dir = folder / task
    result_dir.mkdir(exist_ok=True)
    marker = result_dir / "metrics.json"
    if marker.exists():
        return json.loads(marker.read_text())
    attempt = Path(tempfile.mkdtemp(prefix="attempt-", dir=result_dir))
    args = f"pretrained={model},dtype=float16"
    if task != "ifeval":
        args += ",max_length=2048"
    cmd = ["lm_eval", "--model", "hf", "--model_args", args, "--tasks", task,
           "--batch_size", "1" if task == "wikitext" else "8", "--output_path", str(attempt)]
    if task == "ifeval":
        cmd += ["--apply_chat_template", "--log_samples"]
    logged(cmd, folder, attempt / f"{task}.log")
    files = list(attempt.rglob("results*.json"))
    if len(files) != 1:
        raise ValueError(f"Expected one results JSON in {attempt}, found {files}")
    raw = json.loads(files[0].read_text())["results"][task]
    values = {}
    for metric in METRICS[task]:
        value = raw.get(metric + ",none", raw.get(metric))
        if not isinstance(value, (int,float)) or not math.isfinite(value):
            raise ValueError(f"Missing or invalid {metric}: {files[0]}")
        values[f"{task}_{metric}"] = value
    save_json(marker, values)
    return values

def grid():
    with (ROOT / "study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for size in ("1.5B", "0.5B"):
            for seed in range(3):
                for cond in CONDITIONS:
                    folder = ROOT / "wanda" / f"qwen{size.lower()}_wanda50_{cond}_s{seed}"
                    folder.mkdir(exist_ok=True)
                    if not (folder / "compression_pass.json").exists():
                        logged([sys.executable, str(ROOT/"code/wanda_study.py"), "_compress",
                                size, cond, str(seed)], folder, folder/"compression.log")
                    passed = json.loads((folder/"compression_pass.json").read_text())
                    row = dict(run=folder.name, size=size, condition=cond, seed=seed,
                               measured_sparsity=passed["run_info"]["measured_sparsity"])
                    for task in ("wikitext","ifeval","arc_challenge"):
                        row.update(evaluate(task, passed["model"], folder))
                    save_json(folder/"record.json",row)
                    records = [json.loads(p.read_text()) for p in sorted((ROOT/"wanda").glob("*/record.json"))]
                    write_csv(ROOT/"wanda_results.csv",row.keys(),records)
                    print(f"{len(records)}/24 recorded | {folder.name}", flush=True)

if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "_compress":
        compress(*sys.argv[2:])
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("action", choices=["init","all"])
        if parser.parse_args().action == "init":
            init()
        else:
            grid()
