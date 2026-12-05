"""Run the paired Qwen AWQ W4A16 study in the existing ~/calib WSL environment."""
import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
import random
import runpy
import shutil
import subprocess
import sys
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

PROJECT = Path.home() / "calib"
SPARSE = PROJECT / "sparsegpt_study_v1"
ROOT = PROJECT / "awq_study_v2"
CODE = ROOT / "code"
SELF = Path(__file__).resolve()
SIZES = ("1.5B", "0.5B")
CONDITIONS = ("c4_plain", "c4_chat", "inst_plain", "inst_chat")
GRID = [(size, cond, seed) for size in SIZES for seed in range(3) for cond in CONDITIONS]
TASKS = ("wikitext", "ifeval", "arc_challenge")
PROJS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
         "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
TARGET = r"re:^model\.layers\.\d+\.(?:self_attn\.(?:q|k|v|o)_proj|mlp\.(?:gate|up|down)_proj)$"
PACKAGES = ("torch", "llmcompressor", "compressed-tensors", "transformers", "datasets", "lm_eval")


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def run_name(key, method):
    size, condition, seed = key
    return f"qwen{size.lower()}_{method}_{condition}_s{seed}"


def folder(key):
    return ROOT / "runs" / run_name(key, "awq4")


def sparse_folder(key):
    return SPARSE / "runs" / run_name(key, "sparsegpt50")


def predecessor_count():
    count = 0
    for key in GRID:
        path = sparse_folder(key) / "record.json"
        if path.is_file():
            record = read(path)
            if (record.get("size"), record.get("condition"), record.get("seed")) != key:
                raise ValueError(f"Wrong SparseGPT record: {path}")
            count += 1
    return count


def wait_for_sparsegpt():
    previous = None
    while True:
        count = predecessor_count()
        if count != previous:
            print(f"SparseGPT {count}/24 complete", flush=True)
            previous = count
        if count == len(GRID):
            # The last record precedes the final CSV publication and lock release.
            with (SPARSE / "study.lock").open("rb") as lock:
                fcntl.flock(lock, fcntl.LOCK_SH)
                return
        time.sleep(60)


def protocol():
    installed = {p: version(p) for p in PACKAGES}
    if installed["llmcompressor"].split("+")[0] != "0.14.0":
        raise RuntimeError("This runner requires the existing llmcompressor 0.14.0 environment.")
    if installed != read(SPARSE / "protocol.json")["package_versions"]:
        raise RuntimeError("Package versions differ from the SparseGPT study. Activate ~/calib/.venv.")
    return dict(method="AWQ", scheme="W4A16_ASYM", group_size=128, targets=TARGET,
                calibration_dtype="bfloat16", evaluation_dtype="float16", sequences=128,
                max_length=2048, sizes=SIZES, conditions=CONDITIONS, seeds=[0, 1, 2],
                awq_cache_device="cpu", duo_scaling=False,
                smoothing=["input_layernorm->q,k,v", "post_attention_layernorm->gate,up",
                           "up_proj->down_proj"], package_versions=installed)


def initialize():
    data = protocol()
    if not shutil.which("lm_eval"):
        raise RuntimeError("lm_eval missing from PATH. Activate ~/calib/.venv.")
    sources = {f: SPARSE / "code" / f for f in ("wanda_study.py", "calib_data.py")}
    sources["awq_study.py"] = SELF
    sources["dense_baselines.csv"] = SPARSE / "dense_baselines.csv"
    data["source_sha256"] = {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in sources.items()}
    if CODE.exists():
        if read(CODE / "protocol.json") != json.loads(json.dumps(data)):
            raise RuntimeError("Code or protocol differs from the saved AWQ study.")
        for name, expected in data["source_sha256"].items():
            if hashlib.sha256((CODE / name).read_bytes()).hexdigest() != expected:
                raise RuntimeError(f"Saved study code changed: {name}")
    else:
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            stage = Path(tmp) / "code"
            stage.mkdir()
            for name, src in sources.items():
                shutil.copyfile(src, stage / name)
            save(stage / "protocol.json", data)
            stage.rename(CODE)
    (ROOT / "runs").mkdir(exist_ok=True)


def recipe():
    import torch
    from llmcompressor.modifiers.transform.awq import AWQModifier
    from llmcompressor.modifiers.transform.awq.mappings import AWQMapping
    from llmcompressor.modifiers.quantization import QuantizationModifier
    # Qwen2 uses grouped-query attention: v_proj and o_proj have unequal channel counts.
    # All seven projections are quantized; only dimension-compatible pairs are smoothed.
    mappings = [
        AWQMapping("re:.*input_layernorm$", ["re:.*q_proj$", "re:.*k_proj$", "re:.*v_proj$"]),
        AWQMapping("re:.*post_attention_layernorm$", ["re:.*gate_proj$", "re:.*up_proj$"]),
        AWQMapping("re:.*up_proj$", ["re:.*down_proj$"]),
    ]
    return [AWQModifier(mappings=mappings, offload_device=torch.device("cpu"), duo_scaling=False),
            QuantizationModifier(targets=[TARGET], ignore=["lm_head"], scheme="W4A16_ASYM")]


def tensor_digest(tensor, dtype=None):
    import torch
    digest = hashlib.sha256()
    for part in tensor.detach().reshape(-1).split(1024 * 1024):
        part = part.cpu()
        if dtype is not None:
            part = part.to(dtype)
        digest.update(part.contiguous().view(torch.uint8).numpy())
    return digest.hexdigest()


def paired_calibration(key, tokenizer):
    import calib_data
    size, condition, seed = key
    seqs, stats, items = calib_data.build(condition, tokenizer, 128, 2048, seed)
    ref = read(sparse_folder(key) / "calibration.json")
    lengths = [len(s) for s in seqs]
    if (len(lengths) != 128 or min(lengths) < 1 or max(lengths) > 2048 or
            sum(lengths) != stats["total_tokens"] or stats != ref["stats"] or items != ref["items"]):
        raise ValueError(f"AWQ calibration differs from the paired SparseGPT draw: {key}")
    return seqs, stats, items


def trim_replay_output(module, args, output):
    return output[0] if isinstance(output, tuple) else output


def install_streamed_replay():
    import inspect
    from functools import wraps
    from llmcompressor.modifiers.transform.awq import AWQModifier

    original = AWQModifier._run_samples
    source = " ".join(inspect.getsource(inspect.unwrap(original)).split())
    if ("outputs = [module(**batch) for batch in batch_iter]" not in source
            or "output[0] if isinstance(output, tuple) else output" not in source):
        raise RuntimeError("Unrecognized AWQ replay implementation. Inspect _run_samples before proceeding.")

    @wraps(original)
    def replay(self, module):
        # Discard unused attention weights as soon as each replayed batch returns.
        handle = module.register_forward_hook(trim_replay_output)
        try:
            return original(self, module)
        finally:
            handle.remove()

    AWQModifier._run_samples = replay

    # Pinning is only a transfer-speed optimisation. Under WSL, pinning the
    # cached down_proj inputs (128 x 2048 x 8960 BF16, about 4.7 GB for 1.5B)
    # fails with cuMemHostAlloc out of memory. Without pinning, the cache uses
    # ordinary (blocking) copies; the values used by AWQ are identical.
    from llmcompressor.pipelines.cache import IntermediatesCache
    from llmcompressor.modifiers.transform.awq import base as awq_base
    smoothing = " ".join(inspect.getsource(inspect.unwrap(awq_base.AWQModifier._apply_smoothing)).split())
    if "cache.pin_memory(batch_index)" not in smoothing:
        raise RuntimeError("Unrecognized AWQ smoothing implementation. Inspect _apply_smoothing before proceeding.")
    IntermediatesCache.pin_memory = lambda self, batch_index, input_names=None: None


def compress(key, stage):
    import torch
    install_streamed_replay()
    from datasets import Dataset
    from llmcompressor import oneshot
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 CUDA unavailable.")
    size, condition, seed = key
    random.seed(seed)
    torch.manual_seed(seed)
    ref = read(SPARSE / f"qwen{size.lower()}_revision.json")
    model_id = f"Qwen/Qwen2.5-{size}-Instruct"
    if ref["model"] != model_id or not ref["revision"]:
        raise ValueError(f"Invalid paired dense model revision: {ref}")
    tok = AutoTokenizer.from_pretrained(model_id, revision=ref["revision"])
    seqs, stats, items = paired_calibration(key, tok)
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=ref["revision"],
                                                dtype=torch.bfloat16).eval()
    shapes = {}
    norms = {}
    for index, block in enumerate(model.model.layers):
        prefix = f"model.layers.{index}."
        for projection in PROJS:
            name = prefix + projection
            layer = model.get_submodule(name)
            if not isinstance(layer, torch.nn.Linear) or layer.in_features % 128:
                raise ValueError(f"Unexpected projection: {name}")
            shapes[name] = [layer.out_features, layer.in_features]
        norms[prefix + "input_layernorm.weight"] = tensor_digest(block.input_layernorm.weight)
    emb = model.get_input_embeddings().weight
    if emb.data_ptr() != model.get_output_embeddings().weight.data_ptr():
        raise ValueError("Dense Qwen embedding and output head are untied.")
    info = dict(**ref, shapes=shapes, norms=norms, embedding_bf16=tensor_digest(emb),
                embedding_fp16=tensor_digest(emb, torch.float16),
                prompt_ids=seqs[0][:16], stats=stats, items=items)
    save(stage / "calibration.json", info)
    dataset = Dataset.from_dict({"input_ids": seqs, "attention_mask": [[1]*len(s) for s in seqs]})
    path = stage / "model"
    oneshot(model=model, tokenizer=tok, dataset=dataset, recipe=recipe(),
            num_calibration_samples=128, max_seq_length=2048, shuffle_calibration_samples=False,
            output_dir=str(path), save_compressed=True)
    tok.save_pretrained(path)


def validate_config(config):
    qc = config["quantization_config"]
    groups = qc["config_groups"]
    if qc["quant_method"] != "compressed-tensors" or not groups:
        raise ValueError("Missing compressed-tensors quantization configuration.")
    for group in groups.values():
        w = group["weights"]
        if ((w["num_bits"], w["group_size"], w["symmetric"], w["type"]) != (4, 128, False, "int")
                or group.get("input_activations") or group.get("output_activations")):
            raise ValueError(f"Unexpected saved W4A16 scheme: {group}")


def verify(stage):
    import torch
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM
    path = stage / "model"
    info = read(stage / "calibration.json")
    shapes = info["shapes"]
    validate_config(read(path / "config.json"))
    packed, scales, zero_points, changed_norms = set(), set(), set(), []
    shared_table_found = False
    for shard in sorted(path.glob("*.safetensors")):
        with safe_open(str(shard), framework="pt", device="cpu") as tensors:
            for key in tensors.keys():
                name, _, kind = key.rpartition(".")
                if key in ("model.embed_tokens.weight", "lm_head.weight"):
                    t = tensors.get_tensor(key)
                    if tensor_digest(t, torch.bfloat16) != info["embedding_bf16"]:
                        raise ValueError(f"Saved shared table differs from the dense checkpoint: {key}")
                    shared_table_found = True
                elif kind == "weight_packed":
                    rows, cols = shapes[name]
                    t = tensors.get_slice(key)
                    if t.get_dtype() != "I32" or math.prod(t.get_shape()) * 8 != rows * cols:
                        raise ValueError(f"Wrong packed INT4 layout: {key}")
                    packed.add(name)
                elif kind == "weight_scale":
                    rows, cols = shapes[name]
                    t = tensors.get_tensor(key)
                    if (list(t.shape) != [rows, cols//128] or not torch.isfinite(t).all().item()
                            or (t <= 0).any().item()):
                        raise ValueError(f"Invalid per-group quantization scales: {key}")
                    scales.add(name)
                elif kind in ("weight_zero_point", "weight_zero_point_packed"):
                    zero_points.add(name)
                elif key in info["norms"]:
                    t = tensors.get_tensor(key)
                    if not torch.isfinite(t).all().item():
                        raise ValueError(f"Nonfinite AWQ smoothing parameter: {key}")
                    if tensor_digest(t, torch.bfloat16) != info["norms"][key]:
                        changed_norms.append(key)
    if any(actual != set(shapes) for actual in (packed, scales, zero_points)):
        raise ValueError(f"Packed weights/scales/zero points: {len(packed)}/{len(scales)}/{len(zero_points)}; expected {len(shapes)}")
    if not shared_table_found:
        raise ValueError("No dense embedding/output table found in checkpoint.")
    if not changed_norms:
        raise ValueError("No input-layer normalization weight changed; review whether AWQ smoothing ran.")
    saved = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float16,
                                                device_map={"":"cuda:0"}).eval()
    emb = saved.get_input_embeddings().weight
    if emb.data_ptr() != saved.get_output_embeddings().weight.data_ptr():
        raise ValueError("Reloaded embedding and output head are untied.")
    if tensor_digest(emb, torch.float16) != info["embedding_fp16"]:
        raise ValueError("Reloaded embedding differs from the dense model in evaluation precision.")
    with torch.inference_mode():
        ids = torch.tensor([info["prompt_ids"]], device=emb.device)
        logits = saved(input_ids=ids, use_cache=False).logits
        if not torch.isfinite(logits).all().item():
            raise ValueError("Nonfinite logits from reloaded checkpoint.")
    save(stage / "verified.json", dict(projections=len(packed), changed_input_norms=len(changed_norms),
                                      shared_table_verified=True, finite_forward=True, scheme="W4A16_ASYM"))


def child(args, work, log):
    with log.open("a") as out:
        result = subprocess.run([sys.executable, "-u", str(CODE/"awq_study.py"), *args],
                                cwd=work, stdout=out, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"Stage failed (exit {result.returncode}). See {log}")


def publish():
    rows = [read(folder(key)/"record.json") for key in GRID if (folder(key)/"record.json").exists()]
    if rows:
        path = ROOT/"awq_results.csv"
        tmp = path.with_suffix(".tmp")
        with tmp.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(path)
    return len(rows)


def run_all():
    evaluator = runpy.run_path(str(CODE / "wanda_study.py"))
    with (CODE/"dense_baselines.csv").open() as f:
        baselines = {r["run"]: float(r["wikitext_word_perplexity"]) for r in csv.DictReader(f)}
    publish()
    for key in GRID:
        run = folder(key)
        run.mkdir(exist_ok=True)
        if (run/"record.json").is_file():
            continue
        print(f"Starting {run.name}", flush=True)
        bundle = run/"checkpoint"
        if not bundle.exists():
            with tempfile.TemporaryDirectory(dir=run, prefix="building-") as tmp:
                stage = Path(tmp)/"bundle"
                stage.mkdir()
                size, cond, seed = key
                print(f"Quantizing and verifying | {run/'compression.log'}", flush=True)
                child(["_compress", size, cond, str(seed), str(stage)], run, run/"compression.log")
                child(["_verify", str(stage)], run, run/"compression.log")
                stage.rename(bundle)
        checks = read(bundle/"verified.json")
        size, cond, seed = key
        row = dict(run=run.name, size=size, condition=cond, seed=seed, method="awq",
                   weight_bits=4, group_size=128, verified_projections=checks["projections"])
        for task in TASKS:
            metrics = evaluator["evaluate"](task, str(bundle/"model"), run)
            for metric in evaluator["METRICS"][task]:
                value = metrics[f"{task}_{metric}"]
                if not math.isfinite(value) or (task != "wikitext" and not 0 <= value <= 1):
                    raise ValueError(f"Invalid {task} metric in {run}")
            row.update(metrics)
            if task == "wikitext":
                ppl = row["wikitext_word_perplexity"]
                dense = baselines[{"1.5B":"qwen15b_dense_v2","0.5B":"qwen05b_dense_v2"}[size]]
                print(f"WikiText {ppl:.4f} | dense {dense:.4f}", flush=True)
                if not 1 <= ppl <= 100*dense:
                    raise ValueError(f"Inspect extreme WikiText score in {run}; raw metrics retained.")
        save(run/"record.json", row)
        print(f"{publish()}/24 AWQ runs complete | {run.name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("queue", "status"))
    action = parser.parse_args().action
    if action == "status":
        print(f"AWQ {sum((folder(k)/'record.json').is_file() for k in GRID)}/24 complete")
        return
    if not (SPARSE/"protocol.json").is_file():
        raise SystemExit(f"Cannot find the paired SparseGPT study at {SPARSE}")
    ROOT.mkdir(exist_ok=True)
    with (ROOT/"queue.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("An AWQ queue is already running.")
        initialize()
        # Construct the real recipe on CPU now; leave the GPU to the active SparseGPT job.
        subprocess.run([sys.executable, str(CODE/"awq_study.py"), "_check"],
                       env={**os.environ, "CUDA_VISIBLE_DEVICES":""}, check=True)
        print("AWQ recipe preflight passed. Waiting for all 24 SparseGPT records.", flush=True)
        wait_for_sparsegpt()
        run_all()


if __name__ == "__main__":
    if sys.argv[1:] == ["_check"]:
        install_streamed_replay()
        recipe()
    elif len(sys.argv) == 6 and sys.argv[1] == "_compress":
        compress((sys.argv[2], sys.argv[3], int(sys.argv[4])), Path(sys.argv[5]))
    elif len(sys.argv) == 3 and sys.argv[1] == "_verify":
        verify(Path(sys.argv[2]))
    else:
        main()
