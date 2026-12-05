"""GPTQ W4A16 study, paired with the SparseGPT and AWQ calibration draws.

Run inside ~/calib with the project virtual environment active:

  python gptq_study.py status   show progress (GPTQ and AWQ)
  python gptq_study.py queue    wait until the AWQ queue has finished all 24 runs,
                                then run all 24 GPTQ experiments
  python gptq_study.py pilot    run only the first experiment now
  python gptq_study.py all      run all remaining experiments now

`pilot` and `all` refuse to start while the AWQ or SparseGPT runner is active,
so two jobs never share the GPU. Every action is resumable: finished steps
(verified checkpoint, each benchmark, the final record) are skipped on restart.

Protocol (identical to the AWQ study except for the method):
  GPTQ, W4A16_ASYM (4-bit integer weights, asymmetric, group size 128, no
  activation quantization), block size 128, dampening 0.01, static activation
  ordering (library default; no g_idx in the checkpoint), one module at a time
  (batched_quantization=None), eager PyTorch kernels (Triton disabled),
  BF16 compression, FP16 evaluation, 128 x 2,048-token calibration sequences,
  the 7 attention/MLP projections of every block (never lm_head or embeddings).
"""
import argparse
import csv
import fcntl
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
import time
from importlib.metadata import version
from pathlib import Path

PROJECT = Path(os.environ.get("CALIB_PROJECT", Path.home() / "calib"))
SPARSE = PROJECT / "sparsegpt_study_v1"
AWQ = PROJECT / "awq_study_v2"
ROOT = PROJECT / "gptq_study_v1"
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

BITS, GROUP, BLOCK, DAMP = 4, 128, 128, 0.01
NSAMPLES, SEQLEN = 128, 2048
PROMPT_TOKENS = 32                  # dense-vs-quantized next-token agreement check
MIN_TOP1_AGREEMENT = 0.25           # a broken model agrees on almost nothing
MAX_PPL_RATIO = 3.0                 # W4 GPTQ should stay far below 3x dense perplexity
MIN_FREE_GPU_GIB = 4.0              # GPTQ peak on the 1.5B model is roughly 3 GiB
MIN_FREE_RAM_GIB = {"1.5B": 4.5, "0.5B": 2.5}
QUANT_KINDS = ("weight_packed", "weight_scale", "weight_zero_point", "weight_shape", "weight_g_idx")

# Environment for the compression/verification child processes.
CHILD_ENV = {
    "CT_ENFORCE_EAGER": "1",                     # compressed-tensors: eager PyTorch kernels
    "LLMCOMPRESSOR_DISABLE_GPTQ_TRITON": "1",    # GPTQ block update: eager PyTorch kernel
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "TOKENIZERS_PARALLELISM": "false",
}


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------
def read(path):
    return json.loads(Path(path).read_text())


def save(path, data):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def run_name(key, method):
    size, condition, seed = key
    return f"qwen{size.lower()}_{method}_{condition}_s{seed}"


def folder(key):
    return ROOT / "runs" / run_name(key, "gptq4")


def sparse_folder(key):
    return SPARSE / "runs" / run_name(key, "sparsegpt50")


def awq_folder(key):
    return AWQ / "runs" / run_name(key, "awq4")


def lock_held(path):
    """True if another process holds an exclusive lock on `path`."""
    path = Path(path)
    if not path.exists():
        return False
    with path.open("rb") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(handle, fcntl.LOCK_UN)
    return False


def gpu_jobs_running():
    busy = []
    if lock_held(AWQ / "queue.lock"):
        busy.append("AWQ (awq_study_v2.py)")
    if lock_held(SPARSE / "study.lock"):
        busy.append("SparseGPT (sparsegpt_study.py)")
    return busy


def count_records(folder_fn):
    return sum((folder_fn(key) / "record.json").is_file() for key in GRID)


def mem_available_gib():
    with open("/proc/meminfo") as handle:
        for line in handle:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024 ** 2
    return float("inf")


def tensor_digest(tensor, dtype=None):
    import torch
    digest = hashlib.sha256()
    for part in tensor.detach().reshape(-1).split(1024 * 1024):
        part = part.cpu()
        if dtype is not None:
            part = part.to(dtype)
        digest.update(part.contiguous().view(torch.uint8).numpy())
    return digest.hexdigest()


def ensure_finite(tensor, label):
    import torch
    for part in tensor.detach().reshape(-1).split(1024 * 1024):
        if not torch.isfinite(part).all().item():
            raise ValueError(f"NaN/Inf in {label}")


# ----------------------------------------------------------------------------
# Protocol and study folder
# ----------------------------------------------------------------------------
def protocol():
    installed = {p: version(p) for p in PACKAGES}
    if installed["llmcompressor"].split("+")[0] != "0.14.0":
        raise RuntimeError("This runner was written and tested for llmcompressor 0.14.0.")
    if installed != read(SPARSE / "protocol.json")["package_versions"]:
        raise RuntimeError("Package versions differ from the SparseGPT study. Activate ~/calib/.venv.")
    return dict(method="GPTQ", scheme="W4A16_ASYM", num_bits=BITS, group_size=GROUP,
                symmetric=False, actorder="static", block_size=BLOCK, dampening_frac=DAMP,
                batched_quantization=None, kernels="eager (CT_ENFORCE_EAGER, GPTQ Triton disabled)",
                targets=TARGET, ignore=["lm_head"], calibration_dtype="bfloat16",
                evaluation_dtype="float16", sequences=NSAMPLES, max_length=SEQLEN,
                sizes=SIZES, conditions=CONDITIONS, seeds=[0, 1, 2],
                pairing="calibration items, token counts and model revision identical to SparseGPT",
                package_versions=installed)


def initialize():
    for key in GRID:
        if not (sparse_folder(key) / "calibration.json").is_file():
            raise RuntimeError(f"Missing paired SparseGPT calibration record: {sparse_folder(key)}")
    for size in SIZES:
        if not (SPARSE / f"qwen{size.lower()}_revision.json").is_file():
            raise RuntimeError(f"Missing SparseGPT revision record for {size}.")
    if not shutil.which("lm_eval"):
        raise RuntimeError("lm_eval is missing from PATH. Activate ~/calib/.venv.")
    data = protocol()
    sources = {name: SPARSE / "code" / name for name in ("wanda_study.py", "calib_data.py")}
    sources["gptq_study.py"] = SELF
    sources["dense_baselines.csv"] = SPARSE / "dense_baselines.csv"
    data["source_sha256"] = {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in sources.items()}
    ROOT.mkdir(exist_ok=True)
    if CODE.exists():
        same = read(CODE / "protocol.json") == json.loads(json.dumps(data)) and all(
            hashlib.sha256((CODE / name).read_bytes()).hexdigest() == digest
            for name, digest in data["source_sha256"].items())
        if not same:
            if count_records(folder) == 0:
                raise RuntimeError(
                    "The script or its inputs changed since the study folder was created. "
                    f"No GPTQ run has finished yet, so it is safe to run:  rm -rf {CODE}  "
                    "and start again.")
            raise RuntimeError("The script or its inputs changed after GPTQ runs were recorded. "
                               "Restore the original script; do not mix protocols in one study.")
    else:
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            stage = Path(tmp) / "code"
            stage.mkdir()
            for name, src in sources.items():
                shutil.copyfile(src, stage / name)
            save(stage / "protocol.json", data)
            stage.rename(CODE)
    (ROOT / "runs").mkdir(exist_ok=True)


# ----------------------------------------------------------------------------
# Recipe and its pre-flight check (runs on CPU, does not touch the GPU)
# ----------------------------------------------------------------------------
def recipe():
    from compressed_tensors.quantization import ActivationOrdering
    from llmcompressor.modifiers.gptq import GPTQModifier
    return GPTQModifier(targets=[TARGET], ignore=["lm_head"], scheme="W4A16_ASYM",
                        block_size=BLOCK, dampening_frac=DAMP,
                        actorder=ActivationOrdering.STATIC, batched_quantization=None)


def check_weight_args(args, where):
    actorder = getattr(args.actorder, "value", args.actorder)
    strategy = getattr(args.strategy, "value", args.strategy)
    kind = getattr(args.type, "value", args.type)
    if (args.num_bits, args.group_size, args.symmetric, strategy, kind) != (BITS, GROUP, False, "group", "int") \
            or actorder not in ("static", "weight") or args.dynamic:
        raise ValueError(f"Unexpected GPTQ weight quantization arguments ({where}): {args}")


def preflight():
    import llmcompressor.modifiers.gptq.base as gb
    modifier = recipe()
    config = modifier.resolve_quantization_config()
    if not config.config_groups:
        raise ValueError("Recipe resolved to no quantization groups.")
    for scheme in config.config_groups.values():
        check_weight_args(scheme.weights, "recipe")
        if scheme.input_activations is not None or scheme.output_activations is not None:
            raise ValueError("Recipe unexpectedly quantizes activations.")
    for attribute in ("prepare_batch", "quantize_weight"):
        if not callable(getattr(gb, attribute, None)):
            raise RuntimeError(f"llmcompressor GPTQ internals changed: missing {attribute}")
    if not callable(getattr(gb.GPTQModifier, "compress_module_list", None)):
        raise RuntimeError("llmcompressor GPTQ internals changed: missing compress_module_list")
    wanted = {"weights", "hessians", "scale", "zero_point", "global_scale", "quant_args"}
    if not wanted <= set(inspect.signature(gb.quantize_weight).parameters):
        raise RuntimeError("llmcompressor GPTQ internals changed: quantize_weight signature")
    print("GPTQ recipe preflight passed (W4A16_ASYM, group 128, static actorder).", flush=True)


# ----------------------------------------------------------------------------
# Quantization with safeguards (runs inside the compression child process)
# ----------------------------------------------------------------------------
def quantize_and_save(model, tokenizer, seqs, expected, out_dir, nsamples=NSAMPLES, seqlen=SEQLEN):
    """Run GPTQ through llmcompressor with checks at every step; return the audit.

    Checks per projection: it is an expected target and is quantized once; it
    saw exactly `nsamples` calibration sequences; its Hessian is finite with a
    valid diagonal; its scales are finite, positive and representable in FP16;
    its zero points are integers in the INT4 range; GPTQ did NOT fall back to
    round-to-nearest; the result is finite, FP16-safe and lies exactly on the
    4-bit grid defined by the saved scales and zero points.
    """
    from unittest.mock import patch
    import torch
    from datasets import Dataset
    from compressed_tensors.quantization.utils import calculate_range
    from llmcompressor import oneshot
    import llmcompressor.modifiers.gptq.base as gb

    names, audit, pending = {}, {}, {}
    original_compress_list = gb.GPTQModifier.compress_module_list
    original_prepare = gb.prepare_batch
    original_quantize = gb.quantize_weight
    quantize_signature = inspect.signature(original_quantize)

    def compress_list(modifier, module_list):
        names.update(modifier._module_names)
        return original_compress_list(modifier, module_list)

    def prepare(batch, batch_qparams, hessians_by_module, num_samples_by_module):
        if len(batch) != 1:
            raise RuntimeError(f"Expected one module per GPTQ batch, got {len(batch)}")
        if pending:
            raise RuntimeError("Internal check: previous module was not quantized")
        module = batch[0]
        name = names.get(module)
        if name not in expected or name in audit:
            raise ValueError(f"Unexpected or repeated GPTQ target: {name}")
        seen = int(round(float(num_samples_by_module[module].item())))
        if seen != nsamples:
            raise ValueError(f"{name} saw {seen} calibration sequences instead of {nsamples}")
        rows, cols = module.weight.shape
        hessian = hessians_by_module[module]
        if tuple(hessian.shape) != (cols, cols):
            raise ValueError(f"Wrong Hessian shape for {name}: {tuple(hessian.shape)}")
        ensure_finite(hessian, f"{name} Hessian")
        diag = hessian.diagonal()
        if (diag < 0).any().item() or not (diag > 0).any().item():
            raise ValueError(f"Invalid Hessian diagonal in {name}")
        dead = int((diag == 0).sum().item())
        del diag, hessian
        scale = batch_qparams[0]["scale"]
        zero = batch_qparams[0]["zero_point"]
        if tuple(scale.shape) != (rows, cols // GROUP) or tuple(zero.shape) != (rows, cols // GROUP):
            raise ValueError(f"Unexpected qparam shapes in {name}: {tuple(scale.shape)}, {tuple(zero.shape)}")
        ensure_finite(scale, f"{name} scales")
        if (scale <= 0).any().item():
            raise ValueError(f"Non-positive quantization scale in {name}")
        half = scale.to(torch.float16)
        if not torch.isfinite(half).all().item() or (half <= 0).any().item():
            raise ValueError(f"Scales of {name} are not representable in FP16 (evaluation precision)")
        zero_f = zero.float()
        if (zero_f != zero_f.round()).any().item() or zero_f.min().item() < -8 or zero_f.max().item() > 7:
            raise ValueError(f"Zero points of {name} are not integers in [-8, 7]")
        pending.update(name=name, dead=dead)
        return original_prepare(batch, batch_qparams, hessians_by_module, num_samples_by_module)

    def quantize(*args, **kwargs):
        bound = quantize_signature.bind(*args, **kwargs)
        bound.apply_defaults()
        params = bound.arguments
        if not pending:
            raise RuntimeError("Internal check: quantize_weight called without a prepared module")
        name, dead = pending.pop("name"), pending.pop("dead")
        check_weight_args(params["quant_args"], name)
        if params["global_scale"] is not None:
            raise ValueError(f"Unexpected global scale for {name}")
        if params["blocksize"] != BLOCK or abs(float(params["percdamp"]) - DAMP) > 1e-12:
            raise ValueError(f"Unexpected GPTQ block size or dampening for {name}")
        scale, zero, quant_args = params["scale"], params["zero_point"], params["quant_args"]
        quantized, losses, used_rtn = original_quantize(*bound.args, **bound.kwargs)
        if bool(used_rtn.any().item()):
            raise RuntimeError(f"Hessian inversion failed for {name}: GPTQ would silently fall back "
                               "to round-to-nearest. Stopped instead.")
        if not torch.isfinite(losses).all().item():
            raise ValueError(f"Non-finite GPTQ loss for {name}")
        ensure_finite(quantized, name)
        if quantized.abs().max().item() >= 65504:
            raise ValueError(f"Quantized weights of {name} overflow FP16")
        # Every weight must lie on the 4-bit grid of its (original-order) group.
        q = quantized[0].float()
        s = scale[0].to(q.device).float().repeat_interleave(GROUP, dim=1)
        z = zero[0].to(q.device).float().repeat_interleave(GROUP, dim=1)
        levels = q / s + z
        del s, z
        rounded = levels.round()
        grid_dev = (levels - rounded).abs().max().item()
        q_min, q_max = (float(v) for v in calculate_range(quant_args, "cpu"))
        lo, hi = rounded.min().item(), rounded.max().item()
        del levels, rounded, q
        if grid_dev > 0.1 or lo < q_min or hi > q_max:
            raise ValueError(f"{name} is not on the INT4 grid (max deviation {grid_dev:.4f}, "
                             f"levels {lo}..{hi})")
        audit[name] = dict(loss=float(losses[0].item()), dead_inputs=dead, grid_deviation=grid_dev)
        return quantized, losses, used_rtn

    data = Dataset.from_dict({"input_ids": seqs, "attention_mask": [[1] * len(s) for s in seqs]})
    with (patch.object(gb.GPTQModifier, "compress_module_list", compress_list),
          patch.object(gb, "prepare_batch", prepare),
          patch.object(gb, "quantize_weight", quantize)):
        oneshot(model=model, tokenizer=tokenizer, dataset=data, recipe=recipe(),
                num_calibration_samples=nsamples, max_seq_length=seqlen,
                shuffle_calibration_samples=False, output_dir=str(out_dir), save_compressed=True)
    if pending:
        raise RuntimeError("Internal check: a prepared module was never quantized")
    if set(audit) != set(expected):
        missing = sorted(set(expected) - set(audit))
        raise ValueError(f"GPTQ did not quantize every projection; missing {len(missing)}: {missing[:5]}")
    return audit


def dense_reference(model, expected, prompt):
    """Hashes of every tensor GPTQ must not change, plus dense next-token predictions."""
    import torch
    target_keys = {name + ".weight" for name in expected}
    protected = {key: tensor_digest(value) for key, value in model.state_dict().items()
                 if key not in target_keys}
    with torch.inference_mode():
        ids = torch.tensor([prompt], device=next(model.parameters()).device)
        top1 = model(input_ids=ids, use_cache=False).logits[0].argmax(-1).tolist()
    return protected, top1


def projection_shapes(model):
    import torch
    shapes = {}
    for index in range(model.config.num_hidden_layers):
        for projection in PROJS:
            name = f"model.layers.{index}.{projection}"
            layer = model.get_submodule(name)
            if not isinstance(layer, torch.nn.Linear) or layer.in_features % GROUP:
                raise ValueError(f"Unexpected projection: {name}")
            shapes[name] = [layer.out_features, layer.in_features]
    return shapes


def paired_calibration(key, tokenizer):
    import calib_data
    size, condition, seed = key
    seqs, stats, items = calib_data.build(condition, tokenizer, NSAMPLES, SEQLEN, seed)
    ref = read(sparse_folder(key) / "calibration.json")
    lengths = [len(s) for s in seqs]
    if (len(lengths) != NSAMPLES or min(lengths) < 1 or max(lengths) > SEQLEN
            or sum(lengths) != stats["total_tokens"] or stats != ref["stats"] or items != ref["items"]):
        raise ValueError(f"GPTQ calibration differs from the paired SparseGPT draw: {key}")
    return seqs, stats, items


def compress(key, stage):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    size, condition, seed = key
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A BF16-capable CUDA GPU is required.")
    free, _ = torch.cuda.mem_get_info()
    if free / 1024 ** 3 < MIN_FREE_GPU_GIB:
        raise RuntimeError(f"Only {free / 1024 ** 3:.1f} GiB of GPU memory is free (need {MIN_FREE_GPU_GIB}). "
                           "Close other GPU programs and make sure no other experiment is running.")
    if mem_available_gib() < MIN_FREE_RAM_GIB[size]:
        raise RuntimeError(f"Only {mem_available_gib():.1f} GiB of RAM is available in WSL "
                           f"(need {MIN_FREE_RAM_GIB[size]}). Close other programs and retry.")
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
    emb = model.get_input_embeddings().weight
    if emb.data_ptr() != model.get_output_embeddings().weight.data_ptr():
        raise ValueError("Dense Qwen embedding and output head are untied.")
    shapes = projection_shapes(model)
    prompt = seqs[0][:PROMPT_TOKENS]
    protected, top1 = dense_reference(model, shapes, prompt)
    save(stage / "calibration.json", dict(
        **ref, shapes=shapes, protected=protected, embedding_fp16=tensor_digest(emb, torch.float16),
        prompt_ids=prompt, dense_top1=top1, stats=stats, items=items))
    started = time.time()
    audit = quantize_and_save(model, tok, seqs, set(shapes), stage / "model")
    tok.save_pretrained(stage / "model")
    save(stage / "gptq_audit.json", dict(seconds=round(time.time() - started, 1), layers=audit))
    print(f"GPTQ quantized {len(audit)} projections in {time.time() - started:.0f} s", flush=True)


# ----------------------------------------------------------------------------
# Independent verification of the saved checkpoint (separate child process)
# ----------------------------------------------------------------------------
def validate_config(config):
    qc = config.get("quantization_config") or {}
    groups = qc.get("config_groups") or {}
    if qc.get("quant_method") != "compressed-tensors" or not groups:
        raise ValueError("Missing compressed-tensors quantization configuration.")
    for group in groups.values():
        w = group.get("weights") or {}
        if ((w.get("num_bits"), w.get("group_size"), w.get("symmetric"), w.get("type"), w.get("strategy"))
                != (BITS, GROUP, False, "int", "group")
                or w.get("actorder") not in (None, "static", "weight")
                or group.get("input_activations") or group.get("output_activations")):
            raise ValueError(f"Unexpected saved W4A16 scheme: {group}")


def verify(stage, device="cuda:0"):
    import torch
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM
    path = stage / "model"
    info = read(stage / "calibration.json")
    shapes, protected = info["shapes"], info["protected"]
    validate_config(read(path / "config.json"))
    packed, scales, zeros, g_idx, seen_protected = set(), set(), set(), set(), set()
    shards = sorted(path.glob("*.safetensors"))
    if not shards:
        raise ValueError("No safetensors files in the saved checkpoint.")
    for shard in shards:
        with safe_open(str(shard), framework="pt", device="cpu") as tensors:
            for key in tensors.keys():
                name, _, kind = key.rpartition(".")
                if name in shapes and kind in QUANT_KINDS:
                    rows, cols = shapes[name]
                    if kind == "weight_packed":
                        t = tensors.get_slice(key)
                        if t.get_dtype() != "I32" or math.prod(t.get_shape()) * 32 // BITS != rows * cols:
                            raise ValueError(f"Wrong packed INT4 layout: {key}")
                        packed.add(name)
                    elif kind == "weight_scale":
                        t = tensors.get_tensor(key)
                        half = t.to(torch.float16)
                        if (list(t.shape) != [rows, cols // GROUP] or not torch.isfinite(t).all().item()
                                or (t <= 0).any().item() or not torch.isfinite(half).all().item()
                                or (half <= 0).any().item()):
                            raise ValueError(f"Invalid per-group quantization scales: {key}")
                        scales.add(name)
                    elif kind == "weight_zero_point":
                        zeros.add(name)
                    elif kind == "weight_g_idx":
                        g_idx.add(name)
                elif key in protected:
                    if tensor_digest(tensors.get_tensor(key), torch.bfloat16) != protected[key]:
                        raise ValueError(f"GPTQ changed a tensor it must not touch: {key}")
                    seen_protected.add(key)
                else:
                    raise ValueError(f"Unexpected tensor in the saved checkpoint: {key}")
    expected = set(shapes)
    if packed != expected or scales != expected or zeros != expected:
        raise ValueError(f"Packed weights/scales/zero points: {len(packed)}/{len(scales)}/{len(zeros)}; "
                         f"expected {len(expected)}")
    missing = set(protected) - seen_protected - {"lm_head.weight"}   # tied head is not stored twice
    if missing:
        raise ValueError(f"Saved checkpoint is missing tensors: {sorted(missing)[:5]}")
    saved = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float16, device_map={"": device}).eval()
    emb = saved.get_input_embeddings().weight
    if emb.data_ptr() != saved.get_output_embeddings().weight.data_ptr():
        raise ValueError("Reloaded embedding and output head are untied.")
    if tensor_digest(emb, torch.float16) != info["embedding_fp16"]:
        raise ValueError("Reloaded embedding differs from the dense model in evaluation precision.")
    with torch.inference_mode():
        ids = torch.tensor([info["prompt_ids"]], device=emb.device)
        logits = saved(input_ids=ids, use_cache=False).logits[0]
        if not torch.isfinite(logits).all().item():
            raise ValueError("Non-finite logits from the reloaded checkpoint.")
        top1 = logits.argmax(-1).tolist()
    agreement = sum(a == b for a, b in zip(top1, info["dense_top1"])) / len(top1)
    if agreement < MIN_TOP1_AGREEMENT:
        raise ValueError(f"Reloaded model agrees with the dense model on only {agreement:.0%} of "
                         "next-token predictions; the checkpoint looks broken.")
    save(stage / "verified.json", dict(
        projections=len(packed), g_idx_tensors=len(g_idx), protected_tensors_verified=len(seen_protected),
        shared_table_verified=True, finite_forward=True, top1_agreement=agreement, scheme="W4A16_ASYM"))
    print(f"Verified: {len(packed)} projections, protected tensors unchanged, "
          f"top-1 agreement with dense {agreement:.0%}", flush=True)


# ----------------------------------------------------------------------------
# Orchestration (main process)
# ----------------------------------------------------------------------------
def child(args, work, log):
    env = {**os.environ, **CHILD_ENV}
    with log.open("a") as out:
        out.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(args)} =====\n")
        out.flush()
        result = subprocess.run([sys.executable, "-u", str(CODE / "gptq_study.py"), *args],
                                cwd=work, stdout=out, stderr=subprocess.STDOUT, env=env)
    if result.returncode:
        tail = log.read_text(errors="replace").splitlines()[-25:]
        print("\n".join(["----- last lines of " + str(log) + " -----", *tail, "-----"]), flush=True)
        raise SystemExit(f"Stage '{args[0]}' failed (exit {result.returncode}). Full log: {log}\n"
                         "Nothing was recorded for this run; starting again resumes from it.")


def publish():
    rows = [read(folder(key) / "record.json") for key in GRID if (folder(key) / "record.json").exists()]
    if rows:
        path = ROOT / "gptq_results.csv"
        tmp = path.with_suffix(".tmp")
        with tmp.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(path)
    return len(rows)


def run(keys):
    evaluator = runpy.run_path(str(CODE / "wanda_study.py"))
    with (CODE / "dense_baselines.csv").open() as f:
        baselines = {r["run"]: float(r["wikitext_word_perplexity"]) for r in csv.DictReader(f)}
    publish()
    for key in keys:
        run_dir = folder(key)
        run_dir.mkdir(parents=True, exist_ok=True)
        if (run_dir / "record.json").is_file():
            continue
        busy = gpu_jobs_running()
        if busy:
            raise SystemExit(f"Stopped before {run_dir.name}: {', '.join(busy)} is using the GPU.")
        print(f"Starting {run_dir.name}", flush=True)
        for stale in run_dir.glob("building-*"):          # left behind by an interrupted attempt
            shutil.rmtree(stale, ignore_errors=True)
        bundle = run_dir / "checkpoint"
        size, cond, seed = key
        if not (bundle / "verified.json").is_file():
            if bundle.exists():
                shutil.rmtree(bundle)
            with tempfile.TemporaryDirectory(dir=run_dir, prefix="building-") as tmp:
                stage = Path(tmp) / "bundle"
                stage.mkdir()
                log = run_dir / "compression.log"
                print(f"Quantizing and verifying | log: {log}", flush=True)
                child(["_compress", size, cond, str(seed), str(stage)], run_dir, log)
                child(["_verify", str(stage)], run_dir, log)
                stage.rename(bundle)
        checks = read(bundle / "verified.json")
        gptq = read(bundle / "gptq_audit.json")
        row = dict(run=run_dir.name, size=size, condition=cond, seed=seed, method="gptq",
                   weight_bits=BITS, group_size=GROUP, actorder="static",
                   verified_projections=checks["projections"], top1_agreement=checks["top1_agreement"],
                   dead_inputs=sum(v["dead_inputs"] for v in gptq["layers"].values()),
                   gptq_seconds=gptq["seconds"])
        dense = baselines[{"1.5B": "qwen15b_dense_v2", "0.5B": "qwen05b_dense_v2"}[size]]
        for task in TASKS:
            metrics = evaluator["evaluate"](task, str(bundle / "model"), run_dir)
            for metric in evaluator["METRICS"][task]:
                value = metrics[f"{task}_{metric}"]
                if not math.isfinite(value) or (task != "wikitext" and not 0 <= value <= 1):
                    raise SystemExit(f"Invalid {task} metric {metric}={value} in {run_dir}")
            row.update(metrics)
            if task == "wikitext":
                ppl = row["wikitext_word_perplexity"]
                print(f"WikiText {ppl:.4f} | dense {dense:.4f}", flush=True)
                if not 1 <= ppl <= MAX_PPL_RATIO * dense:
                    raise SystemExit(f"WikiText perplexity {ppl:.2f} is more than {MAX_PPL_RATIO}x dense "
                                     f"in {run_dir}; stopped for inspection (metrics kept).")
        save(run_dir / "record.json", row)
        print(f"{publish()}/24 GPTQ runs complete | {run_dir.name}", flush=True)


def wait_for_awq():
    last = None
    while True:
        done = count_records(awq_folder)
        running = lock_held(AWQ / "queue.lock")
        if (done, running) != last:
            print(f"{time.strftime('%H:%M')} AWQ {done}/24 complete, AWQ runner "
                  f"{'running' if running else 'not running'}", flush=True)
            if not running and done < len(GRID):
                print("  The AWQ runner is not active but AWQ is incomplete. GPTQ keeps waiting.\n"
                      "  Restart AWQ, or press Ctrl+C and use `python gptq_study.py all` to start GPTQ now.",
                      flush=True)
            last = (done, running)
        if done == len(GRID) and not running and not gpu_jobs_running():
            return
        time.sleep(60)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("status", "queue", "pilot", "all"))
    action = parser.parse_args().action
    if action == "status":
        print(f"GPTQ {count_records(folder)}/24 complete | {ROOT}")
        print(f"AWQ  {count_records(awq_folder)}/24 complete | runner "
              f"{'running' if lock_held(AWQ / 'queue.lock') else 'not running'}")
        return
    if not (SPARSE / "protocol.json").is_file():
        raise SystemExit(f"Cannot find the paired SparseGPT study at {SPARSE}")
    ROOT.mkdir(exist_ok=True)
    with (ROOT / "study.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("A GPTQ runner is already active.")
        initialize()
        # Build and check the recipe on CPU only, so a running AWQ job is not disturbed.
        subprocess.run([sys.executable, str(CODE / "gptq_study.py"), "_check"],
                       env={**os.environ, **CHILD_ENV, "CUDA_VISIBLE_DEVICES": ""}, check=True)
        if action == "queue":
            print("Waiting for the AWQ runner to finish all 24 runs.", flush=True)
            wait_for_awq()
        else:
            busy = gpu_jobs_running()
            if busy:
                raise SystemExit(f"{', '.join(busy)} is still running. Use `python gptq_study.py queue` "
                                 "to start GPTQ automatically after it.")
        run(GRID[:1] if action == "pilot" else GRID)
        if action == "pilot":
            record = folder(GRID[0]) / "record.json"
            if record.is_file():
                print(json.dumps(read(record), indent=2))
        else:
            print(f"GPTQ finished: {count_records(folder)}/24 runs recorded. Results: {ROOT / 'gptq_results.csv'}")


if __name__ == "__main__":
    if sys.argv[1:] == ["_check"]:
        preflight()
    elif len(sys.argv) == 6 and sys.argv[1] == "_compress":
        compress((sys.argv[2], sys.argv[3], int(sys.argv[4])), Path(sys.argv[5]))
    elif len(sys.argv) == 3 and sys.argv[1] == "_verify":
        verify(Path(sys.argv[2]))
    else:
        main()
