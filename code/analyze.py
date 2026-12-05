"""Final analysis of the 96 corrected runs (4 methods x 2 sizes x 4 conditions x 3 seeds)."""
import json, math, re
from collections import defaultdict
from pathlib import Path
import pandas as pd

D = Path(__file__).parent
METHODS = {"wanda": ("wanda_study_v1/wanda/", "wanda50"), "sparsegpt": ("sparsegpt_study_v1/runs/", "sparsegpt50"),
           "awq": ("awq_study_v2/runs/", "awq4"), "gptq": ("gptq_study_v1/runs/", "gptq4")}
CONDS = ["c4_plain", "c4_chat", "inst_plain", "inst_chat"]
SIZES = ["0.5B", "1.5B"]
PAIRS = [("c4_chat", "c4_plain"), ("inst_chat", "inst_plain"), ("inst_plain", "c4_plain"),
         ("inst_chat", "c4_chat"), ("inst_chat", "c4_plain")]
DENSE_FILES = {"0.5B": "wanda_study_v1/dense/results/qwen05b_dense_v2_ifeval/",
               "1.5B": "wanda_study_v1/dense/results/qwen15b_dense_v2_ifeval/"}

# ---------- per-prompt data ----------
runs = defaultdict(dict)       # (method,size,cond,seed) -> doc_id -> record
dense = {}                     # size -> doc_id -> record
pat = re.compile(r"/qwen(0\.5b|1\.5b)_(\w+?)_(c4_plain|c4_chat|inst_plain|inst_chat)_s(\d)/")
with open(D / "ifeval_per_prompt.jsonl", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        path = r["file"]
        for size, prefix in DENSE_FILES.items():
            if path.startswith(prefix):
                dense.setdefault(size, {})[r["doc_id"]] = r
        for m, (prefix, tag) in METHODS.items():
            if path.startswith(prefix):
                g = pat.search(path)
                assert g and g.group(2) == tag, path
                key = (m, g.group(1).upper(), g.group(3), int(g.group(4)))
                assert r["doc_id"] not in runs[key], ("duplicate", key)
                runs[key][r["doc_id"]] = r

assert len(runs) == 96, len(runs)
assert all(len(v) == 541 for v in runs.values())
assert set(dense) == {"0.5B", "1.5B"} and all(len(v) == 541 for v in dense.values())

def strict(rec): return bool(rec["prompt_level_strict_acc"])

# ---------- tables ----------
frames = []
for m, (prefix, tag) in METHODS.items():
    t = pd.read_csv(D / "tables" / prefix.split("/")[0] / f"{m}_results.csv")
    t["method"] = m
    frames.append(t[["run", "method", "size", "condition", "seed", "wikitext_word_perplexity",
                     "ifeval_prompt_level_strict_acc", "ifeval_prompt_level_loose_acc",
                     "ifeval_inst_level_strict_acc", "arc_challenge_acc_norm"]])
T = pd.concat(frames, ignore_index=True)
assert len(T) == 96 and T.groupby(["method", "size", "condition"]).size().eq(3).all()

# cross-check CSV IFEval strict == per-prompt files
for _, r in T.iterrows():
    recs = runs[(r.method, r["size"], r.condition, int(r.seed))]
    acc = sum(strict(x) for x in recs.values()) / 541
    assert abs(acc - r.ifeval_prompt_level_strict_acc) < 1e-9, (r.run, acc)

DB = pd.read_csv(D / "tables/sparsegpt_study_v1/dense_baselines.csv").set_index("run")
DENSE = {"0.5B": DB.loc["qwen05b_dense_v2"], "1.5B": DB.loc["qwen15b_dense_v2"]}
for s in SIZES:
    assert abs(sum(strict(x) for x in dense[s].values()) / 541 - DENSE[s].ifeval_prompt_level_strict_acc) < 1e-3

# ---------- degeneration ----------
def degenerate(text):
    if text is None or not text.strip() or not re.sub(r"[\s*#_\-]", "", text):
        return True
    words = text.split()
    if len(words) >= 40:
        grams = [" ".join(words[i:i + 4]) for i in range(len(words) - 3)]
        if 1 - len(set(grams)) / len(grams) > 0.5:      # over half of 4-grams repeated
            return True
    return False

deg = {k: sum(degenerate(x["response"]) for x in v.values()) for k, v in runs.items()}
T["degenerate"] = [deg[(r.method, r["size"], r.condition, int(r.seed))] for _, r in T.iterrows()]
dense_deg = {s: sum(degenerate(x["response"]) for x in dense[s].values()) for s in SIZES}

# ---------- summary ----------
agg = T.groupby(["method", "size", "condition"]).agg(
    ifeval_mean=("ifeval_prompt_level_strict_acc", "mean"), ifeval_sd=("ifeval_prompt_level_strict_acc", "std"),
    loose_mean=("ifeval_prompt_level_loose_acc", "mean"),
    arc_mean=("arc_challenge_acc_norm", "mean"), arc_sd=("arc_challenge_acc_norm", "std"),
    ppl_mean=("wikitext_word_perplexity", "mean"), ppl_sd=("wikitext_word_perplexity", "std"),
    degenerate_mean=("degenerate", "mean")).reset_index()
agg["ifeval_retention"] = [r.ifeval_mean / DENSE[r["size"]].ifeval_prompt_level_strict_acc for _, r in agg.iterrows()]
agg["arc_retention"] = [r.arc_mean / DENSE[r["size"]].arc_acc_norm for _, r in agg.iterrows()]
agg["ppl_ratio"] = [r.ppl_mean / DENSE[r["size"]].wikitext_word_perplexity for _, r in agg.iterrows()]
order = {m: i for i, m in enumerate(METHODS)}
agg = agg.sort_values(["method", "size", "condition"], key=lambda c: c.map(order) if c.name == "method" else
                      (c.map({x: i for i, x in enumerate(CONDS)}) if c.name == "condition" else c))

# ---------- paired McNemar ----------
def exact_mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)

def holm(ps):
    idx = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(idx):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj

paired = []
for m in METHODS:
    fam = []
    for s in SIZES:
        for a, b in PAIRS:
            B = C = 0
            diffs, signs = [], []
            for seed in range(3):
                ra, rb = runs[(m, s, a, seed)], runs[(m, s, b, seed)]
                bb = sum(strict(ra[i]) and not strict(rb[i]) for i in ra)
                cc = sum(not strict(ra[i]) and strict(rb[i]) for i in ra)
                B += bb; C += cc
                diffs.append((bb - cc) / 541)
            fam.append(dict(method=m, size=s, a=a, b=b, diff_pp=100 * sum(diffs) / 3,
                            seed_diffs_pp=[round(100 * d, 2) for d in diffs],
                            positive_seeds=sum(d > 0 for d in diffs), a_only=B, b_only=C, p=exact_mcnemar(B, C)))
    for row, ph in zip(fam, holm([r["p"] for r in fam])):
        row["p_holm"] = ph
    paired += fam
P = pd.DataFrame(paired)

# ---------- 2x2 contrasts on IFEval mean (pp) ----------
contr = []
for m in METHODS:
    for s in SIZES:
        g = agg[(agg.method == m) & (agg["size"] == s)].set_index("condition").ifeval_mean * 100
        contr.append(dict(method=m, size=s,
                          format_effect_c4=g.c4_chat - g.c4_plain, format_effect_inst=g.inst_chat - g.inst_plain,
                          content_effect_plain=g.inst_plain - g.c4_plain, content_effect_chat=g.inst_chat - g.c4_chat,
                          interaction=(g.inst_chat - g.inst_plain) - (g.c4_chat - g.c4_plain),
                          best=g.idxmax(), worst=g.idxmin()))
C2 = pd.DataFrame(contr)

# ---------- does perplexity predict IFEval? (rank agreement per method/size) ----------
rank = []
for m in METHODS:
    for s in SIZES:
        g = agg[(agg.method == m) & (agg["size"] == s)].set_index("condition")
        rank.append(dict(method=m, size=s, best_ppl=g.ppl_mean.idxmin(), best_ifeval=g.ifeval_mean.idxmax(),
                         spearman=g.ppl_mean.rank().corr(g.ifeval_mean.rank(), method="pearson") * -1))
R = pd.DataFrame(rank)

out = D / "out"; out.mkdir(exist_ok=True)
agg.to_csv(out / "summary_by_condition.csv", index=False)
P.to_csv(out / "paired_mcnemar.csv", index=False)
C2.to_csv(out / "contrasts_2x2.csv", index=False)
R.to_csv(out / "ppl_vs_ifeval.csv", index=False)
T.to_csv(out / "all_runs.csv", index=False)
json.dump({"dense_degenerate": dense_deg}, open(out / "dense_degenerate.json", "w"))

pd.set_option("display.width", 250, "display.max_columns", None, "display.max_rows", 500)
f2 = lambda x: f"{x:.2f}"
show = agg.copy()
for c in ["ifeval_mean", "ifeval_sd", "loose_mean", "arc_mean", "arc_sd"]:
    show[c] = show[c] * 100
print(show.round(2).to_string(index=False))
print(); print(P.assign(p=P.p.map(lambda x: f"{x:.4f}"), p_holm=P.p_holm.map(lambda x: f"{x:.4f}"),
                        diff_pp=P.diff_pp.round(2)).to_string(index=False))
print(); print(C2.round(2).to_string(index=False))
print(); print(R.round(2).to_string(index=False))
print("dense degenerate:", dense_deg)
