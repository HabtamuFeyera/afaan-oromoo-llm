"""Does memorization inflate a task score? Headline generation on seen vs held-out articles.

Same articles and same WURA train/eval natural experiment as 05_memorization.py / 06_effect.py:
"seen" = in WURA's train split, "held out" = only in WURA's eval split. Each model gets a one-shot
prompt (one MasakhaNEWS *train* article of the same language as the example, fixed per language),
then the study article's text, and writes a headline (greedy, up to 64 new tokens, first line only).

Per article we record
- chrf: character 6-gram F-score (beta = 2, chrF as in Popovic 2015) against the gold headline, 0-100
- rougeL: ROUGE-L F1 over word tokens (letters and digits, the audit's tokenizer)
- exact: generated headline equals the gold one after normalisation
- head_nll: mean loss per token of the gold headline given the same prompt (teacher forced)

Analysis (--analyse): per model, gap = mean(seen) - mean(held out) for the scores (positive = seen
articles score higher), held out - seen for head_nll; stratified permutation test as in 06_effect.py;
and the same on the per-article difference AfriqueQwen - Qwen-base, which removes how hard each
article is for the model before African-language training.

Usage: python audit/scripts/10_task.py --model afrique [--limit N]
       python audit/scripts/10_task.py --analyse
Writes audit/results/task_<model>.jsonl (scores), task_outputs_<model>.jsonl (generated headlines,
git-ignored) and audit/results/task_effect.json
"""

import argparse
import csv
import importlib.util
import json
import random
import re
import time
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

AUDIT = Path(__file__).resolve().parent.parent
RESULTS = AUDIT / "results"
RAW = AUDIT / "data" / "raw"
ARTICLE_TOKENS = 256
EXAMPLE_TOKENS = 160
NEW_TOKENS = 64
SEEN_PER_LANG = 60  # of 05_memorization's 150; power is limited by the 265 held-out articles
LM_MODELS = {
    "afrique": "McGill-NLP/AfriqueQwen3.5-0.8B-50Langs",
    "qwen-base": "Qwen/Qwen3.5-0.8B-Base",
    "afrique-4b": "McGill-NLP/AfriqueQwen3.5-4B-50Langs",
    "qwen-4b-base": "Qwen/Qwen3.5-4B-Base",
}
PAIRS = (("afrique", "qwen-base"), ("afrique-4b", "qwen-4b-base"))
SEEN, HELD = "wura_train", "wura_eval_only"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, AUDIT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --- scoring ------------------------------------------------------------------------------------

def norm(s):
    s = unicodedata.normalize("NFKC", s).lower().replace("’", "'").replace("`", "'")
    return " ".join(s.split())


WORD = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)*|\d+")


def chrf(hyp, ref, n=6, beta=2.0):
    hyp, ref = norm(hyp).replace(" ", ""), norm(ref).replace(" ", "")
    precs, recs = [], []
    for k in range(1, n + 1):
        h = Counter(hyp[i:i + k] for i in range(len(hyp) - k + 1))
        r = Counter(ref[i:i + k] for i in range(len(ref) - k + 1))
        if not h or not r:
            continue
        m = sum((h & r).values())
        precs.append(m / sum(h.values()))
        recs.append(m / sum(r.values()))
    if not precs:
        return 0.0
    p, r = np.mean(precs), np.mean(recs)
    return 0.0 if p + r == 0 else float(100 * (1 + beta ** 2) * p * r / (beta ** 2 * p + r))


def rouge_l(hyp, ref):
    a, b = WORD.findall(norm(hyp)), WORD.findall(norm(ref))
    if not a or not b:
        return 0.0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    p, r = lcs / len(a), lcs / len(b)
    return float(100 * 2 * p * r / (p + r))


# --- generation ---------------------------------------------------------------------------------

def example(lang):
    """One fixed MasakhaNEWS train article per language as the one-shot example."""
    with open(RAW / "masakhanews" / "data" / lang / "train.tsv", encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f, delimiter="\t") if r["headline"].strip() and r["text"].strip()]
    return random.Random(f"example-{lang}").choice(rows)


def clip(tok, text, n):
    ids = tok(text, add_special_tokens=False)["input_ids"][:n]
    return tok.decode(ids)


def prompt(tok, ex, text):
    return (f"Article: {clip(tok, ex['text'], EXAMPLE_TOKENS)}\nHeadline: {ex['headline'].strip()}\n\n"
            f"Article: {clip(tok, text, ARTICLE_TOKENS)}\nHeadline:")


def run(model_key, limit=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    study = _load("05_memorization").study_items()
    items = [it for it in study if it["group"] == HELD]
    for lang in sorted({it["lang"] for it in study}):
        seen = [it for it in study if it["lang"] == lang and it["group"] == SEEN]
        items += random.Random(f"task-{lang}").sample(seen, min(SEEN_PER_LANG, len(seen)))
    if limit:
        items = random.Random(1).sample(items, limit)
    name = LM_MODELS[model_key]
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).to(device).eval()
    newline = {i for t, i in tok.get_vocab().items() if "\n" in tok.convert_tokens_to_string([t])}
    examples = {}
    out, t0 = [], time.time()
    for n, it in enumerate(items):
        ex = examples.setdefault(it["lang"], example(it["lang"]))
        ids = tok(prompt(tok, ex, it["text"]), add_special_tokens=False)["input_ids"]
        x = torch.tensor([ids], device=device)
        with torch.no_grad():
            # greedy decoding with a KV cache, stopping at the first newline
            res = model(input_ids=x, use_cache=True)
            past, gen = res.past_key_values, []
            nxt = int(res.logits[0, -1].argmax())
            for _ in range(NEW_TOKENS):
                if nxt in newline or nxt == tok.eos_token_id:
                    break
                gen.append(nxt)
                res = model(input_ids=torch.tensor([[nxt]], device=device), past_key_values=past, use_cache=True)
                past, nxt = res.past_key_values, int(res.logits[0, -1].argmax())
            # teacher-forced loss of the gold headline after the same prompt
            gold = tok(" " + it["headline"].strip(), add_special_tokens=False)["input_ids"]
            y = torch.tensor([ids + gold], device=device)
            labels = y.clone()
            labels[0, :len(ids)] = -100
            nll = model(input_ids=y, labels=labels).loss.item()
        hyp = tok.decode(gen).strip()
        out.append({**{k: it[k] for k in ("lang", "split", "i", "group")}, "hyp": hyp,
                    "chrf": round(chrf(hyp, it["headline"]), 3), "rougeL": round(rouge_l(hyp, it["headline"]), 3),
                    "exact": norm(hyp) == norm(it["headline"]), "head_nll": round(nll, 4)})
        if (n + 1) % 100 == 0:
            print(f"  {n + 1}/{len(items)} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    suffix = f"_limit{limit}" if limit else ""
    # generated headlines can repeat benchmark headlines, so they go to a separate, git-ignored file
    keys = ("lang", "split", "i", "group")
    (RESULTS / f"task_outputs_{model_key}{suffix}.jsonl").write_text(
        "".join(json.dumps({**{k: r[k] for k in keys}, "hyp": r["hyp"]}, ensure_ascii=False) + "\n" for r in out),
        encoding="utf-8")
    path = RESULTS / f"task_{model_key}{suffix}.jsonl"
    path.write_text("".join(json.dumps({k: v for k, v in r.items() if k != "hyp"}) + "\n" for r in out),
                    encoding="utf-8")
    print(f"{model_key}: {len(out)} articles in {(time.time() - t0) / 60:.1f} min -> {path.name}")


# --- analysis -----------------------------------------------------------------------------------

def analyse():
    effect = _load("06_effect")
    rows = {}
    for m in LM_MODELS:
        p = RESULTS / f"task_{m}.jsonl"
        if p.exists():
            rows[m] = {(r["lang"], r["split"], r["i"]): r
                       for r in map(json.loads, p.read_text(encoding="utf-8").splitlines())}
    out = {}
    # 06_effect.analyse reports mean(held out) - mean(seen); negate scores so positive = seen better
    sign = {"chrf": -1, "rougeL": -1, "exact": -1, "head_nll": 1}
    for m, rs in rows.items():
        out[m] = {}
        for metric, s in sign.items():
            per_lang, pooled = effect.analyse([(r["lang"], r["group"], s * float(r[metric])) for r in rs.values()])
            means = {g: round(float(np.mean([float(r[metric]) for r in rs.values() if r["group"] == g])), 3)
                     for g in (SEEN, HELD)}
            out[m][metric] = {"pooled": pooled, "mean_seen": means[SEEN], "mean_held_out": means[HELD],
                              "per_language": per_lang}
    for tuned, base in PAIRS:
        if tuned in rows and base in rows:
            a, b = rows[tuned], rows[base]
            label = f"{tuned}_minus_{base}"
            out[label] = {}
            for metric, s in sign.items():
                vals = [(r["lang"], r["group"], s * (float(r[metric]) - float(b[k][metric])))
                        for k, r in a.items() if k in b]
                per_lang, pooled = effect.analyse(vals)
                out[label][metric] = {"pooled": pooled, "per_language": per_lang}
    (RESULTS / "task_effect.json").write_text(json.dumps(out, indent=2))
    for m, res in out.items():
        print(f"\n{m}")
        for metric, r in res.items():
            p = r["pooled"]
            means = f"seen {r['mean_seen']} vs held out {r['mean_held_out']}, " if "mean_seen" in r else ""
            print(f"  {metric:8s} {means}gap {p['gap']:+.3f}, AUC {p['auc']:.3f}, p = {p['p_one_sided']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(LM_MODELS))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--analyse", action="store_true")
    args = ap.parse_args()
    if args.analyse:
        analyse()
    elif args.model:
        run(args.model, args.limit)
    else:
        ap.error("give --model or --analyse")


if __name__ == "__main__":
    main()
