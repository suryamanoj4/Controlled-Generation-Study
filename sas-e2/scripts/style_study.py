#!/usr/bin/env python3
"""Minimal author-style steering study (Qwen3-4B-Instruct, 4-bit NF4).

This is a small, report-oriented study, not the full E2 Phase 2 grid.

It does three things:

1. `prepare` builds per-language style corpora from the E1 processed corpora:
   author vs contrast, split by work/page, with disjoint stat / classifier splits.
2. `run` fits a mean-difference style vector at one or more decoder layers,
   generates neutral stories with baseline / +vector / -vector / random /
   prompting conditions, and scores them with a held-out char n-gram classifier.
3. `report` prints the saved result summary.

Example:
  python3 scripts/style_study.py prepare
  python3 scripts/style_study.py run --lang en --layer best --prompts 10
  python3 scripts/style_study.py report --lang en
"""
from __future__ import annotations

import argparse
import gc
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
STYLE_ROOT = REPO_ROOT / "datasets" / "phase2" / "style"
E1_DATA = REPO_ROOT.parent / "sas-e1" / "data" / "processed"
DEFAULT_MODEL = Path.home() / "models" / "qwen3-4b-instruct-2507"
DEFAULT_OUT = REPO_ROOT / "artifacts" / "style"

STYLES = {
    "en": {
        "pos": "shakespeare",
        "neg": "early_modern_drama",
        "label": "Shakespeare vs early-modern drama",
        "n_stat": 250,
        "n_clf_train": 100,
        "n_clf_eval": 50,
    },
    "hi": {
        "pos": "wikisource_premchand",
        "neg": "wikisource_prasad",
        "label": "Premchand vs Prasad",
        "n_stat": 130,
        "n_clf_train": 45,
        "n_clf_eval": 25,
    },
    "te": {
        "pos": "wikisource_gurajada",
        "neg": "wikisource_veeresalingam",
        "label": "Gurajada vs Veerasalingam",
        "n_stat": 120,
        "n_clf_train": 45,
        "n_clf_eval": 25,
        "source_split": False,
    },
}

SCRIPTS = {
    "hi": re.compile(r"[\u0900-\u097F]"),
    "te": re.compile(r"[\u0C00-\u0C7F]"),
}


# --------------------------------------------------------------------------- io

def read_jsonl(path: Path) -> list[dict]:
    rows = []
    if not path.is_file():
        return rows
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def save_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def script_ratio(text: str, lang: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    if lang == "en":
        return sum(1 for c in letters if c.isascii()) / len(letters)
    pattern = SCRIPTS[lang]
    return sum(1 for c in letters if pattern.match(c)) / len(letters)


STYLE_MARKERS = {
    "thou", "thee", "thy", "thine", "doth", "hath", "dost", "art", "nay",
    "forsooth", "prithee", "alas", "ere", "oft", "whence", "hither",
    "thither", "wherefore", "sirrah", "anon", "betwixt", "troth",
}


def marker_per_1k(text: str) -> float:
    words = re.findall(r"[a-zA-Z]+", text.lower())
    if not words:
        return 0.0
    return 1000.0 * sum(1 for w in words if w in STYLE_MARKERS) / len(words)


def rep4_ratio(text: str) -> float:
    words = text.split()
    if len(words) < 5:
        return 0.0
    grams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
    return 1.0 - len(set(grams)) / len(grams)


# --------------------------------------------------------------------- prepare

def _clean_doc(doc: dict, lang: str) -> bool:
    text = str(doc.get("text", "")).strip()
    words = text.split()
    if len(words) < 40 or len(words) > 700:
        return False
    if lang == "en":
        upper = text.upper()
        if "DRAMATIS" in upper or "PERSONS REPRESENTED" in upper:
            return False
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if lines:
            stage = sum(1 for line in lines if re.match(r"^(ACT|SCENE)\b", line, re.I))
            if stage >= max(2, len(lines) // 4):
                return False
    return True


def _sample(docs: list[dict], n: int, rng: random.Random) -> list[dict]:
    docs = list(docs)
    rng.shuffle(docs)
    return docs[: min(n, len(docs))]


def _split_by_source(pos: list[dict], neg: list[dict], rng: random.Random,
                     holdout_fraction: float = 0.2, by_source: bool = True) -> dict:
    def group_by_source(docs):
        groups: dict[str, list[dict]] = {}
        for doc in docs:
            groups.setdefault(str(doc.get("source", "unknown")), []).append(doc)
        return groups

    def split_groups(docs):
        if not by_source:
            docs = list(docs)
            rng.shuffle(docs)
            n_eval = max(1, int(round(len(docs) * holdout_fraction)))
            return docs[n_eval:], docs[:n_eval]
        groups = group_by_source(docs)
        keys = list(groups)
        rng.shuffle(keys)
        n_eval = max(1, int(round(len(keys) * holdout_fraction)))
        eval_keys = set(keys[:n_eval])
        eval_docs = [d for k in eval_keys for d in groups[k]]
        train_docs = [d for k, v in groups.items() if k not in eval_keys for d in v]
        return train_docs, eval_docs

    p_train, p_eval = split_groups(pos)
    n_train, n_eval = split_groups(neg)
    return {"pos_train": p_train, "pos_eval": p_eval,
            "neg_train": n_train, "neg_eval": n_eval}


def prepare(args) -> int:
    seed = int(args.seed)
    for lang, spec in STYLES.items():
        if args.langs and lang not in args.langs.split(","):
            continue
        pos_path = E1_DATA / f"{spec['pos']}.jsonl"
        neg_path = E1_DATA / f"{spec['neg']}.jsonl"
        pos = [d for d in read_jsonl(pos_path) if _clean_doc(d, lang)]
        neg = [d for d in read_jsonl(neg_path) if _clean_doc(d, lang)]
        if not pos or not neg:
            print(f"[prepare:{lang}] missing corpus ({pos_path} / {neg_path})")
            continue

        rng = random.Random(seed + (0 if lang == "en" else 1))
        split = _split_by_source(pos, neg, rng, by_source=spec.get("source_split", True))
        # stat and clf-train come from the same train-source pool, disjoint by position.
        for side in ("pos", "neg"):
            docs = _sample(split[f"{side}_train"], 10_000, rng)
            n_stat = spec["n_stat"]
            n_train = spec["n_clf_train"]
            split[f"{side}_stat"] = docs[:n_stat]
            split[f"{side}_clf_train"] = docs[n_stat : n_stat + n_train]
            split[f"{side}_clf_eval"] = _sample(split[f"{side}_eval"], spec["n_clf_eval"], rng)

        out = STYLE_ROOT / lang
        stat = [dict(d, label=1, lang=lang) for d in split["pos_stat"]]
        stat += [dict(d, label=0, lang=lang) for d in split["neg_stat"]]
        clf_train = [dict(d, label=1, lang=lang) for d in split["pos_clf_train"]]
        clf_train += [dict(d, label=0, lang=lang) for d in split["neg_clf_train"]]
        clf_eval = [dict(d, label=1, lang=lang) for d in split["pos_clf_eval"]]
        clf_eval += [dict(d, label=0, lang=lang) for d in split["neg_clf_eval"]]
        rng.shuffle(stat); rng.shuffle(clf_train); rng.shuffle(clf_eval)
        write_jsonl(out / "stat.jsonl", stat)
        write_jsonl(out / "clf_train.jsonl", clf_train)
        write_jsonl(out / "clf_eval.jsonl", clf_eval)

        # neutral prompts from E1, 20 per language
        sys.path.insert(0, str(REPO_ROOT.parent / "sas-e1"))
        from sas_e1.data.prompts import neutral_prompts

        prompts = neutral_prompts(args.prompts, seed=seed, language=lang)
        write_jsonl(out / "prompts.jsonl", [{"prompt": p} for p in prompts])
        counts = {
            "lang": lang,
            "style": spec["label"],
            "stat": {"pos": len(split["pos_stat"]), "neg": len(split["neg_stat"])},
            "clf_train": {"pos": len(split["pos_clf_train"]), "neg": len(split["neg_clf_train"])},
            "clf_eval": {"pos": len(split["pos_clf_eval"]), "neg": len(split["neg_clf_eval"])},
            "prompts": len(prompts),
        }
        save_json(out / "counts.json", counts)
        print(f"[prepare:{lang}] {counts}")
    return 0


# ---------------------------------------------------------------------- model

def _get_layers(model):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "layers"):
        return model.layers
    raise RuntimeError("cannot find decoder layers")


def load_model(model_dir: Path, four_bit: bool = True):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    kwargs = dict(
        device_map={"": 0},
        torch_dtype=torch.float16,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    )
    if four_bit:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_storage=torch.uint8,
        )
    model = AutoModelForCausalLM.from_pretrained(str(model_dir), **kwargs)
    model.eval()
    return model, tokenizer


def extract_layer_vectors(model, tokenizer, docs: list[dict], layers: list[int],
                          batch_size: int = 4, max_length: int = 256) -> dict[int, dict]:
    """Mean-pooled decoder-block output per doc, per layer; plus class means."""
    import torch

    blocks = _get_layers(model)
    device = next(model.parameters()).device
    special = {tid for tid in (tokenizer.pad_token_id, tokenizer.bos_token_id,
                               tokenizer.eos_token_id) if tid is not None}
    pos = [d["text"] for d in docs if int(d["label"]) == 1]
    neg = [d["text"] for d in docs if int(d["label"]) == 0]

    def run(texts: list[str]) -> dict[int, np.ndarray]:
        out = {layer: [] for layer in layers}
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            enc = tokenizer(batch, return_tensors="pt", padding=True,
                            truncation=True, max_length=max_length).to(device)
            captured: dict[int, list] = {layer: [] for layer in layers}
            handles = []
            for layer in layers:
                def make_hook(idx):
                    def hook(_m, _i, output):
                        captured[idx].append(output[0].detach() if isinstance(output, tuple) else output.detach())
                    return hook

                handles.append(blocks[layer].register_forward_hook(make_hook(layer)))
            try:
                with torch.no_grad():
                    model(**enc)
            finally:
                for handle in handles:
                    handle.remove()
            mask = enc["attention_mask"].bool()
            for tid in special:
                mask = mask & (enc["input_ids"] != tid)
            denom = mask.sum(dim=1, keepdim=True).clamp(min=1)
            for layer in layers:
                h = captured[layer][0].float()
                pooled = (h * mask.unsqueeze(-1)).sum(dim=1) / denom
                out[layer].append(pooled.cpu().numpy())
        return {layer: np.concatenate(parts, axis=0) for layer, parts in out.items()}

    Xp = run(pos)
    Xn = run(neg)
    result = {}
    for layer in layers:
        p, n = Xp[layer], Xn[layer]
        mu_p, mu_n = p.mean(axis=0), n.mean(axis=0)
        diff = mu_p - mu_n
        pooled_sd = np.sqrt(p.var(axis=0).mean() + n.var(axis=0).mean()) + 1e-12
        result[layer] = {
            "diff": diff.astype(np.float32),
            "mean_pos": mu_p.astype(np.float32),
            "mean_neg": mu_n.astype(np.float32),
            "norm": float(np.linalg.norm(diff)),
            "cohens_d": float(np.linalg.norm(diff) / pooled_sd),
            "n_pos": len(p),
            "n_neg": len(n),
        }
    return result


def _render_prompt(tokenizer, prompt: str, system: str | None) -> str:
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError as exc:
        raise RuntimeError("transformers>=4.51 is required for enable_thinking=False") from exc


def generate(model, tokenizer, prompts: list[str], system: str | None,
             layer: int | None = None, injection=None, max_new_tokens: int = 128,
             min_new_tokens: int = 0, batch_size: int = 4, seed: int = 0,
             temperature: float = 0.7, top_p: float = 0.8,
             top_k: int = 20) -> list[str]:
    import torch

    device = next(model.parameters()).device
    rendered = [_render_prompt(tokenizer, p, system) for p in prompts]
    texts = []
    for start in range(0, len(rendered), batch_size):
        batch = rendered[start : start + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True,
                        truncation=True, max_length=1024).to(device)
        prompt_len = int(enc["input_ids"].shape[1])
        handle = None
        if injection is not None:
            blocks = _get_layers(model)
            vec = injection.to(device=device, dtype=torch.float16)

            def hook(_m, _i, output):
                if isinstance(output, tuple):
                    return (output[0] + vec,) + output[1:]
                return output + vec

            handle = blocks[layer].register_forward_hook(hook)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        try:
            with torch.inference_mode():
                out = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    min_new_tokens=min_new_tokens,
                    do_sample=True,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
        finally:
            if handle is not None:
                handle.remove()
        for i in range(out.shape[0]):
            texts.append(tokenizer.decode(out[i, prompt_len:], skip_special_tokens=True).strip())
    return texts


# ----------------------------------------------------------------- evaluation

def fit_classifier(train: list[dict], eval_rows: list[dict]):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2,
                          max_features=200_000, sublinear_tf=True)
    X_train = vec.fit_transform([d["text"] for d in train])
    y_train = np.array([int(d["label"]) for d in train])
    clf = LogisticRegression(max_iter=2000, class_weight="balanced", n_jobs=1)
    clf.fit(X_train, y_train)
    X_eval = vec.transform([d["text"] for d in eval_rows])
    y_eval = np.array([int(d["label"]) for d in eval_rows])
    probs = clf.predict_proba(X_eval)[:, 1]
    metrics = {
        "n_train": int(len(train)),
        "n_eval": int(len(eval_rows)),
        "accuracy": float(((probs >= 0.5).astype(int) == y_eval).mean()),
        "auroc": float(roc_auc_score(y_eval, probs)) if len(set(y_eval)) > 1 else None,
        "mean_prob_pos": float(probs[y_eval == 1].mean()) if (y_eval == 1).any() else None,
        "mean_prob_neg": float(probs[y_eval == 0].mean()) if (y_eval == 0).any() else None,
    }
    return vec, clf, metrics


def score_texts(vec, clf, texts: list[str], lang: str) -> dict:
    probs = clf.predict_proba(vec.transform(texts))[:, 1] if texts else np.array([])
    words = [len(t.split()) for t in texts]
    return {
        "n": len(texts),
        "style_mean": float(np.mean(probs)) if len(probs) else None,
        "style_std": float(np.std(probs)) if len(probs) else None,
        "style_p10": float(np.percentile(probs, 10)) if len(probs) else None,
        "style_p90": float(np.percentile(probs, 90)) if len(probs) else None,
        "empty_rate": float(np.mean([not t.strip() for t in texts])) if texts else None,
        "word_mean": float(np.mean(words)) if words else None,
        "rep4_mean": float(np.mean([rep4_ratio(t) for t in texts])) if texts else None,
        "script_mean": float(np.mean([script_ratio(t, lang) for t in texts])) if texts else None,
        "marker_per_1k": float(np.mean([marker_per_1k(t) for t in texts])) if texts else None,
    }


def run(args) -> int:
    import torch

    lang = args.lang
    spec = STYLES[lang]
    style_dir = STYLE_ROOT / lang
    out_dir = Path(args.out) if args.out else DEFAULT_OUT / lang
    out_dir.mkdir(parents=True, exist_ok=True)

    stat = read_jsonl(style_dir / "stat.jsonl")
    clf_train = read_jsonl(style_dir / "clf_train.jsonl")
    clf_eval = read_jsonl(style_dir / "clf_eval.jsonl")
    prompts = [r["prompt"] for r in read_jsonl(style_dir / "prompts.jsonl")]
    prompts = prompts[: args.prompts]
    if not stat or not clf_train or not clf_eval:
        raise SystemExit(f"missing prepared data in {style_dir}; run `prepare` first")

    model, tokenizer = load_model(Path(args.model_dir), four_bit=not args.no_4bit)
    print(f"[run:{lang}] model loaded | prompts={len(prompts)}", flush=True)

    layers = [int(x) for x in args.layers.split(",")]
    vectors = extract_layer_vectors(model, tokenizer, stat, layers,
                                    batch_size=args.batch_size,
                                    max_length=args.max_length)
    for layer, info in vectors.items():
        print(f"[run:{lang}] layer {layer}: |v|={info['norm']:.3f} d={info['cohens_d']:.3f}", flush=True)
    if args.layer == "best":
        layer = max(vectors, key=lambda k: vectors[k]["cohens_d"])
    else:
        layer = int(args.layer)
    diff = vectors[layer]["diff"]

    np.savez(out_dir / f"vectors_l{layer}.npz", diff=diff,
             layers=np.array(layers), **{f"diff_l{k}": v["diff"] for k, v in vectors.items()})
    report = {"lang": lang, "style": spec["label"], "layer": layer,
              "layers": {str(k): {"norm": v["norm"], "cohens_d": v["cohens_d"],
                                  "n_pos": v["n_pos"], "n_neg": v["n_neg"]}
                         for k, v in vectors.items()}}

    vec, clf, clf_metrics = fit_classifier(clf_train, clf_eval)
    report["classifier"] = clf_metrics
    print(f"[run:{lang}] classifier AUROC={clf_metrics['auroc']:.3f}", flush=True)

    system = ("You are a helpful assistant. Write the requested story directly. "
              "Do not explain or repeat the instruction.")
    conditions: list[tuple[str, object]] = [("baseline", None)]
    for alpha in [float(x) for x in args.alphas.split(",")]:
        conditions.append((f"plus_a{alpha:g}", diff * alpha))
        conditions.append((f"minus_a{alpha:g}", -diff * alpha))
    rng = np.random.default_rng(int(args.seed))
    for seed in range(args.random_seeds):
        rand = rng.normal(size=diff.shape).astype(np.float32)
        rand = rand / (np.linalg.norm(rand) + 1e-12) * np.linalg.norm(diff)
        conditions.append((f"random_s{seed}_a{args.random_alpha:g}", rand * args.random_alpha))

    all_rows = []
    condition_metrics = {}
    for name, vector in conditions:
        injection = None if vector is None else torch.tensor(vector, dtype=torch.float16)
        t0 = time.time()
        texts = generate(model, tokenizer, prompts, system, layer=layer,
                         injection=injection, max_new_tokens=args.max_new_tokens,
                         min_new_tokens=args.min_new_tokens,
                         batch_size=args.batch_size, seed=args.seed,
                         temperature=args.temperature, top_p=args.top_p,
                         top_k=args.top_k)
        metrics = score_texts(vec, clf, texts, lang)
        metrics["seconds"] = round(time.time() - t0, 1)
        condition_metrics[name] = metrics
        probs = clf.predict_proba(vec.transform(texts))[:, 1] if texts else []
        for prompt, text, prob in zip(prompts, texts, probs):
            all_rows.append({"condition": name, "prompt": prompt, "text": text,
                             "lang": lang, "style_score": float(prob),
                             "marker_per_1k": marker_per_1k(text)})
        print(f"[run:{lang}] {name}: style={metrics['style_mean']:.3f} "
              f"words={metrics['word_mean']:.1f} empty={metrics['empty_rate']:.2f} "
              f"({metrics['seconds']}s)", flush=True)

    # prompting baseline with author excerpts
    examples = [d["text"] for d in stat if int(d["label"]) == 1][:4]
    shots = "\n\n".join(" ".join(d.split()[:80]) for d in examples)
    prompted = [f"Here are examples of the target author's style:\n\n{shots}\n\n---\n\n{p}"
                for p in prompts]
    t0 = time.time()
    texts = generate(model, tokenizer, prompted, system, layer=None, injection=None,
                     max_new_tokens=args.max_new_tokens, min_new_tokens=args.min_new_tokens,
                     batch_size=args.batch_size, seed=args.seed,
                     temperature=args.temperature, top_p=args.top_p,
                     top_k=args.top_k)
    metrics = score_texts(vec, clf, texts, lang)
    metrics["seconds"] = round(time.time() - t0, 1)
    condition_metrics["prompting"] = metrics
    probs = clf.predict_proba(vec.transform(texts))[:, 1] if texts else []
    for prompt, text, prob in zip(prompts, texts, probs):
        all_rows.append({"condition": "prompting", "prompt": prompt, "text": text,
                         "lang": lang, "style_score": float(prob),
                         "marker_per_1k": marker_per_1k(text)})
    print(f"[run:{lang}] prompting: style={metrics['style_mean']:.3f} "
          f"words={metrics['word_mean']:.1f} ({metrics['seconds']}s)", flush=True)

    report["conditions"] = condition_metrics
    report["baseline_style"] = condition_metrics["baseline"]["style_mean"]
    report["random_max"] = max(
        (m["style_mean"] for k, m in condition_metrics.items() if k.startswith("random")),
        default=None,
    )
    plus = [m["style_mean"] for k, m in condition_metrics.items() if k.startswith("plus")]
    report["plus_max"] = max(plus) if plus else None
    report["pass_random"] = bool(
        report["plus_max"] is not None and report["random_max"] is not None
        and report["plus_max"] > report["random_max"]
    )
    report["prompting_vs_baseline"] = (
        condition_metrics["prompting"]["style_mean"] - report["baseline_style"]
    )
    save_json(out_dir / "results.json", report)
    write_jsonl(out_dir / "generations.jsonl", all_rows)
    print(f"[run:{lang}] wrote {out_dir / 'results.json'}", flush=True)
    return 0


def report(args) -> int:
    path = (Path(args.out) if args.out else DEFAULT_OUT / args.lang) / "results.json"
    data = json.loads(path.read_text())
    print(f"Style: {data['style']} | layer {data['layer']}")
    print(f"Classifier AUROC: {data['classifier']['auroc']}")
    print(f"Baseline style: {data['baseline_style']:.3f} | "
          f"random max: {data['random_max']:.3f} | plus max: {data['plus_max']:.3f}")
    print(f"Pass random null: {data['pass_random']}")
    print(f"Prompting - baseline: {data['prompting_vs_baseline']:+.3f}")
    for name, metrics in data["conditions"].items():
        print(f"  {name:18s} style={metrics['style_mean']:.3f} "
              f"words={metrics['word_mean']:.1f} empty={metrics['empty_rate']:.2f}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare")
    p_prep.add_argument("--langs", default="en,hi,te")
    p_prep.add_argument("--prompts", type=int, default=20)
    p_prep.add_argument("--seed", type=int, default=0)

    p_run = sub.add_parser("run")
    p_run.add_argument("--lang", default="en", choices=list(STYLES))
    p_run.add_argument("--model-dir", default=str(DEFAULT_MODEL))
    p_run.add_argument("--out", default=None)
    p_run.add_argument("--layers", default="12,18,24")
    p_run.add_argument("--layer", default="best")
    p_run.add_argument("--prompts", type=int, default=10)
    p_run.add_argument("--alphas", default="1,2,4")
    p_run.add_argument("--random-seeds", type=int, default=2)
    p_run.add_argument("--random-alpha", type=float, default=2.0)
    p_run.add_argument("--max-new-tokens", type=int, default=128)
    p_run.add_argument("--min-new-tokens", type=int, default=0)
    p_run.add_argument("--max-length", type=int, default=256)
    p_run.add_argument("--batch-size", type=int, default=4)
    p_run.add_argument("--temperature", type=float, default=0.7)
    p_run.add_argument("--top-p", type=float, default=0.8)
    p_run.add_argument("--top-k", type=int, default=20)
    p_run.add_argument("--seed", type=int, default=0)
    p_run.add_argument("--no-4bit", action="store_true")

    p_rep = sub.add_parser("report")
    p_rep.add_argument("--lang", default="en", choices=list(STYLES))
    p_rep.add_argument("--out", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.cmd == "prepare":
        return prepare(args)
    if args.cmd == "run":
        return run(args)
    if args.cmd == "report":
        return report(args)
    raise SystemExit(args.cmd)


if __name__ == "__main__":
    sys.exit(main())
