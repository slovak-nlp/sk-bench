#!/usr/bin/env python3
"""
End-to-end language-aware token statistics in a single self-contained script.

Computes token-usage statistics per task and aggregates them by language
(English vs Slovak prompt variant) for cost comparison, reading each model's
detail parquets exactly once.

Per model it:

  1. collects task keys and ``config_general`` from the result JSONs
     (newest file wins per task key),
  2. locates each task's detail parquet under ``details/``,
  3. reads each parquet once and feeds its per-sample token arrays into both
     the per-task statistics and the language aggregations.

Output tokens are the **total generated tokens (thinking + final answer
combined)**. Reasoning and answer parts are intentionally NOT separated — if a
model emits reasoning, the reasoning tokens are included in ``output_tokens``.

Aggregation levels (all computed per-sample):
  - per task_key         (atomic; tagged with language/dataset/prompt/subset/shots
                          and a ``paired`` flag)
  - per (dataset, lang)  (pools the 3 prompt templates + subsets + shot configs)
  - per language         (PAIRED ONLY — only datasets that exist in both EN and
                          SK, so the two sides cover identical task sets. This is
                          the headline "English variant vs Slovak variant" cost
                          comparison. One-sided datasets like slohry and ifeval_sk
                          are excluded here but remain per-task and in ``overall``.)
  - overall              (everything combined)

Run from the repository root so the relative detail paths stored in the
manifest resolve correctly.

Usage:
    python generate_language_tokens.py [ROOTS [OUTPUT_DIR]]

Arguments:
    ROOTS      One or more root directories (comma-separated), each containing
               paired ``results/`` and ``details/`` subtrees. A model may be
               spread across several roots; its result JSONs are merged (newest
               mtime wins per task key) and each task's detail parquet is
               searched for under every root's ``details/`` tree.
               Default: ``outputs``
    OUTPUT_DIR Directory to write ``language_token_statistics/`` into.
               Default: same as the first ROOT.

Examples:
    python scripts/generate_language_tokens.py thinking
    python scripts/generate_language_tokens.py outputs
    python scripts/generate_language_tokens.py outputs,thinking
"""

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


# ── helpers ───────────────────────────────────────────────────────────────────


def safe_model_filename(model_name: str) -> str:
    """Turn 'google/gemma-4-31B-it' into 'google__gemma-4-31B-it'."""
    return model_name.replace("/", "__").replace("\\", "__")


def token_len(tokens) -> int:
    """Return the number of tokens in a numpy array / list / scalar."""
    if tokens is None:
        return 0
    if isinstance(tokens, np.ndarray):
        return int(tokens.size)
    if isinstance(tokens, (list, tuple)):
        return len(tokens)
    # scalar / single token
    return 1


def output_token_len(output_tokens) -> int:
    """
    Count generated tokens in model_response.output_tokens.

    lighteval stores this as an array/list of continuation token sequences;
    for the common case there is exactly one continuation per sample.
    """
    if output_tokens is None:
        return 0

    # numpy array of object (each entry is itself an array of token ids)
    if isinstance(output_tokens, np.ndarray):
        if output_tokens.size == 0:
            return 0
        total = 0
        for seq in output_tokens:
            total += token_len(seq)
        return int(total)

    # plain list/tuple of continuations
    if isinstance(output_tokens, (list, tuple)):
        return sum(token_len(seq) for seq in output_tokens)

    return token_len(output_tokens)


# ── task-key parsing ──────────────────────────────────────────────────────────


def parse_task_key(key: str) -> dict:
    """
    Parse a task key of the form ``dataset.promptN_type_lang[:subset]|shots``.

    Returns {dataset, prompt, language, subset, shots}. ``language`` is the
    prompt/content language, detected by suffix in priority order:
      1. prompt ends ``_sk``   -> sk
      2. prompt ends ``_en``   -> en
      3. prompt ends ``_slovak`` -> sk   (OneRuler: oneruler_slovak)
      4. prompt ends ``_english`` -> en  (OneRuler: oneruler_english)
      5. dataset ends ``_sk``  -> sk    (IFEval-SK: ifeval_sk.ifeval, no prompt marker)
      6. otherwise             -> other
    """
    base, shots = key.rsplit("|", 1)
    if ":" in base:
        name, subset = base.split(":", 1)
    else:
        name, subset = base, None

    dataset, prompt = name.split(".", 1)

    if prompt.endswith("_sk"):
        language = "sk"
    elif prompt.endswith("_en"):
        language = "en"
    elif prompt.endswith("_slovak"):
        language = "sk"
    elif prompt.endswith("_english"):
        language = "en"
    elif dataset.endswith("_sk"):
        language = "sk"
    else:
        language = "other"

    return {
        "dataset": dataset,
        "prompt": prompt,
        "language": language,
        "subset": subset,
        "shots": int(shots),
    }


# ── per-sample extraction & stats ─────────────────────────────────────────────


def extract_sample_arrays(df: pd.DataFrame):
    """Pull per-sample input/output token lengths from a details parquet.

    Output tokens are the total generated tokens (thinking + final answer).
    Returns (input_lengths, output_lengths, truncated_sum, padded_sum).
    """
    input_lengths = np.array([token_len(row["input_tokens"]) for row in df["model_response"]])
    output_lengths = np.array([output_token_len(row["output_tokens"]) for row in df["model_response"]])
    truncated = np.array([int(row.get("truncated_tokens_count", 0)) for row in df["model_response"]])
    padded = np.array([int(row.get("padded_tokens_count", 0)) for row in df["model_response"]])
    return input_lengths, output_lengths, int(truncated.sum()), int(padded.sum())


def _stats(arr: np.ndarray) -> dict:
    return {
        "total": int(arr.sum()),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "std": float(arr.std(ddof=0)),
        "min": int(arr.min()),
        "max": int(arr.max()),
        "p25": float(np.percentile(arr, 25)),
        "p75": float(np.percentile(arr, 75)),
        "p95": float(np.percentile(arr, 95)),
    }


_EMPTY_STATS = {
    "total": 0,
    "mean": 0.0,
    "median": 0.0,
    "std": 0.0,
    "min": 0,
    "max": 0,
    "p25": 0.0,
    "p75": 0.0,
    "p95": 0.0,
}


class Accumulator:
    """Accumulate per-sample arrays across tasks for a single aggregation bucket."""

    def __init__(self):
        self._inputs: list[np.ndarray] = []
        self._outputs: list[np.ndarray] = []
        self.truncated = 0
        self.padded = 0

    def add(self, inputs: np.ndarray, outputs: np.ndarray, truncated: int, padded: int) -> None:
        self._inputs.append(inputs)
        self._outputs.append(outputs)
        self.truncated += truncated
        self.padded += padded

    def stats(self) -> dict:
        if not self._inputs:
            return {
                "num_samples": 0,
                "input_tokens": dict(_EMPTY_STATS),
                "output_tokens": dict(_EMPTY_STATS),
                "truncated_tokens": 0,
                "padded_tokens": 0,
            }
        inp = np.concatenate(self._inputs)
        out = np.concatenate(self._outputs)
        return {
            "num_samples": int(inp.size),
            "input_tokens": _stats(inp),
            "output_tokens": _stats(out),
            "truncated_tokens": int(self.truncated),
            "padded_tokens": int(self.padded),
        }


def _cost_totals(bucket: dict) -> dict:
    """Token totals ready to multiply by a per-token price."""
    inp = bucket["input_tokens"]["total"]
    out = bucket["output_tokens"]["total"]
    return {"input": inp, "output": out, "total": inp + out}


# ── stage 1: task keys & config from result JSONs ─────────────────────────────


def collect_model_tasks(
    result_files: list[Path], results_roots: list[Path]
) -> tuple[dict[str, str], dict, dict]:
    """
    For one model, determine the task keys and config from its result JSONs.

    Newest file by mtime wins on duplicate task keys, mirroring the original
    aggregation script's conflict-resolution logic.

    ``results_roots`` is the list of directories scanned for result JSONs; each
    file's path is stored relative to the root it was found under, so the
    model subdirectory resolves correctly against the matching details root.

    Returns (key_to_source_relpath, config_general, versions).
    """
    key_to_source: dict[str, Path] = {}
    config_general: dict = {}
    versions: dict = {}
    latest_mtime = 0.0

    files_by_mtime = sorted(result_files, key=lambda p: p.stat().st_mtime)

    for fpath in files_by_mtime:
        with open(fpath) as fh:
            data = json.load(fh)

        file_mtime = fpath.stat().st_mtime
        if file_mtime > latest_mtime:
            config_general = data.get("config_general", {})
            versions = data.get("versions", {})
            latest_mtime = file_mtime

        for key in data.get("results", {}).keys():
            if "|" not in key:  # skip lighteval's own "all" entry
                continue
            base_key, shot = key.rsplit("|", 1)
            if base_key.endswith(":_average"):  # skip per-prompt averages
                continue
            full_key = f"{base_key}|{shot}"
            if full_key not in key_to_source or file_mtime > key_to_source[full_key].stat().st_mtime:
                key_to_source[full_key] = fpath

    # Store each source path relative to the root it was found under.
    key_to_path: dict[str, str] = {}
    for key, fpath in key_to_source.items():
        rel = _relative_to_any_root(fpath, results_roots) or str(fpath)
        key_to_path[key] = rel
    return key_to_path, config_general, versions


def _relative_to_any_root(path: Path, roots: list[Path]) -> Optional[str]:
    """Return ``path`` relative to the first root that contains it, else None."""
    for root in roots:
        try:
            return str(path.resolve().relative_to(root.resolve()))
        except ValueError:
            continue
    return None


# ── stage 2: discover detail parquet files ─────────────────────────────────────


def discover_detail_files(model_detail_dirs: list[Path]) -> dict[str, Path]:
    """
    Return {task_key: newest_parquet_path} for a single model.

    Searches every ``<timestamp>/`` subdirectory under each directory in
    model_detail_dirs. When a task appears in multiple locations, the
    lexicographically largest timestamp (i.e. the newest) wins.
    """
    task_to_file: dict[str, Path] = {}

    for model_dir in model_detail_dirs:
        if not model_dir.exists():
            continue
        for ts_dir in sorted(model_dir.iterdir()):
            if not ts_dir.is_dir():
                continue
            for fpath in ts_dir.glob("*.parquet"):
                # Filename: details_<task_key>_<timestamp>.parquet
                stem = fpath.stem
                if not stem.startswith("details_"):
                    continue
                suffix = f"_{ts_dir.name}"
                if not stem.endswith(suffix):
                    # Some files may use a different trailing timestamp format;
                    # keep filename robust. Fallback: strip the last
                    # underscore-separated timestamp-looking token.
                    parts = stem.split("_")
                    if len(parts) < 2:
                        continue
                    task_key = "_".join(parts[1:-1])
                else:
                    task_key = stem[len("details_") : -len(suffix)]

                if task_key not in task_to_file:
                    task_to_file[task_key] = fpath
                else:
                    # Keep the newest timestamp directory
                    if ts_dir.name > task_to_file[task_key].parent.name:
                        task_to_file[task_key] = fpath

    return task_to_file


# ── core processing ────────────────────────────────────────────────────────────


def process_model(
    model_name: str,
    task_to_source: dict[str, str],
    config_general: dict,
    versions: dict,
    details_roots: list[Path],
) -> Optional[dict]:
    """Compute language-aware token statistics for one model.

    Reads each detail parquet exactly once: per-task stats and the language
    aggregations are computed from the same per-sample arrays.

    ``details_roots`` is the list of root directories searched for detail
    parquets; a model spread across several roots is searched under each one's
    ``details/<model_subdir>`` tree.
    """
    if not task_to_source:
        print(f"  [SKIP] {model_name}: no task mappings", file=sys.stderr)
        return None

    # Determine model subdirectory from any source result path, then locate
    # its detail parquets under each details root.
    sample_source = next(iter(task_to_source.values()))
    model_subdir = Path(sample_source).parent  # e.g. MiniMaxAI/MiniMax-M3
    model_detail_dirs = [root / model_subdir for root in details_roots]

    task_to_detail = discover_detail_files(model_detail_dirs)
    if not any(d.exists() for d in model_detail_dirs):
        dirs_str = ", ".join(str(d) for d in model_detail_dirs)
        print(f"  [SKIP] {model_name}: no details dir in any of {dirs_str}", file=sys.stderr)
        return None

    print(f"  Processing {model_name} …", file=sys.stderr)

    # First pass: parse every task key and determine which datasets are paired
    # (i.e. exist in BOTH en and sk). The headline language comparison is
    # restricted to paired datasets so the two sides cover identical task sets.
    ds_languages: dict[str, set[str]] = defaultdict(set)
    parsed_keys: dict[str, dict] = {}
    for task_key in task_to_source:
        if task_key not in task_to_detail:
            continue
        parsed = parse_task_key(task_key)
        parsed_keys[task_key] = parsed
        ds_languages[parsed["dataset"]].add(parsed["language"])
    paired_datasets = {
        ds for ds, langs in ds_languages.items() if "en" in langs and "sk" in langs
    }

    per_task: dict[str, dict] = {}
    by_dataset_lang: dict[tuple[str, str], Accumulator] = defaultdict(Accumulator)
    by_language_paired: dict[str, Accumulator] = defaultdict(Accumulator)
    overall = Accumulator()

    missing: list[str] = []
    failed: list[str] = []

    for task_key in sorted(task_to_source):
        if task_key not in task_to_detail:
            missing.append(task_key)
            continue

        detail_path = task_to_detail[task_key]
        parsed = parsed_keys[task_key]

        try:
            df = pd.read_parquet(detail_path)
            inputs, outputs, truncated, padded = extract_sample_arrays(df)
        except Exception as exc:
            print(f"    [WARN] {task_key}: {exc}", file=sys.stderr)
            failed.append(task_key)
            continue

        n = int(inputs.size)
        is_paired = parsed["dataset"] in paired_datasets
        per_task[task_key] = {
            **parsed,
            "paired": is_paired,
            "num_samples": n,
            "input_tokens": _stats(inputs),
            "output_tokens": _stats(outputs),
            "truncated_tokens": int(truncated),
            "padded_tokens": int(padded),
        }

        ds_lang = (parsed["dataset"], parsed["language"])
        by_dataset_lang[ds_lang].add(inputs, outputs, truncated, padded)
        if is_paired and parsed["language"] in ("en", "sk"):
            by_language_paired[parsed["language"]].add(inputs, outputs, truncated, padded)
        overall.add(inputs, outputs, truncated, padded)

    # Build dataset bucket: {dataset: {paired, lang: stats}}
    datasets: dict[str, dict] = {}
    for (dataset, language), acc in by_dataset_lang.items():
        entry = datasets.setdefault(dataset, {"paired": dataset in paired_datasets})
        entry[language] = acc.stats()

    # Headline EN-vs-SK comparison: paired datasets only.
    languages = {
        lang: by_language_paired[lang].stats() for lang in ("en", "sk") if lang in by_language_paired
    }
    overall_stats = overall.stats()

    # Cost-ready totals (plain token sums): paired per-language + overall (all).
    cost_totals: dict[str, dict] = {}
    for lang, st in languages.items():
        cost_totals[lang] = _cost_totals(st)
    cost_totals["overall"] = _cost_totals(overall_stats)

    if missing:
        print(f"    [INFO] {len(missing)} task(s) had no matching detail file", file=sys.stderr)
    if failed:
        print(f"    [INFO] {len(failed)} task(s) failed to read", file=sys.stderr)

    return {
        "model_name": model_name,
        "config_general": config_general,
        "versions": versions,
        "num_tasks": len(per_task),
        "num_samples": overall_stats["num_samples"],
        "languages_present": sorted(languages.keys()),
        "paired_datasets": sorted(paired_datasets),
        "unpaired_datasets": sorted(set(ds_languages) - paired_datasets),
        "tasks": per_task,
        "datasets": datasets,
        "languages": languages,
        "overall": overall_stats,
        "cost_totals": cost_totals,
        "missing_tasks": missing,
        "failed_tasks": failed,
    }


# ── main ───────────────────────────────────────────────────────────────────────


def _group_result_files_by_model(results_roots: list[Path]) -> dict[str, list[Path]]:
    """Scan every results root for result JSONs and group them by model name.

    A model may appear under more than one root; its file lists are merged so
    that ``collect_model_tasks`` can resolve duplicate task keys by newest mtime
    across all of them.
    """
    model_files: dict[str, list[Path]] = defaultdict(list)
    for results_root in results_roots:
        for fpath in sorted(results_root.rglob("*.json")):
            try:
                with open(fpath) as fh:
                    data = json.load(fh)
                model_name = data["config_general"]["model_name"]
                model_files[model_name].append(fpath)
            except Exception as exc:
                print(f"  [SKIP] {fpath.name}: {exc}", file=sys.stderr)
    return model_files


def run(roots: str, output_dir: str) -> None:
    root_paths = [Path(p.strip()).resolve() for p in roots.split(",") if p.strip()]
    if not root_paths:
        sys.exit("[ERROR] no ROOTS provided")

    # Each root must contribute paired results/ and details/ subtrees.
    results_roots: list[Path] = []
    details_roots: list[Path] = []
    for root_path in root_paths:
        results_root = root_path / "results"
        details_root = root_path / "details"
        if not results_root.is_dir():
            sys.exit(f"[ERROR] results directory not found: {results_root}")
        if not details_root.is_dir():
            sys.exit(f"[ERROR] details directory not found: {details_root}")
        results_roots.append(results_root)
        details_roots.append(details_root)

    out_path = Path(output_dir)
    language_dir = out_path / "language_token_statistics"
    language_dir.mkdir(parents=True, exist_ok=True)

    print(f"ROOTS      : {', '.join(str(p) for p in root_paths)}", file=sys.stderr)
    for root_path, results_root, details_root in zip(root_paths, results_roots, details_roots):
        print(f"  {root_path}", file=sys.stderr)
        print(f"    results: {results_root}", file=sys.stderr)
        print(f"    details: {details_root}", file=sys.stderr)
    print(f"OUTPUT_DIR : {language_dir}", file=sys.stderr)

    model_files = _group_result_files_by_model(results_roots)
    if not model_files:
        sys.exit("[ERROR] no result JSON files found in any results root")

    print(f"\nFound {len(model_files)} unique model(s).\n", file=sys.stderr)

    for model_name in sorted(model_files):
        result_files = model_files[model_name]
        task_to_source, config_general, versions = collect_model_tasks(result_files, results_roots)
        output = process_model(
            model_name=model_name,
            task_to_source=task_to_source,
            config_general=config_general,
            versions=versions,
            details_roots=details_roots,
        )
        if output is None:
            continue

        safe_name = safe_model_filename(output["model_name"])
        out_file = language_dir / f"{safe_name}.json"
        with open(out_file, "w", encoding="utf-8") as fh:
            json.dump(output, fh, indent=2, ensure_ascii=False)
        print(f"  → Written: {out_file}", file=sys.stderr)

    print("\nDone.", file=sys.stderr)


if __name__ == "__main__":
    args = sys.argv[1:]
    roots = args[0] if len(args) > 0 else "outputs"
    # Default output dir is the first root, mirroring the single-root behaviour.
    first_root = roots.split(",")[0].strip() or "outputs"
    output_dir = args[1] if len(args) > 1 else first_root
    run(roots, output_dir)
