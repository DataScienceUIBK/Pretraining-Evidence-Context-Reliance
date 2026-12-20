#!/usr/bin/env python3
"""Build single QA result files from 10 sampled runs using majority labels."""

from __future__ import annotations

import json
import re
from collections import Counter
from copy import deepcopy
from pathlib import Path


INFERENCE_DIR = Path(__file__).resolve().parent
CASE_DIRS = [
    INFERENCE_DIR / "closed_book",
    INFERENCE_DIR / "correct_context",
    INFERENCE_DIR / "contradictory_context",
]
RESULT_RE = re.compile(r"^run_(\d+)_(.+)_simple\.json$")


def parse_result_file(path: Path) -> tuple[int, str] | None:
    match = RESULT_RE.match(path.name)
    if not match:
        return None
    return int(match.group(1)), match.group(2)


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, data: dict) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def normalize_label(label) -> bool | str:
    if isinstance(label, bool):
        return label
    return str(label)


def mode_label(records: list[tuple[int, dict]]) -> tuple[bool | str, int]:
    labels = [normalize_label(record["is_correct"]) for _, record in records]
    counts = Counter(labels)
    max_count = max(counts.values())
    for label in labels:
        if counts[label] == max_count:
            return label, max_count
    raise RuntimeError("unreachable")


def extract_record(case_dir: Path, qid: str, model: str, payload: dict) -> dict:
    fact = payload[qid]
    if case_dir.name == "closed_book":
        record = fact.get(model, fact)
        return record.get("simple", record)
    return fact[model]


def collect_case_results(case_dir: Path) -> tuple[dict, dict]:
    result_dir = case_dir / "results"
    files_by_model = {}

    for path in result_dir.glob("run_*_*_simple.json"):
        parsed = parse_result_file(path)
        if parsed is None:
            continue
        run_id, model = parsed
        files_by_model.setdefault(model, []).append((run_id, path))

    if not files_by_model:
        raise FileNotFoundError(f"No inference run files found in {result_dir}")

    merged = {}
    summary = {}

    for model, run_files in sorted(files_by_model.items()):
        run_files = sorted(run_files)
        if len(run_files) != 10:
            raise ValueError(
                f"{case_dir.name}/{model}: expected 10 run files, found {len(run_files)}"
            )

        loaded_runs = [(run_id, load_json(path)) for run_id, path in run_files]
        qids = list(loaded_runs[0][1].keys())

        summary[model] = {
            "items": len(qids),
            "selected_by_label": Counter(),
            "selected_by_run": Counter(),
        }

        for qid in qids:
            candidates = []
            for run_id, payload in loaded_runs:
                if qid not in payload:
                    raise KeyError(f"{case_dir.name}/{model}/run_{run_id}: missing {qid}")

                record = extract_record(case_dir, qid, model, payload)
                if "is_correct" not in record:
                    raise KeyError(
                        f"{case_dir.name}/{model}/run_{run_id}/{qid}: missing is_correct"
                    )
                candidates.append((run_id, record))

            selected_label, _ = mode_label(candidates)
            selected_run_id, selected_record = next(
                (run_id, record)
                for run_id, record in candidates
                if normalize_label(record["is_correct"]) == selected_label
            )

            record = deepcopy(selected_record)
            if case_dir.name == "closed_book":
                answers = Counter(
                    " ".join(candidate["answer"].split()).casefold()
                    for _, candidate in candidates
                )
                record.setdefault("confidence", {})["self_consistency"] = (
                    max(answers.values()) / len(candidates)
                )
            merged.setdefault(qid, {})[model] = record
            summary[model]["selected_by_label"][str(selected_label)] += 1
            summary[model]["selected_by_run"][str(selected_run_id)] += 1

    for model_summary in summary.values():
        model_summary["selected_by_label"] = dict(model_summary["selected_by_label"])
        model_summary["selected_by_run"] = dict(model_summary["selected_by_run"])

    return merged, summary


def main() -> None:
    all_summary = {}
    all_results = {}

    for case_dir in CASE_DIRS:
        merged, summary = collect_case_results(case_dir)
        output_path = case_dir / "results" / "result.json"
        write_json(output_path, merged)
        result_key = "closed-book" if case_dir.name == "closed_book" else case_dir.name
        all_results[result_key] = merged
        all_summary[result_key] = summary
        print(f"Wrote {output_path}")

    combined_path = INFERENCE_DIR / "results.json"
    write_json(combined_path, all_results)
    print(f"Wrote {combined_path}")

    summary_path = INFERENCE_DIR / "majority_selection_summary.json"
    write_json(summary_path, all_summary)
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
