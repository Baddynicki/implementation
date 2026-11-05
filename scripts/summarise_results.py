from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Dict, List


def load_jsonl(path: str | Path) -> List[dict]:
    records = []

    with Path(path).open(
        "r",
        encoding="utf-8",
    ) as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number} "
                    f"in {path}: {exc}"
                ) from exc

    return records


def mean(values: List[float]) -> float | None:
    return (
        round(statistics.mean(values), 6)
        if values
        else None
    )


def median(values: List[float]) -> float | None:
    return (
        round(statistics.median(values), 6)
        if values
        else None
    )


def summarize(records: List[dict]) -> dict:
    successful = [
        record
        for record in records
        if record.get("error") is None
    ]

    numeric_fields = [
        "prompt_tokens",
        "generated_tokens",
        "ttft_seconds",
        "generation_seconds",
        "tokens_per_second",
        "end_to_end_seconds",
    ]

    summary: Dict[str, object] = {
        "total_queries": len(records),
        "successful_queries": len(successful),
        "failed_queries": len(records) - len(successful),
    }

    for field in numeric_fields:
        values = [
            float(record[field])
            for record in successful
            if record.get(field) is not None
        ]

        summary[f"{field}_mean"] = mean(values)
        summary[f"{field}_median"] = median(values)

    reached_max = [
        record
        for record in successful
        if record.get("generated_tokens") is not None
        and record.get("benchmark_config", {}).get("n_predict") is not None
        and record["generated_tokens"]
        >= record["benchmark_config"]["n_predict"]
    ]

    summary["reached_max_tokens"] = len(reached_max)
    summary["reached_max_tokens_rate"] = (
        round(len(reached_max) / len(successful), 6)
        if successful
        else None
    )

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize SLM generation benchmark results."
    )

    parser.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="One or more JSONL result files.",
    )

    parser.add_argument(
        "--output",
        required=True,
        help="Output JSON summary path.",
    )

    args = parser.parse_args()

    model_summaries = []

    for input_path in args.inputs:
        records = load_jsonl(input_path)

        if not records:
            raise ValueError(
                f"No records found in {input_path}"
            )

        model_name = records[0].get("model")

        if model_name is None:
            raise ValueError(
                f"Missing model field in {input_path}"
            )

        summary = {
            "model": model_name,
            "result_file": str(Path(input_path).resolve()),
            **summarize(records),
        }

        model_summaries.append(summary)

    output = {
        "protocol": "identical_raw_prompt",
        "privacy_condition": "none",
        "pii_redaction_applied": False,
        "models": model_summaries,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
        json.dumps(
            output,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(json.dumps(output, indent=2))
    print(f"\nSummary written to: {output_path.resolve()}")


if __name__ == "__main__":
    main()