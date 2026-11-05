from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path
from typing import Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate SLM-generated AILA answers for citation "
            "validity, hallucination, degeneration, and quality."
        )
    )

    parser.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="One or more SLM generation JSONL files.",
    )

    parser.add_argument(
        "--output",
        default="data/aila/results/model_answer_quality.json",
        help="Output JSON evaluation path.",
    )

    parser.add_argument(
        "--min-answer-words",
        type=int,
        default=20,
        help="Minimum word count for a non-empty answer.",
    )

    return parser.parse_args()


def load_jsonl(path: str | Path) -> List[dict]:
    records: List[dict] = []

    with Path(path).open(
        "r",
        encoding="utf-8",
    ) as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path} on line "
                    f"{line_number}: {exc}"
                ) from exc

            records.append(record)

    if not records:
        raise ValueError(f"No records found in {path}")

    return records


def extract_citations(answer: str) -> List[str]:
    matches = re.findall(
        r"\[(C\d+)\]",
        answer,
        flags=re.IGNORECASE,
    )

    return sorted(
        set(
            match.upper()
            for match in matches
        )
    )


def citation_precision(
    cited_doc_ids: List[str],
    retrieved_doc_ids: List[str],
) -> float | None:
    if not cited_doc_ids:
        return None

    retrieved = set(retrieved_doc_ids)

    valid_citations = [
        doc_id
        for doc_id in cited_doc_ids
        if doc_id in retrieved
    ]

    return len(valid_citations) / len(cited_doc_ids)


def detect_degeneration(answer: str) -> bool:
    text = answer.strip().lower()

    if len(text.split()) < 20:
        return False

    words = text.split()

    repeated_words = sum(
        1
        for index in range(1, len(words))
        if words[index] == words[index - 1]
    )

    if repeated_words >= 10:
        return True

    sentences = [
        sentence.strip()
        for sentence in re.split(
            r"[.!?]\s+",
            text,
        )
        if sentence.strip()
    ]

    if len(sentences) >= 3:
        unique_sentences = len(set(sentences))
        repeated_sentence_ratio = 1 - (
            unique_sentences / len(sentences)
        )

        if repeated_sentence_ratio >= 0.4:
            return True

    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    if len(lines) >= 3:
        unique_lines = len(set(lines))
        repeated_line_ratio = 1 - (
            unique_lines / len(lines)
        )

        if repeated_line_ratio >= 0.5:
            return True

    return False


def detect_prompt_echo(answer: str) -> bool:
    markers = [
        "you are a legal information retrieval assistant",
        "answer the query using the retrieved case documents",
        "retrieved case documents:",
        "user query:",
    ]

    lowered = answer.lower()

    return any(
        marker in lowered
        for marker in markers
    )


def detect_insufficient_evidence(answer: str) -> bool:
    lowered = answer.lower()

    phrases = [
        "do not contain sufficient information",
        "does not provide sufficient information",
        "do not provide sufficient support",
        "does not provide sufficient support",
        "insufficient information",
        "insufficient support",
        "not enough information",
        "cannot be determined",
        "no directly relevant",
    ]

    return any(
        phrase in lowered
        for phrase in phrases
    )


def is_empty_answer(
    answer: str,
    min_answer_words: int,
) -> bool:
    return len(answer.split()) < min_answer_words


def evaluate_record(
    record: dict,
    min_answer_words: int,
) -> dict:
    answer = record.get("answer", "") or ""
    retrieved_doc_ids = record.get(
        "retrieved_doc_ids",
        [],
    ) or []

    cited_doc_ids = extract_citations(answer)

    retrieved_set = set(retrieved_doc_ids)

    valid_citations = [
        doc_id
        for doc_id in cited_doc_ids
        if doc_id in retrieved_set
    ]

    invalid_citations = [
        doc_id
        for doc_id in cited_doc_ids
        if doc_id not in retrieved_set
    ]

    answer_words = len(answer.split())

    degeneration = detect_degeneration(answer)
    prompt_echo = detect_prompt_echo(answer)
    insufficient_evidence = detect_insufficient_evidence(
        answer,
    )

    empty_answer = is_empty_answer(
        answer=answer,
        min_answer_words=min_answer_words,
    )

    reached_max_tokens = False

    benchmark_config = record.get(
        "benchmark_config",
        {},
    ) or {}

    generated_tokens = record.get(
        "generated_tokens",
    )

    n_predict = benchmark_config.get(
        "n_predict",
    )

    if (
        generated_tokens is not None
        and n_predict is not None
    ):
        reached_max_tokens = (
            generated_tokens >= n_predict
        )

    has_valid_citation = bool(valid_citations)

    usable_answer = (
        not empty_answer
        and not degeneration
        and not prompt_echo
    )

    grounded_answer = (
        usable_answer
        and has_valid_citation
        and not invalid_citations
    )

    hallucination_detected = bool(
        invalid_citations
    )

    return {
        "query_id": record.get("query_id"),
        "model": record.get("model"),
        "retrieved_doc_ids": retrieved_doc_ids,
        "cited_doc_ids": cited_doc_ids,
        "valid_citations": valid_citations,
        "invalid_citations": invalid_citations,
        "citation_precision": citation_precision(
            cited_doc_ids=cited_doc_ids,
            retrieved_doc_ids=retrieved_doc_ids,
        ),
        "has_valid_citation": has_valid_citation,
        "hallucination_detected": hallucination_detected,
        "degeneration_detected": degeneration,
        "prompt_echo_detected": prompt_echo,
        "insufficient_evidence_stated": (
            insufficient_evidence
        ),
        "empty_answer": empty_answer,
        "answer_word_count": answer_words,
        "generated_tokens": generated_tokens,
        "reached_max_tokens": reached_max_tokens,
        "usable_answer": usable_answer,
        "grounded_answer": grounded_answer,
        "generation_seconds": record.get(
            "generation_seconds",
        ),
        "ttft_seconds": record.get(
            "ttft_seconds",
        ),
        "tokens_per_second": record.get(
            "tokens_per_second",
        ),
        "answer": answer,
    }


def mean(
    values: List[float],
) -> float | None:
    return (
        round(
            statistics.mean(values),
            6,
        )
        if values
        else None
    )


def rate(
    count: int,
    total: int,
) -> float | None:
    return (
        round(count / total, 6)
        if total
        else None
    )


def summarize_model(
    evaluated_records: List[dict],
) -> dict:
    total = len(evaluated_records)

    citation_precision_values = [
        float(record["citation_precision"])
        for record in evaluated_records
        if record["citation_precision"] is not None
    ]

    answer_word_counts = [
        float(record["answer_word_count"])
        for record in evaluated_records
    ]

    generation_seconds = [
        float(record["generation_seconds"])
        for record in evaluated_records
        if record["generation_seconds"] is not None
    ]

    ttft_seconds = [
        float(record["ttft_seconds"])
        for record in evaluated_records
        if record["ttft_seconds"] is not None
    ]

    tokens_per_second = [
        float(record["tokens_per_second"])
        for record in evaluated_records
        if record["tokens_per_second"] is not None
    ]

    hallucination_count = sum(
        1
        for record in evaluated_records
        if record["hallucination_detected"]
    )

    degeneration_count = sum(
        1
        for record in evaluated_records
        if record["degeneration_detected"]
    )

    prompt_echo_count = sum(
        1
        for record in evaluated_records
        if record["prompt_echo_detected"]
    )

    empty_answer_count = sum(
        1
        for record in evaluated_records
        if record["empty_answer"]
    )

    usable_answer_count = sum(
        1
        for record in evaluated_records
        if record["usable_answer"]
    )

    grounded_answer_count = sum(
        1
        for record in evaluated_records
        if record["grounded_answer"]
    )

    reached_max_tokens_count = sum(
        1
        for record in evaluated_records
        if record["reached_max_tokens"]
    )

    return {
        "total_queries": total,
        "citation_precision_mean": mean(
            citation_precision_values,
        ),
        "hallucination_count": hallucination_count,
        "hallucination_rate": rate(
            hallucination_count,
            total,
        ),
        "degeneration_count": degeneration_count,
        "degeneration_rate": rate(
            degeneration_count,
            total,
        ),
        "prompt_echo_count": prompt_echo_count,
        "prompt_echo_rate": rate(
            prompt_echo_count,
            total,
        ),
        "empty_answer_count": empty_answer_count,
        "empty_answer_rate": rate(
            empty_answer_count,
            total,
        ),
        "usable_answer_count": usable_answer_count,
        "usable_answer_rate": rate(
            usable_answer_count,
            total,
        ),
        "grounded_answer_count": grounded_answer_count,
        "grounded_answer_rate": rate(
            grounded_answer_count,
            total,
        ),
        "reached_max_tokens_count": (
            reached_max_tokens_count
        ),
        "reached_max_tokens_rate": rate(
            reached_max_tokens_count,
            total,
        ),
        "answer_word_count_mean": mean(
            answer_word_counts,
        ),
        "generation_seconds_mean": mean(
            generation_seconds,
        ),
        "ttft_seconds_mean": mean(
            ttft_seconds,
        ),
        "tokens_per_second_mean": mean(
            tokens_per_second,
        ),
    }


def main() -> None:
    args = parse_args()

    output_path = Path(args.output)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_results = []

    for input_path in args.inputs:
        records = load_jsonl(input_path)

        model_name = records[0].get("model")

        if model_name is None:
            raise ValueError(
                f"Missing model field in {input_path}"
            )

        evaluated_records = [
            evaluate_record(
                record=record,
                min_answer_words=args.min_answer_words,
            )
            for record in records
        ]

        model_summary = summarize_model(
            evaluated_records,
        )

        model_results.append(
            {
                "model": model_name,
                "generation_file": str(
                    Path(input_path).resolve()
                ),
                **model_summary,
                "per_query": evaluated_records,
            }
        )

    report = {
        "evaluation_type": "slm_answer_quality",
        "retrieval_metrics_included": False,
        "privacy_condition": "none",
        "pii_redaction_applied": False,
        "protocol": "identical_raw_prompt",
        "models": model_results,
    }

    output_path.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            {
                key: value
                for key, value in report.items()
                if key != "models"
            },
            indent=2,
        )
    )

    for model_result in model_results:
        print("\n" + "=" * 80)
        print(f"Model: {model_result['model']}")
        print(
            f"Queries: {model_result['total_queries']}"
        )
        print(
            f"Citation precision: "
            f"{model_result['citation_precision_mean']}"
        )
        print(
            f"Hallucination rate: "
            f"{model_result['hallucination_rate']}"
        )
        print(
            f"Degeneration rate: "
            f"{model_result['degeneration_rate']}"
        )
        print(
            f"Prompt echo rate: "
            f"{model_result['prompt_echo_rate']}"
        )
        print(
            f"Usable answer rate: "
            f"{model_result['usable_answer_rate']}"
        )
        print(
            f"Grounded answer rate: "
            f"{model_result['grounded_answer_rate']}"
        )
        print(
            f"Mean TTFT: "
            f"{model_result['ttft_seconds_mean']} s"
        )
        print(
            f"Mean generation time: "
            f"{model_result['generation_seconds_mean']} s"
        )
        print(
            f"Mean throughput: "
            f"{model_result['tokens_per_second_mean']} tokens/s"
        )

    print(
        f"\nSaved evaluation to: {output_path.resolve()}"
    )


if __name__ == "__main__":
    main()