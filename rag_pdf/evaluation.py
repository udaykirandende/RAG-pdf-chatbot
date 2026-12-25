"""Transparent offline evaluation metrics for retrieval and annotated answers."""
import argparse
import json
import math
import statistics
from pathlib import Path


def precision_at_k(retrieved: list[str], relevant: set[str], k: int = 5) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    return sum(x in relevant for x in retrieved[:k]) / k


def recall_at_k(retrieved: list[str], relevant: set[str], k: int = 5) -> float:
    if not relevant:
        return 0.0
    return sum(x in relevant for x in retrieved[:k]) / len(relevant)


def reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    for rank, item in enumerate(retrieved, start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: list[str], relevant: set[str], k: int = 5) -> float:
    dcg = sum((1.0 / math.log2(rank + 1))
              for rank, item in enumerate(retrieved[:k], start=1) if item in relevant)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg else 0.0


def token_f1(prediction: str, reference: str) -> float:
    pred, gold = prediction.lower().split(), reference.lower().split()
    if not pred or not gold:
        return float(pred == gold)
    common = {}
    for token in pred:
        common[token] = common.get(token, 0) + 1
    overlap = 0
    for token in gold:
        if common.get(token, 0):
            overlap += 1
            common[token] -= 1
    if not overlap:
        return 0.0
    precision, recall = overlap / len(pred), overlap / len(gold)
    return 2 * precision * recall / (precision + recall)


def normalize_citation(value: str) -> str:
    return " ".join(str(value).replace("\u202f", " ").replace("\u00a0", " ").lower().split())


def citation_scores(predicted: set[str], gold: set[str]) -> tuple[float, float]:
    predicted = {normalize_citation(x) for x in predicted if str(x).strip()}
    gold = {normalize_citation(x) for x in gold if str(x).strip()}
    if not predicted and not gold:
        return 0.0, 0.0
    precision = len(predicted & gold) / len(predicted) if predicted else 0.0
    recall = len(predicted & gold) / len(gold) if gold else 0.0
    return precision, recall


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


def evaluate(dataset: dict, k: int = 5) -> dict:
    rows = dataset.get("queries", [])
    if not rows:
        raise ValueError("Dataset must contain at least one query")
    p, r, rr, ndcg, cprec, crec, support, latencies = [], [], [], [], [], [], [], []
    for row in rows:
        retrieved = row.get("retrieved_ids", [])
        relevant = set(row.get("relevant_ids", []))
        p.append(precision_at_k(retrieved, relevant, k))
        r.append(recall_at_k(retrieved, relevant, k))
        rr.append(reciprocal_rank(retrieved, relevant))
        ndcg.append(ndcg_at_k(retrieved, relevant, k))
        if "predicted_citations" in row and "gold_citations" in row:
            predicted, gold = set(row["predicted_citations"]), set(row["gold_citations"])
            # Citation metrics are averaged only over rows with at least one
            # annotated citation; empty/empty is not counted as a perfect score.
            if predicted or gold:
                cp, cr = citation_scores(predicted, gold)
                cprec.append(cp)
                crec.append(cr)
        if "supported_claims" in row and "total_claims" in row and row["total_claims"]:
            support.append(row["supported_claims"] / row["total_claims"])
        if "latency_ms" in row:
            latencies.append(float(row["latency_ms"]))
    result = {
        f"precision@{k}": statistics.mean(p),
        f"recall@{k}": statistics.mean(r),
        "mrr": statistics.mean(rr),
        f"ndcg@{k}": statistics.mean(ndcg),
        "queries": len(rows),
        "note": "Scores reflect only the supplied labeled dataset."
    }
    if cprec:
        result["citation_precision"] = statistics.mean(cprec)
        result["citation_recall"] = statistics.mean(crec)
    if support:
        result["evidence_support_ratio"] = statistics.mean(support)
    if latencies:
        result["latency_ms_mean"] = statistics.mean(latencies)
        result["latency_ms_p50"] = percentile(latencies, .50)
        result["latency_ms_p95"] = percentile(latencies, .95)
    if all("prediction" in x and "reference_answer" in x for x in rows):
        result["answer_token_f1"] = statistics.mean(
            token_f1(x["prediction"], x["reference_answer"]) for x in rows
        )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="data/evaluation_sample.json")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--output", default="")
    args = parser.parse_args()
    data = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    report = evaluate(data, args.k)
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.output:
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
