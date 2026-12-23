"""기록류 3권(가이드북·레코드북·연감) 검색 비교 실험.

    python experiments/records_eval.py

규정 3권에서는 은어와 법률 용어가 달라 키워드 검색(BM25)을 섞으면 성능이 떨어졌다.
반면 선수 이름·연도·배번·숫자가 중심인 기록류 3권에서는 키워드 검색과 문장 임베딩의 순위 역수 합(RRF)이 어떻게 다른지 30문제로 견준다.
결과는 data/processed/records_report.csv로 저장해 파이프라인 보고서와 모델 성적표에 싣는다.
"""
import csv
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

from yaio import records

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "processed" / "records_report.csv"


def flat(text: str) -> str:
    return "".join(text.split())


def load_questions(chunks) -> list[tuple[str, set[int]]]:
    with open(ROOT / "data" / "records_questions.csv", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    questions = []
    for row in rows:
        target = flat(row["phrase"])
        gold = {i for i, chunk in enumerate(chunks) if chunk.book == row["book"] and target in flat(chunk.text)}
        assert gold, f"정답 조각이 없다: {row}"
        questions.append((row["question"], gold))
    return questions


def dense_scores(model_name: str, texts: list[str], queries: list[str], e5_prefix: bool = False) -> tuple[np.ndarray, float, float]:
    t0 = time.time()
    model = SentenceTransformer(model_name, device="cpu", model_kwargs={"dtype": torch.float32})
    if model_name == records.EMBEDDER and records.INDEX.exists():
        saved = torch.load(records.INDEX, weights_only=False)
        if saved.get("embedder") == model_name and saved.get("texts") == texts:
            docs = saved["docs"].cpu().numpy()
            build_sec = time.time() - t0
        else:
            passages = [f"passage: {t}" for t in texts] if e5_prefix else texts
            docs = model.encode(passages, batch_size=32, normalize_embeddings=True)
            build_sec = time.time() - t0
    else:
        passages = [f"passage: {t}" for t in texts] if e5_prefix else texts
        docs = model.encode(passages, batch_size=32, normalize_embeddings=True)
        build_sec = time.time() - t0
    q_times, rows = [], []
    for q in queries:
        qs = time.time()
        q_text = f"query: {records.clean_text(q)}" if e5_prefix else records.clean_text(q)
        q_vec = model.encode([q_text], normalize_embeddings=True)
        rows.append((q_vec @ docs.T)[0])
        q_times.append((time.time() - qs) * 1000)
    return np.array(rows), build_sec, float(np.median(q_times))


def evaluate(method: str, scores: np.ndarray, questions, build_sec: float, query_ms: float) -> dict:
    order = (-scores).argsort(axis=1, kind="stable")
    ranks = np.empty_like(order)
    for row_idx in range(len(order)):
        ranks[row_idx, order[row_idx]] = np.arange(scores.shape[1])
    best = [min(int(ranks[q_idx, idx]) for idx in gold) + 1 for q_idx, (_, gold) in enumerate(questions)]
    n = len(best)
    row = {
        "method": method,
        "questions": n,
        "top1": sum(b <= 1 for b in best) / n,
        "top3": sum(b <= 3 for b in best) / n,
        "top5": sum(b <= 5 for b in best) / n,
        "top10": sum(b <= 10 for b in best) / n,
        "mrr": float(np.mean([1.0 / b for b in best])),
        "build_sec": round(build_sec, 1),
        "query_ms": round(query_ms, 1),
    }
    print(f"{method:34s} 1위 {int(row['top1']*n):2d}/{n} · 5위 안 {int(row['top5']*n):2d}/{n} ({row['top5']:.0%}) · 10위 안 {int(row['top10']*n):2d}/{n} · MRR {row['mrr']:.3f} · 검색 {row['query_ms']:.1f}ms")
    return row


def main():
    chunks = records.build_chunks()
    texts = [f"{c.id} [{c.title}]\n{c.text}" for c in chunks]
    questions = load_questions(chunks)
    queries = [q for q, _ in questions]
    print(f"기록류 조각 {len(chunks)}개 · 평가 질문 {len(questions)}개")

    t0 = time.time()
    bm25 = records.BM25Index(texts)
    bm25_build = time.time() - t0
    q_times, kw_rows = [], []
    for q in queries:
        qs = time.time()
        kw_rows.append(bm25.score(q))
        q_times.append((time.time() - qs) * 1000)
    kw_scores = np.array(kw_rows)
    kw_ms = float(np.median(q_times))

    rows = [evaluate("키워드 검색(BM25)", kw_scores, questions, bm25_build, kw_ms)]
    minilm_scores, minilm_sec, minilm_ms = dense_scores(
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", texts, queries, e5_prefix=False
    )
    rows.append(evaluate("문장 임베딩(MiniLM-L12)", minilm_scores, questions, minilm_sec, minilm_ms))

    e5_scores, e5_sec, e5_ms = dense_scores(records.EMBEDDER, texts, queries, e5_prefix=True)
    rows.append(evaluate("문장 임베딩(multilingual-e5-small)", e5_scores, questions, e5_sec, e5_ms))

    hybrid_scores = np.array([records.rrf_fuse(e5_scores[i], kw_scores[i]) for i in range(len(queries))])
    rows.append(evaluate("하이브리드(e5-small + BM25 RRF)", hybrid_scores, questions, round(e5_sec + bm25_build, 1), round(e5_ms + kw_ms, 1)))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"결과를 {OUT.relative_to(ROOT)}에 저장했다")


if __name__ == "__main__":
    main()
