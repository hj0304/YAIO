"""규정집 검색 비교: 질문의 정답 조각이 상위 몇 번째에 나오는지와 걸린 시간을 잰다.

    python experiments/rules_retrieval.py                # 키워드 검색(BM25)만
    python experiments/rules_retrieval.py nlpai-lab/KURE-v2   # 임베딩 모델과, 키워드 검색을 합친 결과
    python experiments/rules_retrieval.py nlpai-lab/KURE-v2 rules_questions_holdout.csv   # 다른 질문 파일(data 폴더)로

질문 60개(data/rules_questions.csv)는 조문을 읽고 손으로 만들었다. 조문 이름이 맞고 정답 문구까지 든 조각만 정답으로 센다.
"""
import csv
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from yaio.rules import build_chunks

ROOT = Path(__file__).resolve().parent.parent
TERMS = ["경쟁균형세", "보상선수", "보호선수", "아시아쿼터", "피치클락", "와일드카드", "준플레이오프", "플레이오프", "포스트시즌", "체크스윙", "비디오판독",
         "신인드래프트", "샐러리캡", "자유계약선수", "임의해지선수", "보류선수", "육성선수", "인필드플라이", "스트라이크존", "퓨처스리그"]


def flat(text: str) -> str:
    return "".join(text.split())


def load_questions(chunks, filename: str) -> list[tuple[str, set[int]]]:
    with open(ROOT / "data" / filename, encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    questions = []
    for row in rows:
        gold = {i for i, chunk in enumerate(chunks) if chunk.id in row["article"].split("|") and flat(row["phrase"]) in flat(chunk.text)}
        assert gold, f"정답 조각이 없다: {row}"
        questions.append((row["question"], gold))
    return questions


def bm25_scores(texts: list[str], queries: list[str]) -> np.ndarray:
    from kiwipiepy import Kiwi

    kiwi = Kiwi()
    for term in TERMS:
        kiwi.add_user_word(term, "NNP")
    keep = ("N", "V", "SL", "SN", "XR", "MM", "MAG")  # 조사·어미·기호를 빼고 뜻이 있는 말만 남긴다
    tokenize = lambda text: [t.form.lower() for t in kiwi.tokenize(text) if t.tag.startswith(keep)]
    docs = [Counter(tokenize(text)) for text in texts]
    length = np.array([sum(doc.values()) for doc in docs])
    df = Counter(word for doc in docs for word in doc)
    scores = np.zeros((len(queries), len(texts)))
    for q, query in enumerate(queries):
        for word in set(tokenize(query)):
            if word in df:
                tf = np.array([doc[word] for doc in docs])
                idf = math.log(1 + (len(docs) - df[word] + 0.5) / (df[word] + 0.5))
                scores[q] += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * length / length.mean()))
    return scores


def embedding_scores(name: str, texts: list[str], queries: list[str]) -> tuple[np.ndarray, dict]:
    import torch

    start = time.time()
    if name.endswith("KURE-v2"):
        from sentence_transformers import MultiVectorEncoder as Encoder
    else:
        from sentence_transformers import SentenceTransformer as Encoder
    model = Encoder(name, device="cpu", model_kwargs={"dtype": torch.float32})
    loaded = time.time()
    docs = model.encode_document(texts, batch_size=8)
    encoded = time.time()
    scores, seconds = [], []
    for query in queries:
        begin = time.time()
        scores.append(np.asarray(model.similarity(model.encode_query([query]), docs), dtype=float)[0])
        seconds.append(time.time() - begin)
    return np.array(scores), {"불러오기": loaded - start, "조각 전체 변환": encoded - loaded, "질문 하나 검색": float(np.median(seconds))}


def ranks(scores: np.ndarray) -> np.ndarray:
    return (-scores).argsort(axis=1, kind="stable").argsort(axis=1)


def report(label: str, scores: np.ndarray, questions) -> list[int]:
    rank = ranks(scores)
    best = [min(int(rank[q, i]) for i in gold) + 1 for q, (_, gold) in enumerate(questions)]
    at = lambda k: sum(b <= k for b in best)
    print(f"{label:28s} 1위 {at(1):2d}/{len(best)} · 3위 안 {at(3):2d} · 5위 안 {at(5):2d} ({at(5) / len(best):.0%}) · 10위 안 {at(10):2d} · MRR {np.mean([1 / b for b in best]):.3f}")
    return best


def main():
    chunks = build_chunks()
    texts = [f"{chunk.id} [{chunk.title}]\n{chunk.text}" for chunk in chunks]
    filename = next((arg for arg in sys.argv[1:] if arg.endswith(".csv")), "rules_questions.csv")
    tag = Path(filename).stem.removeprefix("rules_questions")  # 기본 질문 파일은 "", 나머지는 "_holdout"처럼 결과 이름 뒤에 붙는다
    models = [arg for arg in sys.argv[1:] if not arg.endswith(".csv")]
    questions = load_questions(chunks, filename)
    queries = [question for question, _ in questions]
    print(f"조각 {len(chunks)}개 · 질문 {len(questions)}개")
    keyword = bm25_scores(texts, queries)
    results = {"BM25": report("키워드(BM25)", keyword, questions)}
    for name in models:
        scores, seconds = embedding_scores(name, texts, queries)
        short = name.split("/")[-1]
        results[short] = report(short, scores, questions)
        results[f"{short}+BM25"] = report(f"{short[:18]} + BM25", 1 / (60 + ranks(scores)) + 1 / (60 + ranks(keyword)), questions)
        print("   " + " · ".join(f"{key} {value:.2f}초" for key, value in seconds.items()))
        np.save(ROOT / "data" / "processed" / f"rules_scores_{short}{tag}.npy", scores)
    out = ROOT / "data" / "processed" / f"rules_retrieval_{'_'.join(n.split('/')[-1] for n in models) or 'bm25'}{tag}.json"
    out.write_text(json.dumps(results, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
