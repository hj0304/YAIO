"""FA 기사 제목 신뢰 등급 분류기를 고른 비교 실험. 실행: python experiments/rumor_models.py [--finetune] [--base] [--llm]

견주는 방법
- keyword: 키워드 규칙(yaio/rumors.py의 기준선). 학습하지 않는다
- tfidf: 글자 1~3묶음 TF-IDF + 로지스틱 회귀
- embedding: 문장 임베딩(multilingual-e5-small, 얼려 둠) + 로지스틱 회귀
- finetune: 한국어 인코더(klue/roberta-small, 6800만 개) 전체 파인튜닝. --finetune을 줄 때만 돈다(노트북 CPU에서 25분쯤)
- lora: 같은 인코더에 LoRA(r=8, query·value)만 학습. --finetune을 줄 때만 돈다
- finetune_base: 더 큰 인코더(klue/roberta-base, 1억 1천만 개) 전체 파인튜닝. --base를 줄 때만 돈다(한 걸음이 세 배쯤 느려 한 시간 넘게 걸린다).
  화면과 도구에 쓰는 모델(yaio/rumors.py의 ENCODER)이 이것이다
- llm: 라벨링 지침만 주고 LLM(Gemini 무료 등급)에게 50건씩 묻는다. 학습하지 않는다. --llm을 줄 때만 돈다(요청 7번)

검증은 두 가지다.
- 5겹 교차 검증: 전체를 다섯으로 나눠 돌아가며 평가한다. 같은 계약을 다룬 기사가 학습과 평가에 함께 들어갈 수 있어 후하게 나온다
- 기간 교차: 2020~2023 시장 기사로 학습해 2024~2027 시장 기사를 평가하고, 반대로도 한다. 선수와 계약이 겹치지 않는다

점수는 macro-F1(네 등급의 F1 평균)과 정확도다. 파인튜닝은 검증용 자료를 따로 떼지 않고 정한 에폭만큼 돈다.
"""

import argparse
import re
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline

from yaio import rumors
from yaio.pipeline import OUTPUT_DIR

EMBEDDER = "intfloat/multilingual-e5-small"
SMALL, BASE = "klue/roberta-small", "klue/roberta-base"
_vectors, _answers = {}, {}


def splits(data: pd.DataFrame) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """(검증 이름, 학습 줄, 평가 줄) 목록."""
    folds = StratifiedKFold(5, shuffle=True, random_state=0).split(data.title, data.label)
    early, late = np.flatnonzero(data.period == "2020-2023"), np.flatnonzero(data.period == "2024-2027")
    return [("5겹", train, test) for train, test in folds] + [("앞→뒤", early, late), ("뒤→앞", late, early)]


def keyword(train_titles, train_labels, test_titles):
    return [rumors.keyword_label(title) for title in test_titles], 0


def tfidf(train_titles, train_labels, test_titles):
    model = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3), sublinear_tf=True),
                          LogisticRegression(C=10, max_iter=2000, class_weight="balanced"))
    model.fit(train_titles, train_labels)
    return model.predict(test_titles), model[-1].coef_.size


def embedding(train_titles, train_labels, test_titles):
    def embed(titles):
        missing = [title for title in titles if title not in _vectors]
        if missing:
            from sentence_transformers import SentenceTransformer
            encoder = _vectors.setdefault("_model", SentenceTransformer(EMBEDDER, device="cpu"))
            _vectors.update(zip(missing, encoder.encode(["query: " + title for title in missing], normalize_embeddings=True)))
        return np.stack([_vectors[title] for title in titles])

    model = LogisticRegression(C=10, max_iter=2000, class_weight="balanced").fit(embed(train_titles), train_labels)
    return model.predict(embed(test_titles)), model.coef_.size


def finetune(train_titles, train_labels, test_titles, encoder=SMALL, lora=False):
    tokenizer, model = rumors.finetune(train_titles, train_labels, encoder, lora)
    return rumors.predict(tokenizer, model, test_titles), sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def lora(train_titles, train_labels, test_titles):
    return finetune(train_titles, train_labels, test_titles, lora=True)


def finetune_base(train_titles, train_labels, test_titles):
    return finetune(train_titles, train_labels, test_titles, encoder=BASE)


def llm(train_titles, train_labels, test_titles, size=50):
    from yaio.rules_chat import chat

    missing = [title for title in test_titles if title not in _answers]
    for start in range(0, len(missing), size):
        batch = missing[start:start + size]
        reply, _ = chat(rumors.GUIDE + "\n\n제목마다 한 줄씩 `번호: 등급`으로만 답한다. 등급은 official, sourced, speculation, mention 가운데 하나다.",
                     "\n".join(f"{number}: {title}" for number, title in enumerate(batch, 1)))
        found = {int(number): label for number, label in re.findall(r"(\d+)\s*[:.]\s*`?(official|sourced|speculation|mention)", reply)}
        _answers.update({title: found.get(number, "mention") for number, title in enumerate(batch, 1)})
        time.sleep(5)
    return [_answers[title] for title in test_titles], 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--finetune", action="store_true", help="인코더 파인튜닝과 LoRA도 돌린다(CPU에서 수십 분)")
    parser.add_argument("--base", action="store_true", help="더 큰 인코더의 파인튜닝도 돌린다(CPU에서 한 시간쯤)")
    parser.add_argument("--llm", action="store_true", help="LLM에게 지침만 주고 묻는 방법도 돌린다(.env의 GEMINI_API_KEY)")
    parser.add_argument("--only", help="이 방법만 돌린다(쉼표로 여러 개)")
    args = parser.parse_args()
    data = rumors.load_labeled()
    titles, labels = data.title.to_numpy(), data.label.to_numpy()
    print(f"기사 제목 {len(data)}건 · " + ", ".join(f"{rumors.NAMES[label]} {count}" for label, count in data.label.value_counts().items()))
    methods = [keyword, tfidf, embedding] + ([finetune, lora] if args.finetune else []) + ([finetune_base] if args.base else []) + ([llm] if args.llm else [])
    if args.only:
        methods = [method for method in methods if method.__name__ in args.only.split(",")]
    rows, predictions = [], pd.DataFrame({"title": titles, "label": labels})
    for method in methods:
        for name, train, test in splits(data):
            start = time.time()
            predicted, parameters = method(titles[train], labels[train], titles[test])
            rows.append({"method": method.__name__, "split": name, "test": len(test), "parameters": parameters, "seconds": time.time() - start,
                         "macro_f1": f1_score(labels[test], predicted, average="macro"), "accuracy": accuracy_score(labels[test], predicted),
                         **{f"f1_{label}": score for label, score in zip(rumors.LABELS, f1_score(labels[test], predicted, average=None, labels=rumors.LABELS))}})
            print(f"{method.__name__:9s} {name} macro-F1 {rows[-1]['macro_f1']:.3f} 정확도 {rows[-1]['accuracy']:.3f} ({rows[-1]['seconds']:.0f}초)", flush=True)
            if name == "5겹":
                predictions.loc[test, method.__name__] = predicted
        report = save(pd.DataFrame(rows), predictions)  # 방법 하나가 끝날 때마다 저장해, 뒤의 방법이 실패해도 앞의 결과가 남는다
    pd.set_option("display.width", 220)
    print(report.round(3).to_string(index=False))


def save(results: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    """방법과 검증 방식별 점수 표를 만들어 저장한다. 5겹은 겹마다의 평가 건수로 가중해 하나로 묶는다."""
    weighted = lambda group: pd.Series({
        **{column: np.average(group[column], weights=group.test) for column in results.columns if column.startswith(("macro_f1", "accuracy", "f1_"))},
        "test": group.test.sum(), "parameters": group.parameters.iloc[0], "seconds": group.seconds.sum(),
    })
    report = results.groupby(["method", "split"], sort=False)[results.columns.tolist()].apply(weighted).reset_index()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    # 이번에 돌리지 않은 방법의 결과는 앞서 저장한 것을 그대로 둔다
    for name, table, key in [("rumor_report", report, "method"), ("rumor_predictions", predictions, None)]:
        path = OUTPUT_DIR / f"{name}.csv"
        if path.exists():
            old = pd.read_csv(path)
            if key:
                table = pd.concat([old[~old[key].isin(table[key])], table], ignore_index=True)
            elif len(old) == len(table):
                table = old.assign(**{column: table[column] for column in table.columns})
        table.to_csv(path, index=False, encoding="utf-8-sig")
    return report


if __name__ == "__main__":
    main()
