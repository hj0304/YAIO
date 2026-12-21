"""FA 기사 제목의 신뢰 등급 분류. 실행: python -m yaio.rumors "기사 제목" (모델 학습은 python -m yaio.rumors --train)

스토브리그 기사는 확정 발표부터 추측까지 섞여 나온다. 제목만 보고 네 등급으로 나눠, 무엇을 믿어도 되는지 가려 준다.

- official(공식 발표): 계약 체결·잔류·이적 확정, KBO의 FA 공시처럼 확정된 사실이 제목의 중심이다.
- sourced(당사자발 구체 보도): 협상의 구체 내용(제안, 금액, 만남, 구단 방침)을 구단·에이전트·선수 본인의 말이나 단독 취재로 전한다.
- speculation(기자 관측): 누가 어디로 갈지, 얼마를 받을지에 대한 전망·추측·소문이다.
- mention(단순 언급): 새 이적 정보가 없다. 계약 뒤 소감과 인터뷰, 사후 평가, 현황 정리, 제도 설명.

라벨 데이터는 data/raw/rumors/labeled.csv다(저장소에 올리지 않는다). 라벨을 붙인 기준과 모으는 방법은 data/README.md에 있다.
어떤 모델을 쓸지 고른 비교는 experiments/rumor_models.py에 있다.

등급을 매길 때는 한국어 인코더(klue/roberta-base)를 파인튜닝한 모델(data/processed/rumor_model)을 쓴다. 모델을 아직 학습하지 않았으면 키워드 규칙으로 답한다.
"""

import functools
import re
import sys
from pathlib import Path

import pandas as pd

from .data import RAW_DIR

LABELS = ["official", "sourced", "speculation", "mention"]
NAMES = {"official": "공식 발표", "sourced": "당사자발 구체 보도", "speculation": "기자 관측", "mention": "단순 언급"}
LABELED_FILE = "rumors/labeled.csv"
# experiments/rumor_models.py가 견준 방법. 보고서와 모델 성적표에 이 이름으로 적는다
METHODS = {"keyword": "키워드 규칙(기준선)", "tfidf": "글자 TF-IDF + 로지스틱 회귀", "embedding": "문장 임베딩(얼림) + 로지스틱 회귀",
           "finetune": "작은 인코더(roberta-small) 전체 파인튜닝", "lora": "작은 인코더(roberta-small) LoRA",
           "finetune_base": "큰 인코더(roberta-base) 전체 파인튜닝",
           "llm": "LLM에 지침만 주고 묻기(학습 없음)"}
MODEL_DIR = Path(__file__).resolve().parent.parent / "data" / "processed" / "rumor_model"
ENCODER = "klue/roberta-base"  # klue/roberta-small보다 세 배쯤 느리지만(노트북 CPU에서 20분쯤) 교차 검증 점수가 높다
MAX_LENGTH, BATCH = 64, 16
# 사람이든 LLM이든 라벨을 붙일 때 보는 지침
GUIDE = """KBO FA 기사 제목을 네 가지 신뢰 등급 가운데 하나로 나눈다. 제목만 보고 판단한다.
- official: 계약 체결·잔류·이적 확정, KBO의 FA 자격·승인 선수 공시처럼 확정된 사실이 제목의 중심이다. 계약 조건에 선수 소감 한마디가 붙은 계약 당일 기사도 여기다.
- sourced: 아직 끝나지 않았거나 막 끝난 협상의 구체 내용(제안, 오퍼, 금액, 만남, 횟수, 일정, 구단 방침)을 구단 프런트, 에이전트, 선수 본인의 말이나 단독 취재로 전한다. 끝에 물음표가 붙어도 그런 구체 내용이 있으면 여기다. 계약 뒤에 밝혀진 협상 막후도 여기다.
- speculation: 누가 어디로 갈지, 얼마를 받을지, 시장이 어떻게 될지에 대한 전망·추측·소문이다. 당사자가 밝힌 구체 내용이 없다. 감독이나 동료의 바람만 있는 경우도 여기다.
- mention: 새 이적 정보가 없다. 계약 뒤 소감·인터뷰·일문일답, 사후 평가와 논평, 현황 정리, 제도 설명, 통계, 계약 사실이 배경으로만 나오는 분석.
겹치면 official, sourced, speculation, mention 순서로 먼저 맞는 것을 고른다."""

# 기준선: 위에서부터 처음 맞는 규칙의 등급을 준다. 어느 것도 맞지 않으면 mention이다
_QUOTE = r"[\"“”]"
_ENDS_WITH_GUESS = r"(까|나|는|은)\s*[?…·.\s]*$|\?"
KEYWORD_RULES = [
    ("mention", r"인터뷰|일문일답|현장스케치|손편지|시선\]|결산"),
    ("official", r"오피셜|공식\s?발표|공시|명단 공개"),
    ("sourced", rf"단독|(?=.*{_QUOTE})(?=.*(협상|제안|오퍼|제시|만남|만나|접촉|조건|에이전트|단장))"),
    ("speculation", rf"{_ENDS_WITH_GUESS}|전망|유력|예상|어디로|얼마|조짐|임박|변수|[가-힣]설\b"),
    ("official", r"\d+억.*(계약|영입|사인|도장|잔류|[가-힣A-Za-z]행)|(계약|영입|잔류).*\d+억"),
]


def load_labeled(data_dir=RAW_DIR) -> pd.DataFrame:
    """라벨이 붙은 기사 제목. 컬럼은 title, label, period(수집한 시장 기간), press, url이다."""
    return pd.read_csv(Path(data_dir) / LABELED_FILE, encoding="utf-8-sig")


def keyword_label(title: str) -> str:
    """키워드 규칙으로 매긴 등급. 학습한 모델과 견줄 기준선이다."""
    return next((label for label, pattern in KEYWORD_RULES if re.search(pattern, title)), "mention")


def finetune(titles, labels, encoder: str = ENCODER, lora: bool = False, seed: int = 0):
    """인코더를 제목 분류에 맞춰 학습한다. (토크나이저, 모델)을 돌려준다.

    lora면 인코더는 얼려 두고 어텐션의 query, value에 붙인 저랭크 행렬(r=8)과 분류 층만 학습한다.
    검증용 자료를 따로 떼지 않고 정한 에폭만큼 돈다(전체 10, LoRA 20).
    """
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(encoder)
    model = AutoModelForSequenceClassification.from_pretrained(encoder, num_labels=len(LABELS))
    if lora:
        from peft import LoraConfig, get_peft_model
        model = get_peft_model(model, LoraConfig(task_type="SEQ_CLS", r=8, lora_alpha=16, lora_dropout=0.1, target_modules=["query", "value"]))
    epochs = 20 if lora else 10  # LoRA는 학습하는 가중치가 적어 학습률을 높이고 더 오래 돌린다
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=5e-4 if lora else 3e-5, weight_decay=0.01)
    steps = epochs * -(-len(titles) // BATCH)
    schedule = get_linear_schedule_with_warmup(optimizer, int(0.1 * steps), steps)
    titles = list(titles)
    target = torch.tensor([LABELS.index(label) for label in labels])
    model.train()
    for _ in range(epochs):
        order = torch.randperm(len(target))
        for start in range(0, len(target), BATCH):
            rows = order[start:start + BATCH]
            batch = tokenizer([titles[row] for row in rows], padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
            model(**batch, labels=target[rows], return_dict=True).loss.backward()  # klue/roberta-small은 설정 탓에 LoRA를 씌우면 튜플을 돌려줘 명시한다
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
    return tokenizer, model.eval()


def predict(tokenizer, model, titles) -> list[str]:
    """제목마다 등급. 모델이 내는 확률은 학습 자료에 맞춰져 거의 늘 1에 가까우므로 믿을 만한 정도로 쓰지 않는다."""
    import torch

    titles, labels = list(titles), []
    with torch.no_grad():
        for start in range(0, len(titles), 64):
            batch = tokenizer(titles[start:start + 64], padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
            labels += [LABELS[index] for index in model(**batch, return_dict=True).logits.argmax(1)]
    return labels


def train(data_dir=RAW_DIR, lora: bool = False) -> None:
    """라벨이 붙은 제목 전부로 학습해 MODEL_DIR에 저장한다. LoRA로 학습했으면 인코더에 합쳐서 저장한다."""
    data = load_labeled(data_dir)
    tokenizer, model = finetune(data.title, data.label, lora=lora)
    if lora:
        model = model.merge_and_unload()
    model.save_pretrained(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)


@functools.cache
def _saved():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL_DIR), AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).eval()


def grade(titles: list[str]) -> dict:
    """기사 제목마다 신뢰 등급을 매긴다. 학습한 모델이 없으면 키워드 규칙으로 매긴다."""
    titles = [title.strip() for title in titles if title.strip()]
    if (MODEL_DIR / "config.json").exists():
        labels, method = predict(*_saved(), titles), f"제목 분류에 맞춰 학습한 한국어 인코더({ENCODER})"
    else:
        labels, method = [keyword_label(title) for title in titles], "키워드 규칙(학습한 모델이 없다)"
    rows = [{"제목": title, "등급": NAMES[label]} for title, label in zip(titles, labels)]
    return {"출처": "YAIO 루머 신뢰 등급", "방법": method, "기사": rows,
            "설명": "제목만 보고 매긴 등급이다. 공식 발표, 당사자발 구체 보도, 기자 관측, 단순 언급 순으로 믿을 만하다. 본문은 보지 않는다. "
                    "분류가 얼마나 맞는지는 모델 성적표(model_scorecard)에 있다."}


def main():
    if "--train" in sys.argv:
        train(lora="--lora" in sys.argv)
        print(f"{MODEL_DIR}에 저장했다")
        return
    for row in grade(sys.argv[1:])["기사"]:
        print(f"{row['등급']} | {row['제목']}")


if __name__ == "__main__":
    main()
