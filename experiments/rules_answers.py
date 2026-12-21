"""규정 질문에 답하는 모델 비교: 같은 조문을 주고 답이 맞는지와 걸린 시간을 잰다.

    python experiments/rules_answers.py http://localhost:11434/v1 qwen3.5:4b
    python experiments/rules_answers.py https://(API 주소)/v1 (모델 이름) --key-env (키를 넣어 둔 환경 변수 이름) --top 10

OpenAI 형식(/chat/completions)을 받는 곳이면 로컬(Ollama)이든 외부 API든 주소만 바꿔 쓴다. 키는 환경 변수나 .env에서 읽는다.
조문은 rules_retrieval.py가 저장한 KURE-v2 검색 점수의 상위 --top개를 그대로 준다. 모델마다 같은 조문을 받으므로 차이는 답변 모델에서만 난다.
채점은 data/rules_questions.csv의 answer 열로 한다. &로 나눈 묶음이 모두, 묶음 안에서는 |로 나눈 말 가운데 하나가 답에 있어야 정답이다.
낱말이 들었는지만 보므로 어림값이다. 답은 data/processed에 남기니 직접 읽어 확인한다.
"""
import argparse
import csv
import re
import time
from pathlib import Path

import numpy as np

from yaio.rules import build_chunks
from yaio.rules_chat import NOT_FOUND, SYSTEM, chat, rules_prompt

ROOT = Path(__file__).resolve().parent.parent


def flat(text: str) -> str:
    return re.sub(r"[\s,]", "", text).lower()


def is_correct(answer: str, key: str) -> bool:
    text = flat(answer)

    def has(word: str) -> bool:
        word = flat(word)
        # "300만"이 "3300만"에, "50"이 "500"에, "3"이 "3.5"에 걸리지 않게 숫자로 시작하거나 끝나는 말은 앞뒤 숫자를 막는다
        pattern = (r"(?<![\d.])" if word[0].isdigit() else "") + re.escape(word) + (r"(?!\.?\d)" if word[-1].isdigit() else "")
        return re.search(pattern, text) is not None

    return all(any(has(word) for word in group.split("|")) for group in key.split("&"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    parser.add_argument("model")
    parser.add_argument("--key-env", default="", help="API 키가 든 환경 변수 이름. 로컬 모델은 비운다")
    parser.add_argument("--top", type=int, default=3, help="모델에 줄 조문 조각 수")
    parser.add_argument("--effort", default="none", help="생각 단계 세기. 이 값을 받지 않는 모델에는 빈 문자열을 준다")
    parser.add_argument("--limit", type=int, help="앞에서부터 이 수만큼만 묻는다")
    parser.add_argument("--questions", default="rules_questions.csv", help="data 폴더의 질문 파일")
    parser.add_argument("--pause", type=float, default=0, help="질문 사이에 쉬는 초. 분당 요청 한도가 있는 무료 API에 쓴다")
    args = parser.parse_args()

    chunks = build_chunks()
    tag = Path(args.questions).stem.removeprefix("rules_questions")
    scores = np.load(ROOT / "data" / "processed" / f"rules_scores_KURE-v2{tag}.npy")
    with open(ROOT / "data" / args.questions, encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert scores.shape == (len(rows), len(chunks)), "검색 점수가 지금 조각·질문과 맞지 않는다. rules_retrieval.py를 다시 돌린다"

    results = []
    for number, (row, score) in enumerate(list(zip(rows, scores))[:args.limit], 1):
        picked = [chunks[i] for i in (-score).argsort(kind="stable")[:args.top]]
        found = any(c.id in row["article"].split("|") and flat(row["phrase"]) in flat(c.text) for c in picked)
        answer, seconds = chat(SYSTEM, rules_prompt(picked, row["question"]), args.url, args.model, args.key_env, args.effort)
        time.sleep(args.pause)
        correct = is_correct(answer, row["answer"])
        results.append({"번호": number, "질문": row["question"], "조문 있음": int(found), "정답": int(correct), "초": round(seconds, 1), "답": answer})
        print(f"{number:2d} {'O' if correct else 'X'} {'조문 있음' if found else '조문 없음'} {seconds:5.1f}초 | {row['question']} → {answer[:90]!r}", flush=True)

    name = re.sub(r"[^\w.-]", "_", args.model)
    out = ROOT / "data" / "processed" / f"rules_answers_{name}_top{args.top}{tag}.csv"
    with open(out, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    hit = [r for r in results if r["조문 있음"]]
    miss = [r for r in results if not r["조문 있음"]]
    right = sum(r["정답"] for r in results)
    print(f"\n{args.model} · 조문 {args.top}개 · 정답 {right}/{len(results)} ({right / len(results):.0%})"
          f" · 정답 조문을 받았을 때 {sum(r['정답'] for r in hit)}/{len(hit)}"
          f" · 못 받았을 때 {sum(r['정답'] for r in miss)}/{len(miss)}, 그중 모른다고 답함 {sum(NOT_FOUND in r['답'] for r in miss)}"
          f" · 질문당 {np.median([r['초'] for r in results]):.1f}초(중앙값)")


if __name__ == "__main__":
    main()
