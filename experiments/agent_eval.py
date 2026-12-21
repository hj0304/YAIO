"""질의응답 Agent 평가: 자체 질문 50여 개에 답하게 하고, 답이 맞는지와 지어낸 숫자가 있는지를 센다.

    python experiments/agent_eval.py --pause 8            # Gemini 무료 등급(분당 15회)에 맞춰 쉬어 가며
    python experiments/agent_eval.py --local              # 노트북의 Ollama 모델로
    python experiments/agent_eval.py --baseline --pause 4 # 기준선: 도구 없이 같은 모델에게만 묻는다

질문과 정답은 data/agent_questions.csv에 있다. 정답은 글자로 적지 않고 "@도구:인자>경로"로 적어, 평가할 때 도구 결과에서 꺼낸다.
그래서 데이터를 새로 넣어 값이 바뀌어도 평가가 낡지 않는다. 찾는 값이 없어진 질문(미계약 선수가 계약한 경우 등)은 건너뛴다.
- 정답: &로 나눈 묶음이 모두, 묶음 안에서는 |로 나눈 것 가운데 하나가 답에 있어야 한다(rules_answers.py와 같은 낱말 채점, 어림값).
- 지어낸 숫자: 답에 나온 숫자 가운데 질문에도 도구 결과에도 없는 것. 기준선은 도구가 없으므로 질문에 없는 숫자가 모두 해당한다.
- 근거 표기: 답에 도구 결과의 출처나 조문 이름이 적혀 있는지.
"""
import argparse
import csv
import re
import time
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
from rules_answers import flat, is_correct

from yaio import agent, tools

ROOT = Path(__file__).resolve().parent.parent
BASELINE = "너는 KBO 프로야구에 대해 답하는 도우미다. 세 문장 이내로 답한다."


def lookup(expression: str) -> list[str]:
    """'@도구:인자>경로'가 가리키는 값을 낱말로 나눠 준다. 경로의 숫자는 목록의 순서, 'k=v'는 그 값을 가진 항목, '#n'은 n번째 낱말이다."""
    call, *path = expression[1:].split(">")
    name, *args = call.split(":")
    value = getattr(tools, name)(*[int(arg) if arg.isdigit() else arg for arg in args])
    for step in path:
        if step.startswith("#"):
            value = str(value).split()[int(step[1:])]
        elif "=" in step:
            key, wanted = step.split("=", 1)
            value = next(item for item in value if str(item[key]) == wanted)
        else:
            value = value[int(step)] if isinstance(value, list) else value[step]
    return [word for word in re.split(r"[~\s→]+", str(value).lstrip("+-")) if word]


def expected(key: str) -> list[list[list[str]]]:
    """정답 키를 (모두) 묶음 → (하나) 갈래 → (모두) 낱말로 푼다."""
    return [[lookup(choice) if choice.startswith("@") else [choice] for choice in group.split("|")] for group in key.split("&")]


def matches(answer: str, key: list[list[list[str]]]) -> bool:
    return all(any(all(is_correct(answer, word) for word in choice) for choice in group) for group in key)


def cited(answer: str, steps: list[dict]) -> bool:
    names = [step["result"].get("출처", "") for step in steps]
    names += [article["이름"].split(" [")[0] for step in steps for article in step["result"].get("조문", [])]
    return any(name and flat(name) in flat(answer) for name in names)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", action="store_true", help="Gemini 대신 노트북의 Ollama 모델을 쓴다")
    parser.add_argument("--baseline", action="store_true", help="도구 없이 모델에게만 묻는다")
    parser.add_argument("--step", type=int, default=1, help="이 수마다 한 문제만 묻는다. 하루 한도가 모자랄 때 쓴다")
    parser.add_argument("--pause", type=float, default=0, help="질문 사이에 쉬는 초")
    args = parser.parse_args()

    model = agent.make_model(local=args.local)
    graph = None if args.baseline else agent.build(model, rules_top=agent.LOCAL_RULES_TOP if args.local else None)
    with open(ROOT / "data" / "agent_questions.csv", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    results = []
    for number, row in list(enumerate(rows, 1))[::args.step]:
        try:
            key = expected(row["answer"])
        except (KeyError, IndexError, StopIteration, TypeError):
            print(f"{number:2d} - 건너뜀(정답 값이 지금 데이터에 없다) | {row['question']}", flush=True)
            continue
        start = time.time()
        try:
            if args.baseline:
                answer = model.invoke([SystemMessage(BASELINE), HumanMessage(row["question"])]).text.strip()
                out = {"answer": answer, "steps": [], "unsupported": sorted(agent.numbers(answer) - agent.numbers(row["question"])), "retried": False}
            else:
                out = agent.ask(graph, row["question"])
        except Exception as error:  # 모델 호출이 실패한 문제는 오답으로 적고 다음 문제로 간다
            out = {"answer": f"오류: {type(error).__name__}: {str(error)[:150]}", "steps": [], "unsupported": [], "retried": False}
        seconds = time.time() - start
        time.sleep(args.pause)
        correct = matches(out["answer"], key)
        results.append({
            "번호": number, "종류": row["kind"], "질문": row["question"], "정답": int(correct), "지어낸 숫자": " ".join(out["unsupported"]),
            "근거 표기": int(cited(out["answer"], out["steps"])), "다시 씀": int(out["retried"]),
            "도구": " ".join(step["tool"] for step in out["steps"]), "초": round(seconds, 1), "답": out["answer"],
        })
        print(f"{number:2d} {'O' if correct else 'X'} {seconds:5.1f}초 [{results[-1]['도구']}] 지어낸 숫자: {results[-1]['지어낸 숫자'] or '없음'}"
              f" | {row['question']} → {out['answer'][:110]!r}", flush=True)

    name = re.sub(r"[^\w.-]", "_", agent.LOCAL_MODEL if args.local else agent.MODEL) + ("_baseline" if args.baseline else "")
    out_path = ROOT / "data" / "processed" / f"agent_eval_{name}.csv"
    with open(out_path, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    total = len(results)
    grounded = [r for r in results if r["종류"] != "none"]
    print(f"\n{name}: 정답 {sum(r['정답'] for r in results)}/{total} · 지어낸 숫자가 든 답 {sum(bool(r['지어낸 숫자']) for r in results)}건"
          f" · 근거 표기 {sum(r['근거 표기'] for r in grounded)}/{len(grounded)} · 다시 쓰게 한 답 {sum(r['다시 씀'] for r in results)}건"
          f" · 질문당 {sorted(r['초'] for r in results)[total // 2]}초(중앙값)")
    for kind in dict.fromkeys(r["종류"] for r in results):
        group = [r for r in results if r["종류"] == kind]
        print(f"  {kind}: {sum(r['정답'] for r in group)}/{len(group)}")
    print(f"답은 {out_path.relative_to(ROOT)}에 저장했다")


if __name__ == "__main__":
    main()
