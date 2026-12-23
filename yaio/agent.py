"""질의응답 Agent: 질문에 맞는 도구를 골라 부르고, 도구가 준 값만 근거로 답한다.

    python -m yaio.agent "구자욱 계약은 오버페이야?"
    python -m yaio.agent --local "내년 두산은 몇 등 할까?"     # 노트북의 Ollama 모델로

흐름(LangGraph): 모델 → (도구 호출이 있으면) 도구 → 모델 → … → 검사 → 끝.
검사 단계는 답에 나온 숫자가 모두 도구 결과나 질문에 있는지 본다. 없는 숫자가 있으면 한 번 다시 쓰게 하고,
그래도 남으면 답과 함께 돌려준다(unsupported). 모델이 숫자를 지어내는 것을 막는 장치다.
도구는 yaio/tools.py의 함수다. 답변 모델은 Gemini 무료 등급(.env의 GEMINI_API_KEY)이 기본이다.
"""
import datetime
import json
import re
import sys
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from . import tools
from .rules_chat import EFFORT, KEY_ENV, MODEL, api_key

LOCAL_URL, LOCAL_MODEL = "http://localhost:11434/v1", "qwen3.5:4b"
MAX_STEPS = 12  # 모델과 도구를 오가는 횟수의 한도. 넘으면 멈춘다
LOCAL_RULES_TOP = 3  # 로컬 모델은 문맥이 짧아(Ollama 기본 4096토큰) 규정 조문을 이만큼만 넘긴다. 열 개를 다 넘기면 요청이 거절된다
SYSTEM = """너는 KBO FA 계약 분석과 규정을 안내하는 YAIO의 도우미다. 오늘은 {today}이다.
- 질문에 답하기 전에 알맞은 도구를 부른다. 도구 없이 기억으로 답하지 않는다.
- 숫자(금액, 확률, 승수, WAR, 연도, 조문 번호)는 도구 결과에 있는 값만 그대로 옮겨 적는다. 직접 계산하거나 어림하지 않는다.
- 도구 결과에 답이 없으면 "찾지 못했습니다"라고 말한다. 지어내지 않는다.
- FA 시장 연도는 그 시장 다음에 오는 시즌이다. 2026 시즌이 끝나고 열린 시장이 2027 FA 시장이고, 지금 열려 있는 시장이다.
- 세 문장 이내로 답하고, 끝에 근거를 괄호 안에 적는다. 규정은 조문 이름을, 나머지는 도구 결과의 "출처"를 적는다."""
RETRY = "방금 답의 숫자 {numbers}은(는) 도구 결과에 없다. 도구 결과에 있는 숫자만 써서 답을 다시 써라. 필요한 값이 없으면 도구를 다시 부르거나 그 값은 모른다고 말해라."

_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
_LIST_MARK = re.compile(r"^\s*\d+[.)]\s", re.MULTILINE)  # "1. " 같은 목록 번호는 수치가 아니다


class State(TypedDict):
    messages: Annotated[list, add_messages]
    question: str
    retried: bool


def numbers(text: str) -> set[str]:
    """글에 나온 숫자. 쉼표와 소수점 뒤 끝의 0은 떼어 "1,000"과 "1000", "54.0"과 "54"를 같게 본다."""
    found = set()
    for token in _NUMBER.findall(_LIST_MARK.sub("", text)):
        token = token.replace(",", "")
        found.add(token.rstrip("0").rstrip(".") if "." in token else str(int(token)))
    return found


def unsupported_numbers(answer: str, sources: list[str]) -> list[str]:
    """답에는 있지만 근거(질문, 도구 결과) 어디에도 없는 숫자."""
    known = set().union(*(numbers(source) for source in sources))
    return sorted(numbers(answer) - known)


def make_model(local: bool = False):
    if local:
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=LOCAL_MODEL, base_url=LOCAL_URL, api_key="ollama", temperature=0, reasoning_effort="none")
    from langchain_google_genai import ChatGoogleGenerativeAI
    # Gemini 3 계열은 temperature를 받지 않는다
    return ChatGoogleGenerativeAI(model=MODEL, google_api_key=api_key(KEY_ENV), thinking_config={"thinking_level": EFFORT})


def _sources(state: State) -> list[str]:
    return [state["question"], str(datetime.date.today())] + [m.text for m in state["messages"] if isinstance(m, ToolMessage)]


def build(model=None, functions=tools.TOOLS, rules_top: int | None = None):
    """Agent 그래프를 만든다. model은 bind_tools를 가진 LangChain 채팅 모델이다. rules_top을 주면 규정 조문을 그만큼만 모델에 넘긴다."""
    by_name = {function.__name__: function for function in functions}
    model = (model or make_model()).bind_tools([StructuredTool.from_function(function) for function in functions])
    system = SystemMessage(SYSTEM.format(today=datetime.date.today().strftime("%Y년 %m월 %d일")))

    def call_model(state: State):
        return {"messages": [model.invoke([system, *state["messages"]])]}

    def call_tools(state: State):
        results = []
        for call in state["messages"][-1].tool_calls:
            args = dict(call["args"])
            if call["name"] in ("search_rules", "search_records"):  # 모델이 바꿔 쓴 검색어에 원래 질문을 붙여, 바꿔 쓰기가 빗나가도 찾게 한다
                args["query"] = f"{state['question']} ({args.get('query', '')})"
            try:
                result = by_name[call["name"]](**args)
            except Exception as error:  # 도구가 실패해도 모델이 다른 길을 찾게 오류를 돌려준다
                result = {"오류": f"{type(error).__name__}: {error}"}
            if rules_top and "조문" in result:
                result["조문"] = result["조문"][:rules_top]
            if rules_top and "기록" in result:
                result["기록"] = result["기록"][:rules_top]
            results.append(ToolMessage(json.dumps(result, ensure_ascii=False), tool_call_id=call["id"], name=call["name"]))
        return {"messages": results}

    def check(state: State):
        missing = unsupported_numbers(state["messages"][-1].text, _sources(state))
        if missing and not state["retried"]:
            return {"messages": [HumanMessage(RETRY.format(numbers=", ".join(missing)))], "retried": True}
        return {}

    graph = StateGraph(State)
    graph.add_node("model", call_model)
    graph.add_node("tools", call_tools)
    graph.add_node("check", check)
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", lambda state: "tools" if state["messages"][-1].tool_calls else "check")
    graph.add_edge("tools", "model")
    graph.add_conditional_edges("check", lambda state: "model" if isinstance(state["messages"][-1], HumanMessage) else END)
    return graph.compile()


def make(local: bool = False):
    """모델과 그래프를 함께 만든다. local이면 노트북의 Ollama 모델을 쓰고 규정 조문 수를 줄인다."""
    return build(make_model(local), rules_top=LOCAL_RULES_TOP if local else None)


def ask(agent, question: str) -> dict:
    """답(answer), 부른 도구와 결과(steps), 근거 없는 숫자(unsupported), 다시 쓰게 했는지(retried)."""
    try:
        state = agent.invoke({"messages": [HumanMessage(question)], "question": question, "retried": False}, {"recursion_limit": MAX_STEPS})
    except GraphRecursionError:
        return {"answer": "답을 만들지 못했습니다(도구를 너무 여러 번 불렀습니다).", "steps": [], "unsupported": [], "retried": False}
    calls = {call["id"]: call for m in state["messages"] if isinstance(m, AIMessage) for call in m.tool_calls}
    steps = [{"tool": m.name, "args": calls[m.tool_call_id]["args"], "result": json.loads(m.text)} for m in state["messages"] if isinstance(m, ToolMessage)]
    answer = state["messages"][-1].text.strip()
    return {"answer": answer, "steps": steps, "unsupported": unsupported_numbers(answer, _sources(state)), "retried": state["retried"]}


def main():
    args = [arg for arg in sys.argv[1:] if arg != "--local"]
    agent = make(local="--local" in sys.argv)
    for question in args or iter(lambda: input("\n질문> ").strip(), ""):
        result = ask(agent, question)
        print(f"\n{result['answer']}\n")
        for step in result["steps"]:
            print(f"  도구: {step['tool']}({', '.join(f'{k}={v!r}' for k, v in step['args'].items())})")
        if result["unsupported"]:
            print(f"  주의: 도구 결과에 없는 숫자 {', '.join(result['unsupported'])}")


if __name__ == "__main__":
    main()
