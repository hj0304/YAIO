"""Agent 테스트. 모델은 정해 둔 답을 차례로 내는 가짜를 쓰고, 도구 호출과 숫자 검사의 흐름만 확인한다."""
import pytest

pytest.importorskip("langgraph")
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from yaio import agent


class FakeModel:
    def __init__(self, *replies):
        self.replies, self.seen = list(replies), []

    def bind_tools(self, tools):
        self.tools = [tool.name for tool in tools]
        return self

    def invoke(self, messages):
        self.seen.append(messages)
        return self.replies.pop(0)


def price(player: str) -> dict:
    """선수의 적정 금액."""
    return {"출처": "가짜 표", "적정 금액": "45억"}


def call(name="price", **args):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": "1"}])


def test_numbers_ignore_commas_trailing_zeros_and_list_marks():
    assert agent.numbers("1. 첫째\n2) 둘째 54.0억, 1,000번 0.910") == {"54", "1000", "0.91"}
    assert agent.unsupported_numbers("적정 금액은 45억, 약 50억", ["양의지", '{"적정 금액": "45억"}']) == ["50"]


def test_agent_calls_tool_and_answers_from_its_result():
    model = FakeModel(call(player="가"), AIMessage("적정 금액은 45억입니다 (가짜 표)"))
    result = agent.ask(agent.build(model, [price]), "가 선수 적정 금액은?")
    assert model.tools == ["price"]
    assert result["answer"] == "적정 금액은 45억입니다 (가짜 표)" and result["unsupported"] == [] and not result["retried"]
    assert result["steps"] == [{"tool": "price", "args": {"player": "가"}, "result": {"출처": "가짜 표", "적정 금액": "45억"}}]
    assert isinstance(model.seen[1][-1], ToolMessage)  # 두 번째 호출은 도구 결과를 보고 답한다


def test_agent_makes_model_rewrite_an_answer_with_unsupported_numbers():
    model = FakeModel(call(player="가"), AIMessage("약 50억입니다"), AIMessage("45억입니다"))
    result = agent.ask(agent.build(model, [price]), "가 선수 적정 금액은?")
    assert result["answer"] == "45억입니다" and result["retried"] and result["unsupported"] == []
    retry = model.seen[2][-1]
    assert isinstance(retry, HumanMessage) and "50" in retry.text


def test_agent_reports_numbers_still_unsupported_after_one_retry():
    model = FakeModel(call(player="가"), AIMessage("약 50억입니다"), AIMessage("그래도 50억입니다"))
    result = agent.ask(agent.build(model, [price]), "가 선수 적정 금액은?")
    assert result["retried"] and result["unsupported"] == ["50"] and len(model.seen) == 3


def test_rules_search_gets_the_original_question_and_tool_errors_go_back_to_model():
    queries = []

    def search_rules(query: str) -> dict:
        """조문 검색."""
        queries.append(query)
        raise RuntimeError("색인이 없다")

    model = FakeModel(call("search_rules", query="외국인선수 보유 한도"), AIMessage("찾지 못했습니다"))
    result = agent.ask(agent.build(model, [search_rules]), "용병은 몇 명?")
    assert queries == ["용병은 몇 명? (외국인선수 보유 한도)"]
    assert result["steps"][0]["result"] == {"오류": "RuntimeError: 색인이 없다"} and result["answer"] == "찾지 못했습니다"


def test_rules_top_limits_articles_given_to_the_model():
    def search_rules(query: str) -> dict:
        """조문 검색."""
        return {"조문": [{"이름": f"제{n}조"} for n in range(1, 11)]}

    model = FakeModel(call("search_rules", query="외국인선수"), AIMessage("찾지 못했습니다"))
    result = agent.ask(agent.build(model, [search_rules], rules_top=3), "용병은 몇 명?")
    assert [article["이름"] for article in result["steps"][0]["result"]["조문"]] == ["제1조", "제2조", "제3조"]


def test_agent_stops_when_model_keeps_calling_tools():
    model = FakeModel(*[call(player="가") for _ in range(agent.MAX_STEPS)])
    assert "만들지 못했습니다" in agent.ask(agent.build(model, [price]), "가 선수는?")["answer"]
