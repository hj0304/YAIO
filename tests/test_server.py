"""서버 테스트. 도구는 가짜 리그의 결과 표를 읽고, Agent는 가짜로 바꿔 모델을 부르지 않는다."""
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("langgraph")
from fastapi.testclient import TestClient

from yaio import agent, server, tools


@pytest.fixture
def client(processed, monkeypatch):
    monkeypatch.setattr(tools, "DIR", processed)
    tools._cache.clear()
    return TestClient(server.app)


def test_page_and_tool_routes(client):
    assert "YAIO" in client.get("/").text
    assert client.get("/report").status_code == 404  # 가짜 결과 폴더에는 보고서가 없다
    standings = client.get("/api/standings", params={"team": "나"}).json()
    assert [row["구단"] for row in standings["구단"]] == ["나"]
    assert client.get("/api/fa_market", params={"year": 2027}).json()["계약한 선수"] == 10
    assert "찾지 못했다" in client.get("/api/fa_contract", params={"player": "없는선수"}).json()["결과"]
    assert client.get("/api/fa_contract").status_code == 422  # 선수 이름이 빠졌다
    paths = client.get("/openapi.json").json()["paths"]
    assert {f"/api/{function.__name__}" for function in tools.TOOLS} <= set(paths) and "/api/ask" in paths


def test_tool_route_reports_missing_tables(client, tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "DIR", tmp_path)
    response = client.get("/api/standings")
    assert response.status_code == 503 and "yaio.pipeline" in response.json()["detail"]


def test_ask_returns_agent_result_and_survives_failures(client, monkeypatch):
    monkeypatch.setattr(server, "_agent", object())
    monkeypatch.setattr(agent, "ask", lambda graph, question: {"answer": f"{question}!", "steps": [], "unsupported": [], "retried": False})
    assert client.post("/api/ask", json={"question": "안녕"}).json()["answer"] == "안녕!"
    assert client.post("/api/ask", json={"question": ""}).status_code == 422

    def fail(graph, question):
        raise SystemExit("GEMINI_API_KEY가 환경 변수에도 .env에도 없다")

    monkeypatch.setattr(agent, "ask", fail)
    response = client.post("/api/ask", json={"question": "안녕"})
    assert response.status_code == 503 and "GEMINI_API_KEY" in response.json()["detail"]
