"""서버 테스트. 도구는 가짜 리그의 결과 표를 읽고, Agent는 가짜로 바꿔 모델을 부르지 않는다."""
import base64
import io

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("langgraph")
from fastapi.testclient import TestClient
from PIL import Image

from yaio import agent, server, tools


@pytest.fixture
def client(processed, tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "DIR", processed)
    monkeypatch.setenv("YAIO_DB_PATH", str(tmp_path / "community.db"))
    monkeypatch.setenv("YAIO_CROWD_CSV", str(tmp_path / "crowd_predictions.csv"))
    monkeypatch.delenv("YAIO_PUBLIC", raising=False)
    server._rate_buckets.clear()
    tools._cache.clear()
    return TestClient(server.app)


def test_page_health_and_tool_routes(client):
    html = client.get("/").text
    assert "YAIO" in html and "가상 스토브리그" in html and "선수 사진 인식" in html and "커뮤니티" in html
    health = client.get("/api/health").json()
    assert health["status"] == "ok" and health["tables_ready"] is True and "press_accuracy" in health["tools"]
    assert client.get("/report").status_code == 404  # 가짜 결과 폴더에는 보고서가 없다
    standings = client.get("/api/standings", params={"team": "나"}).json()
    assert [row["구단"] for row in standings["구단"]] == ["나"]
    assert client.get("/api/fa_market", params={"year": 2027}).json()["계약한 선수"] == 10
    assert "찾지 못했다" in client.get("/api/fa_contract", params={"player": "없는선수"}).json()["결과"]
    assert client.get("/api/fa_contract").status_code == 422  # 선수 이름이 빠졌다
    paths = client.get("/openapi.json").json()["paths"]
    assert {f"/api/{function.__name__}" for function in tools.TOOLS} <= set(paths)
    assert {"/api/ask", "/api/health", "/api/stove/simulate", "/api/battle", "/api/community/posts", "/api/vision/identify"} <= set(paths)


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


def test_stove_battle_and_community_endpoints(client):
    opts = client.get("/api/stove/options").json()
    assert opts["FA 시장"] == 2027 and len(opts["선수"]) == 11
    unsigned = next(p for p in opts["선수"] if p["상태"] == "미계약")

    sim = client.post("/api/stove/simulate", json={
        "moves": [{"player": unsigned["player_id"], "new_team": opts["구단"][0], "years": 3, "total": 35.0}],
        "n_sims": 1000,
    }).json()
    assert len(sim["계약 평가"]) == 1 and len(sim["순위 변화"]) == len(opts["구단"])

    # 팬 예측 제출 및 대결 현황 조회
    updated_fa = client.post("/api/battle/fa", json={
        "player": unsigned["player_id"], "years": 3, "total": 32.0, "nickname": "야구팬1",
    }).json()
    row = next(r for r in updated_fa["미계약 선수 대결"] if r["player_id"] == unsigned["player_id"])
    assert "3년 32억" in row["팬 예상(중앙값)"]
    assert client.get("/api/battle").status_code == 200

    # 커뮤니티 글 작성(시뮬레이션 첨부) · 추천 · 댓글 · 상세 조회
    post = client.post("/api/community/posts", json={
        "category": "가상 스토브리그 공유",
        "team": "두산",
        "title": "가상 스토브리그 시나리오 공유합니다",
        "author": "곰돌이",
        "body": "미계약 선수를 영입해 봤습니다.",
        "scenario": sim,
    }).json()
    pid = post["번호"]
    assert post["시뮬레이션"]["FA 시장"] == 2027

    liked = client.post(f"/api/community/posts/{pid}/like").json()
    assert liked["추천"] == 1
    commented = client.post(f"/api/community/posts/{pid}/comments", json={"author": "독수리", "body": "좋은 분석이네요"}).json()
    assert len(commented["댓글"]) == 1
    listed = client.get("/api/community/posts", params={"team": "두산"}).json()
    assert len(listed["게시글"]) == 1 and listed["게시글"][0]["시뮬레이션 첨부"] is True
    assert client.get("/api/community/posts/9999").status_code == 404


def test_vision_endpoint_and_public_mode_guardrails(client, monkeypatch):
    buf = io.BytesIO()
    Image.fromarray(np.zeros((48, 48, 3), dtype=np.uint8)).save(buf, format="PNG")
    b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    res = client.post("/api/vision/identify", json={"image_base64": b64, "mode": "portrait"})
    assert res.status_code == 200
    assert "vision_model.pt" in res.json()["결과"]

    # 공개 배포 모드(YAIO_PUBLIC=1): 외부 수집 차단 및 속도 제한 동작 확인
    monkeypatch.setenv("YAIO_PUBLIC", "1")
    assert client.get("/api/health").json()["public_mode"] is True
    assert client.post("/api/rumors/fetch", json={"limit": 1, "dry_run": True}).status_code == 403
