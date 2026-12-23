"""YAIO 서버: 모델 결과, 질의응답 Agent, 가상 스토브리그, 예측 대결, 선수 사진 인식, 커뮤니티를 한 서버로 내보낸다.

    uvicorn yaio.server:app                    # http://localhost:8000
    YAIO_LOCAL=1 uvicorn yaio.server:app       # Gemini 대신 노트북의 Ollama 모델로 답한다
    YAIO_PUBLIC=1 uvicorn yaio.server:app      # 외부 공개 배포 모드(요청 속도 제한·원문/외부 기사 노출 보호)

- GET  /                         통합 웹 화면(11개 탭)
- GET  /report                   한 장짜리 정적 보고서(data/processed/report.html)
- GET  /api/health               서버·결과 표·비전/기록류 색인 준비 상태
- POST /api/ask                  {"question": "..."} → Agent의 답, 부른 도구와 결과, 근거 밖 숫자 검사
- GET  /api/{도구}               yaio/tools.py의 12개 함수를 그대로 노출
- GET  /api/stove/options        가상 스토브리그 시뮬레이터 선택 목록
- POST /api/stove/simulate       가상 FA 영입·잔류 시나리오 시뮬레이션
- GET  /api/battle               팬 vs YAIO 모델 예측 대결 현황(FA 계약·보상선수 투표)
- POST /api/battle/fa            미계약 FA 계약 연수·총액 팬 예측 제출
- POST /api/battle/comp          보상선수 후보 팬 투표 제출
- GET  /api/community/posts      커뮤니티 게시글 목록·검색·분류/구단 필터
- POST /api/community/posts      커뮤니티 게시글 작성(시뮬레이션 결과 첨부 가능)
- GET  /api/community/posts/{id} 게시글 상세 및 댓글 조회
- POST /api/community/posts/{id}/comments 댓글 작성
- POST /api/community/posts/{id}/like     게시글 추천
- POST /api/vision/identify      선수·유니폼 사진 업로드 식별 및 YAIO 분석 카드 연동
- POST /api/rumors/fetch         미계약 FA 루머 기사 헤드라인 자동 수집(로컬 모드 전용)
"""
from __future__ import annotations

import base64
from collections import defaultdict, deque
import copy
import functools
import os
import time
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import community, press, rumor_fetch, stove, tools, tracker, vision

STATIC = Path(__file__).parent / "static"
app = FastAPI(title="YAIO", description="KBO FA 인텔리전스 · 규정/기록 RAG · 가상 스토브리그 · 비전 · 커뮤니티")
_agent = None
_rate_buckets: dict[str, deque[float]] = defaultdict(deque)


def _is_public() -> bool:
    return os.environ.get("YAIO_PUBLIC", "").strip() in {"1", "true", "TRUE", "yes"}


def _raw_dir() -> Path:
    candidate = tools.DIR.parent / "raw"
    return candidate if candidate.exists() else (tools.DIR / "raw")


def _db_path() -> Path:
    override = os.environ.get("YAIO_DB_PATH", "").strip()
    return Path(override) if override else (_raw_dir() / "community.db")


def _crowd_csv() -> Path:
    override = os.environ.get("YAIO_CROWD_CSV", "").strip()
    return Path(override) if override else (_raw_dir() / "crowd_predictions.csv")


def _check_rate(request: Request, bucket: str, limit: int = 20, window: float = 60.0) -> None:
    """공개 배포 모드(YAIO_PUBLIC=1)일 때 IP당 분당 호출 횟수를 제한한다."""
    if not _is_public():
        return
    host = (request.client.host if request.client else "unknown") + ":" + bucket
    now = time.monotonic()
    q = _rate_buckets[host]
    while q and now - q[0] > window:
        q.popleft()
    if len(q) >= limit:
        raise HTTPException(429, "요청이 너무 빠르다. 잠시 뒤 다시 시도해 주세요.")
    q.append(now)


def _sanitize_public(tool_name: str, payload: dict) -> dict:
    """외부 공개 배포 시 규정·기록 원문 전문과 외부 기사 링크 노출을 요약·출처 표기로 대체한다."""
    if not _is_public():
        return payload
    out = copy.deepcopy(payload)
    if tool_name == "search_rules" and "조문" in out:
        for item in out["조문"]:
            item["본문"] = f"[공개 배포 모드에서는 원문 전문 대신 조문 위치({item.get('이름', '')}, {item.get('쪽', '')}쪽)만 표시합니다]"
    elif tool_name == "search_records" and "기록" in out:
        for item in out["기록"]:
            item["본문"] = f"[공개 배포 모드에서는 원문 전문 대신 출처({item.get('이름', '')}, {item.get('쪽', '')}쪽)만 표시합니다]"
    elif tool_name == "rumor_tracker" and "선수" in out:
        for item in out["선수"]:
            item.pop("최근 기사", None)
    return out


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=300)


class StoveMove(BaseModel):
    player: str = Field(min_length=1, max_length=40)
    new_team: str = Field(min_length=1, max_length=20)
    years: int = Field(ge=1, le=10)
    total: float = Field(ge=0.5, le=600.0)


class StoveRequest(BaseModel):
    moves: list[StoveMove] = Field(min_length=1, max_length=22)
    n_sims: int = Field(default=10_000, ge=500, le=20_000)


class FaPredictionBody(BaseModel):
    player: str = Field(min_length=1, max_length=40)
    years: int = Field(ge=1, le=10)
    total: float = Field(ge=0.5, le=600.0)
    nickname: str = Field(min_length=1, max_length=24)


class CompVoteBody(BaseModel):
    fa_player: str = Field(min_length=1, max_length=40)
    candidate: str = Field(min_length=1, max_length=24)
    nickname: str = Field(min_length=1, max_length=24)


class PostCreateBody(BaseModel):
    category: str = Field(default="자유", max_length=30)
    team: str = Field(default="전체", max_length=20)
    title: str = Field(min_length=2, max_length=120)
    author: str = Field(min_length=1, max_length=24)
    body: str = Field(min_length=2, max_length=4000)
    scenario: dict | None = None


class CommentCreateBody(BaseModel):
    author: str = Field(min_length=1, max_length=24)
    body: str = Field(min_length=1, max_length=1000)


class VisionIdentifyBody(BaseModel):
    image_base64: str = Field(min_length=16, max_length=7_000_000)
    back_number: str | None = Field(default=None, max_length=10)
    team_hint: str | None = Field(default=None, max_length=20)
    mode: str = Field(default="portrait", pattern="^(portrait|jersey)$")


class RumorFetchBody(BaseModel):
    limit: int | None = Field(default=5, ge=1, le=22)
    per_player: int = Field(default=5, ge=1, le=10)
    dry_run: bool = False


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/report", include_in_schema=False)
def report():
    path = tools.DIR / "report.html"
    if not path.exists():
        raise HTTPException(404, "보고서가 없다. python -m yaio.pipeline을 먼저 실행한다")
    return FileResponse(path)


@app.get("/api/health", tags=["시스템"])
def health() -> dict:
    return {
        "status": "ok",
        "public_mode": _is_public(),
        "local_llm": bool(os.environ.get("YAIO_LOCAL")),
        "tables_ready": (tools.DIR / "fa_verdicts.csv").exists(),
        "records_ready": (tools.DIR / "roster_2026.csv").exists() or (_raw_dir() / "rules" / "2026_가이드북.pdf").exists(),
        "vision_ready": (tools.DIR / "vision_model.pt").exists(),
        "tools": [f.__name__ for f in tools.TOOLS],
    }


@app.post("/api/ask", tags=["Agent"])
def ask(body: Question, request: Request) -> dict:
    """질문에 맞는 도구를 골라 부르고, 도구가 준 값만 근거로 답한다."""
    _check_rate(request, "ask", limit=12, window=60.0)
    global _agent
    from . import agent  # LangGraph와 모델 클라이언트는 질문을 처음 받을 때 불러온다
    try:
        if _agent is None:
            _agent = agent.make(local=bool(os.environ.get("YAIO_LOCAL")))
        res = agent.ask(_agent, body.question)
        if _is_public():
            for step in res.get("steps", []):
                step["result"] = _sanitize_public(step["tool"], step["result"])
        return res
    except (Exception, SystemExit) as error:  # 키가 없거나 무료 한도를 넘긴 경우. 서버는 계속 돈다
        raise HTTPException(503, f"지금은 답할 수 없다: {str(error)[:300]}")


@app.get("/api/stove/options", tags=["가상 스토브리그"])
def stove_options() -> dict:
    try:
        return stove.options(processed_dir=tools.DIR, raw_dir=_raw_dir())
    except FileNotFoundError as error:
        raise HTTPException(503, f"결과 표가 없다({error.filename}). python -m yaio.pipeline을 먼저 실행한다")


@app.post("/api/stove/simulate", tags=["가상 스토브리그"])
def stove_simulate(body: StoveRequest, request: Request) -> dict:
    _check_rate(request, "stove", limit=30, window=60.0)
    try:
        return stove.simulate(
            [m.model_dump() for m in body.moves],
            n_sims=body.n_sims,
            processed_dir=tools.DIR,
            raw_dir=_raw_dir(),
        )
    except ValueError as error:
        raise HTTPException(400, str(error))
    except FileNotFoundError as error:
        raise HTTPException(503, f"결과 표가 없다({error.filename}). python -m yaio.pipeline을 먼저 실행한다")


@app.get("/api/battle", tags=["예측 대결"])
def battle_board() -> dict:
    try:
        return {
            "fa": community.fa_battle_board(db_path=_db_path(), processed_dir=tools.DIR, csv_path=_crowd_csv()),
            "compensation": community.comp_battle_board(db_path=_db_path(), processed_dir=tools.DIR),
        }
    except FileNotFoundError as error:
        raise HTTPException(503, f"결과 표가 없다({error.filename}). python -m yaio.pipeline을 먼저 실행한다")


@app.post("/api/battle/fa", tags=["예측 대결"])
def battle_submit_fa(body: FaPredictionBody, request: Request) -> dict:
    _check_rate(request, "battle", limit=20, window=60.0)
    try:
        return community.submit_fa_prediction(
            player=body.player,
            years=body.years,
            total=body.total,
            nickname=body.nickname,
            db_path=_db_path(),
            processed_dir=tools.DIR,
            csv_path=_crowd_csv(),
        )
    except ValueError as error:
        raise HTTPException(400, str(error))
    except FileNotFoundError as error:
        raise HTTPException(503, str(error))


@app.post("/api/battle/comp", tags=["예측 대결"])
def battle_submit_comp(body: CompVoteBody, request: Request) -> dict:
    _check_rate(request, "battle", limit=20, window=60.0)
    try:
        return community.submit_comp_vote(
            fa_player=body.fa_player,
            candidate=body.candidate,
            nickname=body.nickname,
            db_path=_db_path(),
            processed_dir=tools.DIR,
        )
    except ValueError as error:
        raise HTTPException(400, str(error))


@app.get("/api/community/posts", tags=["커뮤니티"])
def community_list(category: str = "", team: str = "", q: str = "", limit: int = 30) -> dict:
    return community.list_posts(category=category, team=team, q=q, limit=limit, db_path=_db_path())


@app.post("/api/community/posts", tags=["커뮤니티"])
def community_create(body: PostCreateBody, request: Request) -> dict:
    _check_rate(request, "community", limit=15, window=60.0)
    try:
        return community.create_post(
            category=body.category,
            team=body.team,
            title=body.title,
            author=body.author,
            body=body.body,
            scenario=body.scenario,
            db_path=_db_path(),
        )
    except ValueError as error:
        raise HTTPException(400, str(error))


@app.get("/api/community/posts/{post_id}", tags=["커뮤니티"])
def community_detail(post_id: int) -> dict:
    try:
        return community.get_post(post_id, db_path=_db_path())
    except KeyError as error:
        raise HTTPException(404, str(error))


@app.post("/api/community/posts/{post_id}/comments", tags=["커뮤니티"])
def community_comment(post_id: int, body: CommentCreateBody, request: Request) -> dict:
    _check_rate(request, "community", limit=20, window=60.0)
    try:
        return community.add_comment(post_id, author=body.author, body=body.body, db_path=_db_path())
    except KeyError as error:
        raise HTTPException(404, str(error))
    except ValueError as error:
        raise HTTPException(400, str(error))


@app.post("/api/community/posts/{post_id}/like", tags=["커뮤니티"])
def community_like(post_id: int, request: Request) -> dict:
    _check_rate(request, "community", limit=30, window=60.0)
    try:
        return community.like_post(post_id, db_path=_db_path())
    except KeyError as error:
        raise HTTPException(404, str(error))


@app.post("/api/vision/identify", tags=["비전"])
def vision_identify(body: VisionIdentifyBody, request: Request) -> dict:
    _check_rate(request, "vision", limit=15, window=60.0)
    raw_b64 = body.image_base64.split(",", 1)[-1].strip()
    try:
        image_bytes = base64.b64decode(raw_b64, validate=False)
    except Exception:
        raise HTTPException(400, "올바른 base64 이미지가 아니다.")
    if len(image_bytes) > 5_200_000:
        raise HTTPException(400, "이미지 크기는 5MB 이하여야 한다.")
    try:
        return vision.identify(
            image_bytes,
            back_number=body.back_number,
            team_hint=body.team_hint,
            mode=body.mode,
            model_path=tools.DIR / "vision_model.pt",
            processed_dir=tools.DIR,
        )
    except Exception as error:
        raise HTTPException(400, f"이미지를 읽지 못했다: {str(error)[:200]}")


@app.post("/api/rumors/fetch", tags=["루머"])
def rumors_fetch(body: RumorFetchBody, request: Request) -> dict:
    if _is_public():
        raise HTTPException(403, "공개 배포 모드에서는 외부 뉴스 자동 수집을 실행할 수 없다.")
    _check_rate(request, "rumors", limit=5, window=60.0)
    raw = _raw_dir()
    summary = rumor_fetch.collect(raw_dir=raw, per_player=body.per_player, limit=body.limit, dry_run=body.dry_run)
    fit_path = tools.DIR / "destination_fit.csv"
    if not body.dry_run and summary["added"] > 0 and fit_path.exists():
        fit_df = pd.read_csv(fit_path, encoding="utf-8-sig")
        updated = tracker.run(fit_df, raw)
        updated.update(press.run(raw, graded_tracked=updated.get("rumor_articles")))
        for name, table in updated.items():
            table.to_csv(tools.DIR / f"{name}.csv", index=False, encoding="utf-8-sig")
        tools._cache.clear()
    return summary


def _route(function):
    @functools.wraps(function)  # FastAPI가 원래 함수의 인자와 설명글로 문서를 만든다
    def call(*args, **kwargs):
        try:
            return _sanitize_public(function.__name__, function(*args, **kwargs))
        except FileNotFoundError as error:
            raise HTTPException(503, str(error))
    return call


for _function in tools.TOOLS:
    app.get(f"/api/{_function.__name__}", tags=["도구"])(_route(_function))
