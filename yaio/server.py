"""YAIO 서버: 모델 결과와 질의응답 Agent를 한 서버로 내보낸다.

    uvicorn yaio.server:app            # http://localhost:8000
    YAIO_LOCAL=1 uvicorn yaio.server:app   # Gemini 대신 노트북의 Ollama 모델로 답한다

- GET  /             화면(질문하기, FA 시장, 순위 예측, 행선지, 보상선수, 루머 트래커, 루머 등급, 모델 성적표)
- GET  /report       한 장짜리 보고서(data/processed/report.html)
- POST /api/ask      {"question": "..."} → Agent의 답, 부른 도구와 결과, 도구 결과에 없는 숫자
- GET  /api/{도구}   yaio/tools.py의 함수를 그대로 부른다. 예: /api/fa_contract?player=양의지&year=2027
- GET  /docs         API 문서(FastAPI가 만든다)

결과 표는 미리 계산해 둔 것(python -m yaio.pipeline)을 읽기만 한다. 요청을 받을 때 모델을 학습하지 않는다.
"""
import functools
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import tools

STATIC = Path(__file__).parent / "static"
app = FastAPI(title="YAIO", description="KBO FA 계약 판정, 순위 예측, 규정 질의응답")
_agent = None


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=300)


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/report", include_in_schema=False)
def report():
    path = tools.DIR / "report.html"
    if not path.exists():
        raise HTTPException(404, "보고서가 없다. python -m yaio.pipeline을 먼저 실행한다")
    return FileResponse(path)


@app.post("/api/ask")
def ask(body: Question) -> dict:
    """질문에 맞는 도구를 골라 부르고, 도구가 준 값만 근거로 답한다."""
    global _agent
    from . import agent  # LangGraph와 모델 클라이언트는 질문을 처음 받을 때 불러온다
    try:
        if _agent is None:
            _agent = agent.make(local=bool(os.environ.get("YAIO_LOCAL")))
        return agent.ask(_agent, body.question)
    except (Exception, SystemExit) as error:  # 키가 없거나 무료 한도를 넘긴 경우. 서버는 계속 돈다
        raise HTTPException(503, f"지금은 답할 수 없다: {str(error)[:300]}")


def _route(function):
    @functools.wraps(function)  # FastAPI가 원래 함수의 인자와 설명글로 문서를 만든다
    def call(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except FileNotFoundError as error:
            raise HTTPException(503, str(error))
    return call


for _function in tools.TOOLS:
    app.get(f"/api/{_function.__name__}", tags=["도구"])(_route(_function))
