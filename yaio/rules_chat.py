"""KBO 규정 챗봇: 질문을 규정 용어로 다시 쓰고, 조문을 찾고, 찾은 조문만 근거로 답한다.

    python -m yaio.rules_chat                 # 질문을 입력받아 답한다
    python -m yaio.rules_chat "연장은 몇 회까지 해요?"

검색은 노트북에서 KURE-v2로 하고, 다시 쓰기와 답변은 Gemini 무료 등급(.env의 GEMINI_API_KEY)을 쓴다.
질문 하나에 API 요청이 두 번 나간다. 조문 변환은 처음 한 번만 하고 data/processed에 저장한다(수 분 걸린다).
"""
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from yaio.rules import Chunk, build_chunks

ROOT = Path(__file__).resolve().parent.parent
INDEX = ROOT / "data" / "processed" / "rules_index.pt"
EMBEDDER = "nlpai-lab/KURE-v2"
URL = "https://generativelanguage.googleapis.com/v1beta/openai"
MODEL = "gemini-3.5-flash-lite"
KEY_ENV = "GEMINI_API_KEY"
EFFORT = "low"  # Gemini 3 계열은 생각 단계를 끌 수 없다
TOP = 10
NOT_FOUND = "규정에서 찾지 못했습니다"
SYSTEM = ("너는 KBO 규정 안내원이다. 아래 '규정'에 적힌 내용만 근거로 답한다. 2026년판 규정이며 '올해'는 2026년이다. "
          "KBO 리그규정과 거기 딸린 규정(피치클락, ABS, 스피드업 등)이 야구규칙과 다르면 KBO 리그규정 쪽을 따른다. "
          f"두 문장 이내로 답하고 끝에 근거 조문 이름을 괄호 안에 적는다. 규정에 답이 없으면 '{NOT_FOUND}'라고만 답한다.")
REWRITE = ("KBO 야구규약, 리그규정, 공식 야구규칙에서 조문을 검색하려고 한다. 사용자의 질문을 규정집에 쓰일 법한 공식 용어로 한 문장으로 바꿔 써라. "
           "은어와 별명은 정식 명칭으로 바꾼다. 답을 추측해 넣지 말고 바꾼 문장만 출력한다.")


def api_key(name: str) -> str:
    if not name:
        return ""
    if name in os.environ:
        return os.environ[name]
    env = ROOT / ".env"
    for line in env.read_text(encoding="utf-8-sig").splitlines() if env.exists() else []:
        if line.startswith(name + "="):
            return line.split("=", 1)[1].strip().strip("\"'")
    raise SystemExit(f"{name}가 환경 변수에도 .env에도 없다")


def chat(system: str, user: str, url: str = URL, model: str = MODEL, key_env: str = KEY_ENV, effort: str = EFFORT) -> tuple[str, float]:
    """답과 걸린 시간(초). 무료 한도에 걸리면 기다렸다 다시 보내고, 기다린 시간은 세지 않는다."""
    # 생각 단계의 토큰도 max_tokens에 잡히므로 넉넉히 둔다. 좁히면 답이 중간에 잘린다
    body = {"model": model, "temperature": 0, "max_tokens": 1500,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    if effort:
        body["reasoning_effort"] = effort
    headers = {"Content-Type": "application/json", "User-Agent": "rules-chat/0.1"}
    if key := api_key(key_env):
        headers["Authorization"] = f"Bearer {key}"
    request = urllib.request.Request(url.rstrip("/") + "/chat/completions", json.dumps(body).encode(), headers)
    for attempt in range(6):
        start = time.time()
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                content = json.load(response)["choices"][0]["message"].get("content") or ""
            return content.strip(), time.time() - start
        except urllib.error.HTTPError as error:
            if error.code not in (429, 503) or attempt == 5:
                raise SystemExit(f"HTTP {error.code}: {error.read().decode('utf-8', 'replace')[:500]}")
            time.sleep(30)


def rules_prompt(chunks: list[Chunk], question: str) -> str:
    rules = "\n\n".join(f"[{c.id} {c.title}]\n{c.text}" for c in chunks)
    return f"규정:\n{rules}\n\n질문: {question}"


class Rules:
    """조문 조각과 그 임베딩. 조각 글이 바뀌지 않았으면 저장해 둔 임베딩을 쓴다."""

    def __init__(self):
        import torch
        from sentence_transformers import MultiVectorEncoder

        self.chunks = build_chunks()
        texts = [f"{c.id} [{c.title}]\n{c.text}" for c in self.chunks]
        self.model = MultiVectorEncoder(EMBEDDER, device="cpu", model_kwargs={"dtype": torch.float32})
        saved = torch.load(INDEX) if INDEX.exists() else {}
        if saved.get("texts") != texts:
            print(f"조문 {len(texts)}개를 변환한다(처음 한 번, 수 분)...", file=sys.stderr)
            saved = {"texts": texts, "docs": self.model.encode_document(texts, batch_size=8)}
            torch.save(saved, INDEX)
        self.docs = saved["docs"]

    def search(self, query: str, top: int = TOP) -> list[Chunk]:
        scores = self.model.similarity(self.model.encode_query([query]), self.docs)[0]
        return [self.chunks[i] for i in scores.argsort(descending=True)[:top].tolist()]

    def ask(self, question: str) -> tuple[str, list[Chunk]]:
        """답과, 답을 만들 때 모델에 준 조문 조각."""
        rewritten, _ = chat(REWRITE, question)
        found = self.search(f"{question} ({rewritten})")
        answer, _ = chat(SYSTEM, rules_prompt(found, question))
        return answer, found


def main():
    rules = Rules()
    questions = sys.argv[1:] or iter(lambda: input("\n질문> ").strip(), "")
    for question in questions:
        answer, found = rules.ask(question)
        print(f"\n{answer}\n\n찾은 조문(검색 순위순, 쪽은 PDF 기준):")
        for chunk in found[:5]:
            print(f"  - {chunk.id} [{chunk.title}] {chunk.page}쪽")


if __name__ == "__main__":
    main()
