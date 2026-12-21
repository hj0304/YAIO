# YAIO 서버(FastAPI) 이미지. 계산 결과와 API 키는 이미지에 넣지 않고 실행할 때 붙인다.
#   docker build -t yaio .
#   docker run --rm -p 8000:8000 -v ${PWD}/data:/app/data --env-file .env yaio
# 규정 질문까지 쓰려면 임베딩 모델을 매번 받지 않게 캐시도 붙인다.
#   -v ${HOME}/.cache/huggingface:/root/.cache/huggingface
FROM python:3.12-slim
WORKDIR /app
# 규정 검색과 루머 분류에 쓰는 PyTorch는 CPU용으로 받는다. 기본으로 받으면 GPU용이라 몇 배 크다
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
# 의존성을 코드보다 먼저 설치해, 코드만 고쳤을 때 이 단계를 다시 하지 않게 한다.
# -e로 설치해야 코드가 /app/yaio에 남아, 결과 표를 /app/data/processed에서 찾는다
COPY pyproject.toml ./
RUN mkdir yaio && touch yaio/__init__.py && pip install --no-cache-dir -e ".[app,rules]"
COPY yaio ./yaio
EXPOSE 8000
CMD ["uvicorn", "yaio.server:app", "--host", "0.0.0.0", "--port", "8000"]
