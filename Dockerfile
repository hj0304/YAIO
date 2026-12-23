# YAIO 서버(FastAPI) 이미지. 계산 결과와 API 키는 이미지에 넣지 않고 실행할 때 붙인다.
# 로컬 실행:
#   docker build -t yaio .
#   docker run --rm -p 8000:8000 -v ${PWD}/data:/app/data --env-file .env yaio
# Hugging Face Spaces 등 외부 공개 배포(기본 포트 7860, 쓰기 저장소 /tmp):
#   docker run --rm -p 7860:7860 -e PORT=7860 -e YAIO_PUBLIC=1 -e YAIO_DB_PATH=/tmp/community.db -v ${PWD}/data:/app/data yaio
# 규정·기록·비전 모델을 매번 받지 않게 Hugging Face 캐시도 붙일 수 있다.
#   -v ${HOME}/.cache/huggingface:/tmp/huggingface -e HF_HOME=/tmp/huggingface
FROM python:3.12-slim
WORKDIR /app
ENV HF_HOME=/tmp/huggingface
# 규정/기록 검색, 루머 분류, 유니폼 비전 인식에 쓰는 PyTorch는 CPU용으로 받는다. 기본으로 받으면 GPU용이라 몇 배 크다
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
# 의존성을 코드보다 먼저 설치해, 코드만 고쳤을 때 이 단계를 다시 하지 않게 한다.
# -e로 설치해야 코드가 /app/yaio에 남아, 결과 표를 /app/data/processed에서 찾는다
COPY pyproject.toml ./
RUN mkdir -p yaio data/raw data/processed /tmp/huggingface && touch yaio/__init__.py && \
    pip install --no-cache-dir -e ".[app,rules,vision]" && \
    chmod -R 777 /app/data /tmp/huggingface
COPY yaio ./yaio
EXPOSE 7860 8000
CMD ["sh", "-c", "uvicorn yaio.server:app --host 0.0.0.0 --port ${PORT:-8000}"]
