"""KBO 기록류 3권(가이드북·레코드북·연감)을 표·쪽 단위로 묶어 검색하고, 2026 선수단 배번부를 뽑는다.

규정 3권(야구규약·리그규정·야구규칙)이 '제N조' 조문 단위라면, 기록류 3권은 선수 명단·프로필·역대 기록 표·시즌 회고로 이루어져 있다.
고유명사(선수·구단·연도·배번)가 중요하므로 형태소 키워드 검색(BM25)과 문장 임베딩(multilingual-e5-small)을 순위 역수 합(RRF)으로 섞고,
가이드북의 선수단 현황 표에서 뽑은 구조화된 2026 배번부(구단·위치·배번·성명) 조회를 함께 제공한다.
PDF 원본은 재배포할 수 없어 data/raw/rules/(커밋 제외)에 직접 내려받아 둔다.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .rules import RULES_DIR, read_pages
from .tools import DIR as PROCESSED_DIR, TEAM_ALIASES

INDEX = PROCESSED_DIR / "records_index.pt"
ROSTER_CSV = PROCESSED_DIR / "roster_2026.csv"
EMBEDDER = "intfloat/multilingual-e5-small"
MAX_CHARS = 1400
TOP = 8

BOOKS = (
    ("2026_가이드북.pdf", "KBO 가이드북"),
    ("2026_레코드북.pdf", "KBO 레코드북"),
    ("2026_연감.pdf", "KBO 연감"),
)
GUIDEBOOK_TEAMS = {
    "lgtwins": "LG", "hanwhaeagles": "한화", "ssglanders": "SSG", "samsunglions": "삼성", "ncdinos": "NC",
    "ktwiz": "KT", "giantsclub": "롯데", "tigers": "KIA", "doosanbears": "두산", "heroesbaseball": "키움",
    "퓨처스리그 상무": "상무", "ULSAN WHALES": "울산",
}
ROLES = {"감독", "코치", "투수", "포수", "내야수", "외야수"}
ROSTER_COLUMNS = ["team", "role", "number", "name", "note", "page"]
USER_TERMS = [
    "골든글러브", "한국시리즈", "포스트시즌", "준플레이오프", "와일드카드", "노히트노런", "사이클링히트",
    "최우수선수", "신인왕", "탈삼진율", "평균자책점", "타격방해", "끝내기", "퓨처스리그", "외국인선수",
]

# PDF 표 정렬 때문에 글자 사이에 공백이 들어간 구단·구장·보직 이름을 붙여 쓴다
_SPACED_WORDS = {
    "S S G": "SSG", "K I A": "KIA", "L G": "LG", "K T": "KT", "N C": "NC", "S K": "SK", "O B": "OB",
    "두 산": "두산", "삼 성": "삼성", "한 화": "한화", "롯 데": "롯데", "키 움": "키움", "현 대": "현대",
    "해 태": "해태", "삼 미": "삼미", "청 보": "청보", "잠 실": "잠실", "사 직": "사직", "고 척": "고척",
    "문 학": "문학", "수 원": "수원", "대 전": "대전", "대 구": "대구", "광 주": "광주", "창 원": "창원",
    "무 등": "무등", "포 항": "포항", "청 주": "청주", "울 산": "울산", "투 수": "투수", "포 수": "포수",
    "폰 세": "폰세",
}
_SPACED_RE = re.compile(r"(?<![A-Za-z가-힣])(?:" + "|".join(sorted(map(re.escape, _SPACED_WORDS), key=len, reverse=True)) + r")(?![A-Za-z가-힣])")
_DOT_WORD_RE = re.compile(r"[가-힣](?:[․·][가-힣]){1,8}")
_PRIVATE_USE_RE = re.compile(r"[\ue000-\uf8ff]")
_TWO_SYLLABLE_KO = re.compile(r"^([가-힣])\s+([가-힣])$")
_PROFILE_NAME_RE = re.compile(r"([가-힣A-Za-z][가-힣A-Za-z ·]{0,18}?)\s*\([A-Za-z ,.'-]{3,35}\)")


@dataclass
class RecordChunk:
    id: str
    book: str
    title: str
    part: int
    page: int
    text: str


def clean_text(text: str) -> str:
    """PDF 전용 기호와 표 정렬용 글자 사이 공백·가운뎃점을 정리한다."""
    text = _PRIVATE_USE_RE.sub(" ", text).replace("\r\n", "\n").replace("\r", "\n")
    text = _DOT_WORD_RE.sub(lambda m: re.sub(r"[․·]", "", m.group(0)), text)
    text = _SPACED_RE.sub(lambda m: _SPACED_WORDS[m.group(0)], text)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    return "\n".join(line for line in lines if line)


def _cached_pages(pdf_path: Path) -> list[str]:
    """PDF에서 뽑은 쪽별 텍스트를 같은 폴더의 .txt에 캐시해 두 번째부터 빠르게 읽는다."""
    cache = pdf_path.with_suffix(".txt")
    if cache.exists() and cache.stat().st_mtime >= pdf_path.stat().st_mtime:
        raw = cache.read_text(encoding="utf-8")
        parts = re.split(r"\n?<<<\d+>>>\n?", raw)
        if len(parts) > 1:
            return parts[1:]
    pages = read_pages(pdf_path)
    try:
        cache.write_text("".join(f"<<<{i}>>>\n{page}\n" for i, page in enumerate(pages, 1)), encoding="utf-8")
    except OSError:
        pass
    return pages


def _normalize_person(name: str) -> str:
    name = re.sub(r"\s+", " ", name).strip()
    return _TWO_SYLLABLE_KO.sub(r"\1\2", name)


def parse_roster_page(text: str, page: int = 1) -> list[dict]:
    """가이드북의 선수단 현황 쪽 텍스트에서 (구단, 위치, 배번, 성명, 비고, 쪽) 목록을 뽑는다."""
    if "배번" not in text or "성명" not in text:
        return []
    team = next((label for key, label in GUIDEBOOK_TEAMS.items() if key in text), "기타")
    role, rows = "", []
    for raw in text.splitlines():
        if "2026년 선수단 현황" in raw or "PROFILE 보는 법" in raw:
            break
        parts = [cell.strip() for cell in raw.split("\t")]
        if len(parts) < 4 or "배번" in parts:
            continue
        if parts[1] in ROLES:
            role = parts[1]
        elif parts[0] in ROLES:
            role, parts = parts[0], ["", *parts]
        number, name = parts[2].strip(), _normalize_person(parts[3])
        note = parts[4].strip() if len(parts) > 4 else ""
        if role and name:
            rows.append({"team": team, "role": role, "number": number, "name": name, "note": note, "page": page})
    return rows


def extract_roster(folder: Path = RULES_DIR) -> pd.DataFrame:
    """2026 가이드북에서 전체 구단 선수·코칭스태프 배번부를 뽑는다. PDF가 없으면 저장된 CSV를 읽는다."""
    pdf_path = Path(folder) / "2026_가이드북.pdf"
    if not pdf_path.exists():
        if ROSTER_CSV.exists():
            return pd.read_csv(ROSTER_CSV, encoding="utf-8-sig", dtype=str).fillna("")
        return pd.DataFrame(columns=ROSTER_COLUMNS)
    rows = []
    for page_no, page_text in enumerate(_cached_pages(pdf_path), 1):
        rows.extend(parse_roster_page(page_text, page_no))
    return pd.DataFrame(rows, columns=ROSTER_COLUMNS)


def _split_text(text: str, limit: int = MAX_CHARS) -> list[str]:
    parts = [""]
    for line in text.split("\n"):
        if parts[-1] and len(parts[-1]) + len(line) + 1 > limit:
            parts.append("")
        parts[-1] += (line + "\n")
    return [part.strip() for part in parts if part.strip()]


def _guidebook_chunks(pages: list[str]) -> list[RecordChunk]:
    chunks, current_team = [], ""
    schedule_pages = set(range(4, 11)) | set(range(266, 270))
    for page_no, raw in enumerate(pages, 1):
        if page_no in schedule_pages:
            continue
        for key, label in GUIDEBOOK_TEAMS.items():
            if key in raw:
                current_team = label
                break
        cleaned = clean_text(raw)
        if len(cleaned) < 40:
            continue
        if page_no == 3:
            title = "2026 구단 개요(구장·연고지·우승연도·프런트)"
        elif "배번" in raw and "성명" in raw:
            title = f"{current_team} 2026 선수단 배번·이동 현황"
        elif page_no >= 296 or "역대 외국인선수" in cleaned:
            title = "역대 외국인선수 현황"
        elif page_no >= 285 or "심판위원회" in cleaned or "기록위원회" in cleaned:
            title = "심판·기록위원회 프로필"
        else:
            names = [_normalize_person(m.group(1)) for m in _PROFILE_NAME_RE.finditer(cleaned)]
            who = ", ".join(dict.fromkeys(n for n in names if n))[:60]
            title = f"{current_team} 선수·코치 프로필" + (f" ({who})" if who else "")
        for part, body in enumerate(_split_text(cleaned), 1):
            chunks.append(RecordChunk(f"KBO 가이드북 {page_no}쪽", "KBO 가이드북", title, part, page_no, body))
    return chunks


def _recordbook_chunks(pages: list[str]) -> list[RecordChunk]:
    chunks, category, last_title = [], "기록", "역대 기록"
    categories = {"전반기록", "투수기록", "타자기록", "수비주루기록", "수비기록", "주루기록", "끝내기기록", "기타기록"}
    for page_no, raw in enumerate(pages, 1):
        if page_no <= 10:  # 표지와 목차
            continue
        cleaned = clean_text(raw)
        if len(cleaned) < 40:
            continue
        lines = cleaned.split("\n")
        cursor = 0
        if lines and lines[0] in categories:
            category = lines[0]
            cursor = 1
        if cursor < len(lines) and lines[cursor].isdigit():
            cursor += 1
        if cursor < len(lines):
            candidate = lines[cursor]
            # 표의 데이터 줄(숫자 순위나 날짜로 시작)이 아니면 새 기록 제목으로 본다
            if not re.match(r"^(?:\d+\s|구분\s|순위\s|연도\s|■|<|\*)", candidate) and len(candidate) <= 45:
                last_title = candidate
        title = f"{category} · {last_title}"
        for part, body in enumerate(_split_text(cleaned), 1):
            chunks.append(RecordChunk(f"KBO 레코드북 {page_no}쪽", "KBO 레코드북", title, part, page_no, body))
    return chunks


def _yearbook_chunks(pages: list[str]) -> list[RecordChunk]:
    chunks, section = [], "2026 연감"
    known_headings = (
        "2025 KBO 한국시리즈", "2025 KBO 포스트시즌", "2025 KBO 주요 화제", "연도별 및 구단별 관중",
        "홈/원정 입장 현황", "수상자 명단", "골든글러브 수상자 명단", "수비상 수상자 명단",
        "부문별 통산 성적 순위 50걸", "연도별 경기수 일람표", "타 이 기 록", "타이 기록",
    )
    clubs = ("LG 트윈스", "한화 이글스", "SSG 랜더스", "삼성 라이온즈", "NC 다이노스",
             "KT 위즈", "롯데 자이언츠", "KIA 타이거즈", "두산 베어스", "키움 히어로즈")
    for page_no, raw in enumerate(pages, 1):
        cleaned = clean_text(raw)
        if len(cleaned) < 40:
            continue
        lines = [ln for ln in cleaned.split("\n") if not ln.isdigit()]
        head = "\n".join(lines[:6])
        matched = next((h for h in known_headings if h in head), None)
        if matched:
            section = matched.replace(" ", "") if matched == "타 이 기 록" else matched
        elif "2025 성적" in head:
            club = next((c for c in clubs if c in head), "")
            section = f"{club} 2025 시즌 회고".strip()
        elif "2025 KBO 정규시즌 팀별" in head:
            section = "2025 정규시즌 팀별 개인 성적"
        elif "참가 구단" in head and "우승팀" in head:
            section = "연도별 리그 제도·참가 구단·우승팀"
        elif lines and len(lines[0]) <= 36 and not re.match(r"^[\d★☆•󰁵◐]", lines[0]):
            section = lines[0]
        for part, body in enumerate(_split_text(cleaned), 1):
            chunks.append(RecordChunk(f"KBO 연감 {page_no}쪽", "KBO 연감", section, part, page_no, body))
    return chunks


def build_chunks(folder: Path = RULES_DIR) -> list[RecordChunk]:
    """기록류 PDF 3권 가운데 있는 파일을 읽어 검색 조각 목록으로 만든다."""
    folder = Path(folder)
    builders = {
        "2026_가이드북.pdf": _guidebook_chunks,
        "2026_레코드북.pdf": _recordbook_chunks,
        "2026_연감.pdf": _yearbook_chunks,
    }
    chunks: list[RecordChunk] = []
    for filename, _ in BOOKS:
        path = folder / filename
        if path.exists():
            chunks.extend(builders[filename](_cached_pages(path)))
    return chunks


class BM25Index:
    """Kiwi 형태소 분석 기반 BM25 검색기. 고유명사·숫자·연도 일치에 강하다."""

    def __init__(self, texts: list[str]):
        from kiwipiepy import Kiwi

        self.kiwi = Kiwi()
        for term in USER_TERMS:
            self.kiwi.add_user_word(term, "NNP")
        self._keep = ("N", "V", "SL", "SN", "XR", "MM", "MAG")
        self.docs = [Counter(self.tokenize(text)) for text in texts]
        self.length = np.array([max(sum(doc.values()), 1) for doc in self.docs], dtype=float)
        self.mean_length = float(self.length.mean()) if len(self.length) else 1.0
        self.df = Counter(word for doc in self.docs for word in doc)

    def tokenize(self, text: str) -> list[str]:
        normalized = re.sub(r"(?<=\d),(?=\d{3}\b)", "", clean_text(text))  # "2,000안타"와 "2000안타"를 같게 본다
        return [t.form.lower() for t in self.kiwi.tokenize(normalized) if t.tag.startswith(self._keep)]

    def score(self, query: str) -> np.ndarray:
        n_docs = len(self.docs)
        scores = np.zeros(n_docs, dtype=float)
        if not n_docs:
            return scores
        for word in set(self.tokenize(query)):
            if word in self.df:
                tf = np.array([doc[word] for doc in self.docs], dtype=float)
                idf = math.log(1 + (n_docs - self.df[word] + 0.5) / (self.df[word] + 0.5))
                scores += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * self.length / self.mean_length))
        return scores


def rrf_fuse(*score_vectors: np.ndarray, k: int = 60) -> np.ndarray:
    """여러 검색 점수 벡터를 순위 역수 합(Reciprocal Rank Fusion)으로 합친다."""
    fused = np.zeros_like(score_vectors[0], dtype=float)
    for scores in score_vectors:
        order = (-scores).argsort(kind="stable")
        ranks = np.empty_like(order)
        ranks[order] = np.arange(len(scores))
        fused += 1.0 / (k + ranks)
    return fused


def lookup_roster(roster: pd.DataFrame, query: str = "", team: str | None = None, number: str | None = None) -> list[dict]:
    """2026 선수단 배번부에서 구단·등번호·이름·보직 조건에 맞는 줄을 찾는다."""
    if roster.empty:
        return []
    df = roster.copy()
    if team:
        canonical = TEAM_ALIASES.get(team.strip(), team.strip())
        df = df[df.team.str.upper() == canonical.upper()]
    if number is not None and str(number).strip() != "":
        wanted = str(number).strip().rstrip("번")
        df = df[df.number.astype(str) == wanted]
    has_team = bool(team)
    has_num = number is not None and str(number).strip() != ""
    if not query.strip() and not has_team and not has_num:
        return []
    limit = 120 if (has_team and not query.strip()) else 30
    if query.strip() and not (has_team and has_num):
        q = clean_text(query)
        if not has_team:
            for alias, canonical in {**TEAM_ALIASES, **{t: t for t in df.team.unique()}}.items():
                if re.search(rf"(?<![가-힣A-Za-z]){re.escape(alias)}(?![가-힣A-Za-z])", q, re.IGNORECASE):
                    df = df[df.team == canonical]
                    has_team = True
                    break
        if not has_num:
            m_num = re.search(r"(?:등번호|배번)?\s*(\d{1,3})\s*번", q)
            if m_num:
                df = df[df.number.astype(str) == m_num.group(1)]
                has_num = True
        matched_names = [name for name in df.name.unique() if len(name) >= 2 and name in q]
        if matched_names:
            df = df[df.name.isin(matched_names)]
        else:
            matched_roles = [r for r in ROLES if r in q]
            # 일반 기록 질문("통산 탈삼진율 1위 투수")에 배번부가 끼어들지 않게, 구단이 함께 지정됐거나 명단·등번호 질문일 때만 보직으로 거른다
            roster_intent = has_team or has_num or bool(re.search(r"등번호|배번|명단|코칭스태프|선수단", q))
            if matched_roles and roster_intent:
                df = df[df.role.isin(matched_roles)]
            elif not (has_team and has_num) and not (has_num or (has_team and re.search(r"등번호|배번|명단|선수단", q))):
                return []
    return [
        {"구단": row.team, "위치": row.role, "배번": str(row.number), "성명": row.name,
         **({"비고": row.note} if row.note else {}), "쪽": int(row.page)}
        for row in df.head(limit).itertuples()
    ]


class Records:
    """기록류 3권 하이브리드 검색기(BM25 + 문장 임베딩 RRF)와 2026 배번부 조회."""

    def __init__(self, folder: Path = RULES_DIR, embedder: str | None = EMBEDDER):
        self.folder = Path(folder)
        self.roster = extract_roster(self.folder)
        self.chunks = build_chunks(self.folder)
        self.texts = [f"{c.id} [{c.title}]\n{c.text}" for c in self.chunks]
        self.bm25 = BM25Index(self.texts) if self.texts else None
        self.model = None
        self.docs = None
        if embedder and self.texts:
            import torch
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer(embedder, device="cpu", model_kwargs={"dtype": torch.float32})
            saved = torch.load(INDEX, weights_only=False) if INDEX.exists() else {}
            if saved.get("embedder") != embedder or saved.get("texts") != self.texts:
                passages = [f"passage: {t}" for t in self.texts]
                emb = self.model.encode(passages, batch_size=32, normalize_embeddings=True, convert_to_tensor=True)
                INDEX.parent.mkdir(parents=True, exist_ok=True)
                saved = {"embedder": embedder, "texts": self.texts, "docs": emb}
                torch.save(saved, INDEX)
            self.docs = saved["docs"]

    def search(self, query: str = "", top: int = TOP, team: str | None = None, number: str | None = None) -> dict:
        roster_hits = lookup_roster(self.roster, query=query, team=team, number=number)
        if not self.chunks or not query.strip():
            return {"배번부": roster_hits, "기록": []}
        kw_scores = self.bm25.score(query)
        if self.model is not None and self.docs is not None:
            q_vec = self.model.encode([f"query: {clean_text(query)}"], normalize_embeddings=True)
            emb_scores = (q_vec @ self.docs.cpu().numpy().T)[0]
            final = rrf_fuse(emb_scores, kw_scores)
        else:
            final = kw_scores
        indices = (-final).argsort(kind="stable")[:top].tolist()
        found = [{"이름": f"{self.chunks[i].id} [{self.chunks[i].title}]", "문서": self.chunks[i].book,
                  "쪽": self.chunks[i].page, "본문": self.chunks[i].text} for i in indices]
        return {"배번부": roster_hits, "기록": found}
