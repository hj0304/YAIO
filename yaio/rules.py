"""KBO 규약·리그규정·야구규칙 PDF를 조문 단위 조각으로 나눈다.

PDF는 재배포할 수 없어 data/raw/rules(커밋 제외)에 직접 내려받아 둔다. 쪽 번호는 2026년판 기준이다.
"""
import re
from dataclasses import dataclass
from pathlib import Path

RULES_DIR = Path(__file__).resolve().parent.parent / "data" / "raw" / "rules"
MAX_CHARS = 900  # 이보다 긴 조문은 항·호 경계에서 나눈다

# 문서 안에서 규정이 시작하는 PDF 쪽. None은 검색에 넣지 않는 쪽(목차, 서식, 영문 계약서, 담당자 명단)이다.
SECTIONS = {
    "2026_야구규약.pdf": {
        1: None, 14: "KBO 정관", 27: None, 37: "KBO 규약", 111: None, 113: "야구선수계약서", 130: None, 131: "감독·코치 계약서", 136: None,
        139: "외국인선수 고용규정", 144: "외국인선수 계약서", 159: None, 183: "야구규칙위원회 규정", 184: "상벌위원회 규정",
        185: "KBO 경기사용구 규정", 189: "KBO 배트 공인규정", 194: "KBO 선수 연금보험 규정(KDB생명)", 202: "KBO 선수 연금보험 규정(삼성생명)",
        205: None, 207: "한·미 선수계약협정", 213: None, 226: "한·일 선수계약협정", 231: "한·대만 선수계약협정", 235: "대한야구소프트볼협회 협정서",
        239: None, 241: "국가대표팀 운영규정", 253: None,
    },
    "2026_리그규정.pdf": {
        1: None, 13: "KBO 리그규정", 65: "고척스카이돔 그라운드룰", 66: None, 67: "ABS 규정", 70: "경기의 스피드업", 75: "피치클락 규정",
        91: "기록 이의신청 심의 제도", 92: "선수단 행동 관련 지침", 93: "벌칙내규", 97: "KBO 표창규정", 102: None,
    },
    "2026_야구규칙.pdf": {1: None, 25: "야구규칙"},
}
_ARTICLE = re.compile(r"^제(\d+)조(?:의 ?(\d+))?\s*(?:[\[(]([^\])]+)[\])]|([^①-⑳\n]{2,40}?)\s*$)?")
_ITEM = re.compile(r"^\s*(?:[①-⑳㉑-㉟]|\d{1,2}[.)] |[가-하][.)] |― |\* |[⒜-⒵⑴-⒇]|\([A-Za-z]\)|\[(?:원주|부기|주\d*|예외|예)\]|■|제\d+장)")
_REVISION = re.compile(r"[\[(]\s*\d{4}\.[^\])가-힣]*(?:개정|신설|규칙위원회)\s*[\])]")


@dataclass
class Chunk:
    id: str        # 규정 이름과 조 번호. 나뉜 조문은 같은 id를 나눠 갖고 part만 다르다
    section: str
    title: str
    part: int
    page: int
    text: str


def read_pages(path: Path) -> list[str]:
    import pypdfium2

    with pypdfium2.PdfDocument(path) as pdf:
        return [page.get_textpage().get_text_range() for page in pdf]


def join_lines(text: str) -> str:
    """PDF 줄바꿈으로 끊긴 낱말을 잇고 개정 이력을 뺀다. 항·호가 시작하는 줄은 그대로 둔다."""
    text = re.sub(r"[\r\n]+", "\n", text)
    lines: list[str] = []
    for line in text.split("\n"):
        # "한다."가 줄바꿈으로 끊겨 "다."로 시작하는 줄과 "나." 다음의 "다." 항목을 구별한다
        sentence_end = re.match(r"^\s*다\. ?", line) and not any(re.match(r"^\s*나\.", before) for before in lines[-3:])
        if lines and (sentence_end or not _ITEM.match(line)):
            lines[-1] += line
        else:
            lines.append(line)
    text = _REVISION.sub("", "\n".join(lines))
    return re.sub(r"[ \t]+", " ", text).strip()


def _split_long(text: str) -> list[str]:
    parts = [""]
    for line in text.split("\n"):
        if parts[-1] and len(parts[-1]) + len(line) > MAX_CHARS:
            parts.append("")
        parts[-1] += line + "\n"
    return [part.strip() for part in parts if part.strip()]


def _body_lines(page: str, is_playing_rules: bool) -> list[str]:
    """쪽 번호와 머리글을 뺀 줄."""
    lines = [line for line in re.split(r"[\r\n]+", page) if line.strip()]
    if is_playing_rules:
        head = re.compile(r"^\s*(?:[․·]\s*\d+\s*[․·]|(?:\d\.\d\d|\d+(?:~\d+)?\s+용어의 정의|용어의 정의 \d+).*|.{1,20} \d\.\d\d~?(?:\d\.\d\d)?)\s*$")
        for _ in range(2):
            if lines and head.match(lines[0]) and any(re.match(r"^\s*[․·]\s*\d+\s*[․·]", x) for x in lines[:2]):
                lines.pop(0)
        return lines
    return lines[1:] if lines and re.fullmatch(r"\s*\d{1,3}\s*", lines[0]) else lines


def _heading(line: str, section: str, last: tuple) -> tuple[tuple, str, str] | None:
    """새 조문이 시작하는 줄이면 (순서, 조 이름, 제목)을 돌려준다."""
    line = line.strip()
    if section == "야구규칙":
        if (m := re.match(r"^(\d)\.(\d\d) (.+)", line)) and m[2] != "00":
            order = (int(m[1]), int(m[2]))
            if order in {(last[0], last[1] + 1), (last[0] + 1, 1)}:
                return order, f"{m[1]}.{m[2]}", m[3]
        if (m := re.match(r"^(\d{1,2})\. ?([A-Z][^\n]+)", line)) and last >= (9, 23):
            order = (10, int(m[1]))
            if order == ((10, last[1] + 1) if last[0] == 10 else (10, 1)):
                return order, f"용어의 정의 {m[1]}", m[2]
        return None
    if m := _ARTICLE.match(line):
        order = (int(m[1]), int(m[2] or 0))
        title = (m[3] or m[4] or "").strip()
        numbered_only = not title and re.match(r"^제\d+조 \S", line) and section == "야구규칙위원회 규정"
        if (title or numbered_only) and last < order <= (last[0] + 3, 99):
            return order, f"제{m[1]}조" + (f"의{m[2]}" if m[2] else ""), title
    return None


def build_chunks(folder: Path = RULES_DIR) -> list[Chunk]:
    chunks: list[Chunk] = []
    for filename, starts in SECTIONS.items():
        section, current, last = None, None, (0, 0)
        articles: list[dict] = []
        for number, page in enumerate(read_pages(folder / filename), 1):
            if number in starts:
                section, last = starts[number], (0, 0)
                current = None
            if section is None:
                continue
            for line in _body_lines(page, section == "야구규칙"):
                found = _heading(line, section, last)
                if found or current is None:
                    if found:
                        last = found[0]
                    current = {"section": section, "name": found[1] if found else "", "title": found[2] if found else "", "page": number, "lines": []}
                    articles.append(current)
                current["lines"].append(line)
        for article in articles:
            text = join_lines("\n".join(article["lines"]))
            if len(text) < 25:
                continue
            for part, piece in enumerate(_split_long(text), 1):
                name = " ".join(x for x in (article["section"], article["name"]) if x)
                chunks.append(Chunk(name, article["section"], article["title"], part, article["page"], piece))
    return chunks
