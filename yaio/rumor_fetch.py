"""FA 루머 기사 제목 자동 수집기. 실행: python -m yaio.rumor_fetch [--dry-run]

원칙:
- KBO 홈페이지나 커뮤니티는 크롤링하지 않는다.
- 네이버 뉴스 검색 공식 OpenAPI(.env의 NAVER_CLIENT_ID, NAVER_CLIENT_SECRET)가 있으면 우선 쓰고,
  키가 없으면 공개 Google 뉴스 RSS 피드(news.google.com/rss/search)에서 제목·날짜·언론사·링크만 받아 온다.
- 기사 본문은 열거나 저장하지 않으며, 결과는 data/raw/rumors/tracked.csv(커밋 제외)에만 덧붙인다.
"""
from __future__ import annotations

import argparse
import email.utils
import html
import json
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

from .data import RAW_DIR, load
from .rules_chat import ROOT
from .tracker import TRACKED_FILE, read_tracked

NAVER_URL = "https://openapi.naver.com/v1/search/news.json"
GOOGLE_RSS_URL = "https://news.google.com/rss/search"

DOMAIN_PRESS = {
    "osen.co.kr": "OSEN",
    "spotvnews.co.kr": "스포티비뉴스",
    "mksports.co.kr": "MK스포츠",
    "khan.co.kr": "스포츠경향",
    "sports.khan.co.kr": "스포츠경향",
    "starnewskorea.com": "스타뉴스",
    "mt.co.kr": "머니투데이",
    "newsis.com": "뉴시스",
    "sportsseoul.com": "스포츠서울",
    "xportsnews.com": "엑스포츠뉴스",
    "mydaily.co.kr": "마이데일리",
    "sportschosun.com": "스포츠조선",
    "donga.com": "스포츠동아",
    "isplus.com": "일간스포츠",
    "yna.co.kr": "연합뉴스",
    "hankookilbo.com": "한국일보",
    "seoul.co.kr": "서울신문",
    "dailian.co.kr": "데일리안",
    "nocutnews.co.kr": "노컷뉴스",
    "ytn.co.kr": "YTN",
    "KBS": "KBS",
}
_HTML_TAG = re.compile(r"<[^>]+>")
_BASEBALL_HINT = re.compile(r"FA|프로야구|KBO|스토브리그|계약|협상|잔류|이적|보상|구단|트윈스|베어스|타이거즈|라이온즈|이글스|위즈|랜더스|다이노스|자이언츠|히어로즈")


def _env_value(name: str) -> str:
    import os

    if os.environ.get(name):
        return os.environ[name].strip()
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8-sig").splitlines():
            if line.startswith(name + "="):
                return line.split("=", 1)[1].strip().strip("\"'")
    return ""


def clean_headline(raw_title: str, press: str = "") -> str:
    """HTML 태그·엔티티를 풀고, RSS 제목 끝에 붙은 ' - 언론사명' 꼬리를 뗀다."""
    title = html.unescape(_HTML_TAG.sub("", raw_title or "")).strip()
    title = re.sub(r"\s+", " ", title)
    if press and title.endswith(f" - {press}"):
        title = title[: -(len(press) + 3)].strip()
    else:
        title = re.sub(r"\s+-\s+[가-힣A-Za-z0-9·.]{2,18}$", "", title).strip()
    return title


def press_from_url(url: str) -> str:
    if not url or not url.startswith("http"):
        return ""
    host = urllib.parse.urlparse(url).netloc.lower()
    host = re.sub(r"^(?:www|m|news|view)\.", "", host)
    for domain, label in DOMAIN_PRESS.items():
        if host == domain or host.endswith("." + domain):
            return label
    return host.split(".")[0] if host else ""


def parse_pubdate(raw_date: str) -> str:
    """RFC 2822 또는 ISO 날짜 문자열을 YYYY-MM-DD로 바꾼다."""
    if not raw_date:
        return ""
    try:
        dt = email.utils.parsedate_to_datetime(raw_date)
        return dt.date().isoformat()
    except (TypeError, ValueError):
        ts = pd.to_datetime(raw_date, errors="coerce")
        return ts.date().isoformat() if pd.notna(ts) else ""


def parse_naver_json(payload: dict) -> list[dict]:
    rows = []
    for item in payload.get("items", []):
        url = (item.get("originallink") or item.get("link") or "").strip()
        press = press_from_url(url)
        title = clean_headline(item.get("title", ""), press)
        date = parse_pubdate(item.get("pubDate", ""))
        if title:
            rows.append({"date": date, "press": press, "title": title, "url": url})
    return rows


def parse_google_rss(xml_text: str) -> list[dict]:
    rows = []
    root = ET.fromstring(xml_text)
    for item in root.findall("./channel/item"):
        source_el = item.find("source")
        press = (source_el.text or "").strip() if source_el is not None else ""
        url = (item.findtext("link") or "").strip()
        if not press:
            press = press_from_url(url)
        title = clean_headline(item.findtext("title") or "", press)
        date = parse_pubdate(item.findtext("pubDate") or "")
        if title:
            rows.append({"date": date, "press": press, "title": title, "url": url})
    return rows


def fetch_naver(query: str, display: int = 20, client_id: str = "", client_secret: str = "") -> list[dict]:
    cid = client_id or _env_value("NAVER_CLIENT_ID")
    secret = client_secret or _env_value("NAVER_CLIENT_SECRET")
    if not cid or not secret:
        raise RuntimeError("NAVER_CLIENT_ID 또는 NAVER_CLIENT_SECRET이 설정되지 않았다")
    params = urllib.parse.urlencode({"query": query, "display": min(max(display, 1), 100), "sort": "date"})
    req = urllib.request.Request(
        f"{NAVER_URL}?{params}",
        headers={"X-Naver-Client-Id": cid, "X-Naver-Client-Secret": secret, "User-Agent": "yaio-rumor-fetch/0.1"},
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        return parse_naver_json(json.load(resp))


def fetch_google_rss(query: str, limit: int = 20) -> list[dict]:
    params = urllib.parse.urlencode({"q": query, "hl": "ko", "gl": "KR", "ceid": "KR:ko"})
    req = urllib.request.Request(f"{GOOGLE_RSS_URL}?{params}", headers={"User-Agent": "Mozilla/5.0 yaio-rss/0.1"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        xml_text = resp.read().decode("utf-8", errors="replace")
    return parse_google_rss(xml_text)[:limit]


def _norm_title(title: str) -> str:
    return re.sub(r"[\s\"'‘’“”\[\]()·….,!?-]+", "", str(title)).lower()


def merge_articles(existing: pd.DataFrame, incoming: list[dict], player_names: list[str] | None = None) -> tuple[pd.DataFrame, int]:
    """새 기사 목록에서 야구·FA 관련 기사만 추리고 기존 tracked.csv와 중복을 제거해 합친다."""
    base = existing.copy() if len(existing) else pd.DataFrame(columns=["date", "press", "title", "url"])
    seen_titles = {_norm_title(t) for t in base["title"].dropna()}
    seen_urls = {str(u).strip() for u in base["url"].dropna() if str(u).strip()}
    added = []
    for row in incoming:
        title = str(row.get("title", "")).strip()
        url = str(row.get("url", "")).strip()
        key = _norm_title(title)
        if not key or key in seen_titles or (url and url in seen_urls):
            continue
        if player_names:
            has_player = any(name in title for name in player_names)
            if not (has_player and _BASEBALL_HINT.search(title)):
                continue
        elif not _BASEBALL_HINT.search(title):
            continue
        seen_titles.add(key)
        if url:
            seen_urls.add(url)
        added.append({"date": row.get("date", ""), "press": row.get("press", ""), "title": title, "url": url})
    if not added:
        return base, 0
    merged = pd.concat([base, pd.DataFrame(added)], ignore_index=True)
    merged = merged.sort_values("date", ascending=False, kind="stable").reset_index(drop=True)
    return merged[["date", "press", "title", "url"]], len(added)


def unsigned_players(data_dir: Path = RAW_DIR) -> list[str]:
    contracts = load("fa_contracts", data_dir)
    if contracts.empty:
        return []
    latest = contracts[contracts.fa_year == contracts.fa_year.max()]
    waiting = latest[latest.total.isna()]
    return sorted({pid.split("_")[0] for pid in waiting.player_id.dropna()})


def collect(source: str = "auto", per_player: int = 10, dry_run: bool = False, data_dir: Path = RAW_DIR,
            players: list[str] | None = None, fetcher=None) -> dict:
    """미계약 FA 선수마다 최신 뉴스 제목을 모아 tracked.csv를 갱신한다."""
    targets = players if players is not None else unsigned_players(data_dir)
    if not targets:
        return {"source": "none", "players": [], "fetched": 0, "added": 0, "total": len(read_tracked(data_dir))}

    use_naver = source == "naver" or (source == "auto" and bool(_env_value("NAVER_CLIENT_ID") and _env_value("NAVER_CLIENT_SECRET")))
    chosen = "naver" if use_naver else "rss"
    if fetcher is None:
        fetcher = (lambda q, n: fetch_naver(q, display=n)) if use_naver else (lambda q, n: fetch_google_rss(q, limit=n))

    incoming: list[dict] = []
    for name in targets:
        incoming.extend(fetcher(f"KBO FA {name}", per_player))
    existing = read_tracked(data_dir)
    merged, added_count = merge_articles(existing, incoming, player_names=targets)
    if not dry_run and added_count > 0:
        out_path = Path(data_dir) / TRACKED_FILE
        out_path.parent.mkdir(parents=True, exist_ok=True)
        merged.to_csv(out_path, index=False, encoding="utf-8-sig")
    return {"source": chosen, "players": targets, "fetched": len(incoming), "added": added_count, "total": len(merged)}


def main():
    parser = argparse.ArgumentParser(description="미계약 KBO FA 루머 기사 제목 자동 수집")
    parser.add_argument("--source", choices=("auto", "naver", "rss"), default="auto")
    parser.add_argument("--limit", type=int, default=10, help="선수당 가져올 최대 검색 결과 수")
    parser.add_argument("--dry-run", action="store_true", help="파일에 쓰지 않고 새로 추가될 건수만 확인")
    args = parser.parse_args()
    summary = collect(source=args.source, per_player=args.limit, dry_run=args.dry_run)
    print(f"수집 경로: {summary['source']} · 대상 선수 {len(summary['players'])}명({', '.join(summary['players'])})"
          f" · 검색 {summary['fetched']}건 · 신규 추가 {summary['added']}건 · 누적 {summary['total']}건")


if __name__ == "__main__":
    main()
