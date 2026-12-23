"""언론사·기자별 FA 루머 보도 성향과 과거 행선지 적중률 집계. 실행: python -m yaio.press

- 보도 성향(press_profile): 모아 둔 기사 제목에서 언론사마다 신뢰 등급(공식 발표·당사자발·기자 관측·단순 언급) 분포와
  루머성 기사 가운데 당사자발 구체 보도의 비중을 센다.
- 행선지 적중률(press_accuracy, grade_accuracy, reporter_accuracy): 계약 발표 전에 나온 당사자발·기자 관측 기사 가운데
  제목에 선수와 구단이 함께 언급된 건(tracker.link 기준)이 실제 계약 구단과 일치했는지 집계한다.
  기사 제목이나 링크 원본은 결과 표에 싣지 않고 집계 숫자만 남긴다.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import compensation as comp
from . import rumors, tracker
from .data import RAW_DIR, load
from .rumor_fetch import press_from_url

SURE_GAP = 10
WINDOW = 120
MIN_PRESS_ARTICLES = 5
MIN_PRESS_CLAIMS = 2
_REPORTER_PATTERNS = (
    re.compile(r"\[([가-힣]{2,4})\s*기자"),
    re.compile(r"\[([가-힣]{2,4})의\s*[가-힣A-Za-z]+"),
    re.compile(r"([가-힣]{2,4})\s*기자\]"),
)


def extract_reporter(title: str, explicit: str = "") -> str:
    """명시된 reporter 열이 있으면 쓰고, 없으면 '[홍길동의 스토브리그]' 같은 제목 말머리에서 기자 이름을 찾는다."""
    if explicit and str(explicit).strip():
        return str(explicit).strip()
    text = str(title or "")
    for pattern in _REPORTER_PATTERNS:
        m = pattern.search(text)
        if m:
            candidate = m.group(1)
            if candidate not in {"오피셜", "단독", "초점", "현장", "인터뷰", "일문일답", "이슈", "분석", "진단"}:
                return candidate
    return ""


def normalize_press(press: str, url: str = "") -> str:
    label = "" if (press is None or pd.isna(press)) else str(press).strip()
    if not label or label.lower() == "nan":
        label = "" if (url is None or pd.isna(url)) else press_from_url(str(url))
    aliases = {"mt": "머니투데이", "starnews": "스타뉴스", "khan": "스포츠경향", "osen": "OSEN", "spotvnews": "스포티비뉴스"}
    return aliases.get(label.lower(), label) or "미상"


def _url_date(url: str):
    if not url:
        return pd.NaT
    match = re.search(r"/(20\d\d)/?([01]\d)/?([0-3]\d)(?:\D|$)", url) or re.search(r"(?<!\d)(20[12]\d)([01]\d)([0-3]\d)\d{0,11}(?!\d)", url)
    try:
        return pd.Timestamp(*map(int, match.groups())) if match else pd.NaT
    except ValueError:
        return pd.NaT


def _serial(url: str) -> float:
    match = re.search(r"(\d{6,})\D*$", url or "")
    return float(match.group(1)) if match else np.nan


def _domain(url: str) -> str:
    m = re.match(r"https?://([^/]+)", url or "")
    return re.sub(r"^(?:www|m|sports)\.", "", m.group(1).lower()) if m else ""


def infer_dates(articles: pd.DataFrame, contracts: pd.DataFrame) -> pd.DataFrame:
    """date 열이 없는 과거 라벨 기사에 URL 날짜와 같은 매체 일련번호 보간으로 날짜를 붙인다."""
    if "date" in articles.columns and articles["date"].notna().all():
        return articles.assign(date=pd.to_datetime(articles["date"], errors="coerce"))

    def keys(urls: pd.Series) -> pd.DataFrame:
        s = urls.fillna("").astype(str)
        return pd.DataFrame({"domain": s.map(_domain), "serial": s.map(_serial), "date": s.map(_url_date)})

    signed = pd.to_datetime(contracts.signed_date, errors="coerce")
    known = keys(contracts.source_url).assign(date=signed.to_numpy())
    mine = keys(articles.url)
    if "date" in articles.columns:
        explicit = pd.to_datetime(articles["date"], errors="coerce")
        mine["date"] = explicit.where(explicit.notna(), mine["date"])

    names = contracts.player_id.str.split("_").str[0]
    official = mine.copy()
    if "period" in articles.columns:
        years = articles.period.fillna("2020-2027").str.split("-", expand=True).astype(int)
        for at in articles.index[articles.label == "official"]:
            found = [name for name in set(names) if name in str(articles.loc[at, "title"])]
            day = signed[names.isin(found) & contracts.fa_year.between(years.loc[at, 0], years.loc[at, 1])].dropna()
            if len(found) == 1 and len(day) == 1:
                official.loc[at, "date"] = day.iloc[0]

    anchors = pd.concat([known, mine, official]).dropna(subset=["serial", "date"]).sort_values("serial")
    dates = []
    for row in mine.itertuples():
        if pd.notna(row.date):
            dates.append(row.date)
            continue
        same = anchors[anchors.domain == row.domain]
        low, high = same[same.serial <= row.serial].tail(1), same[same.serial >= row.serial].head(1)
        if low.empty or high.empty or pd.isna(row.serial):
            dates.append(pd.NaT)
            continue
        low_row, high_row = low.iloc[0], high.iloc[0]
        gap = (high_row.date - low_row.date).days
        share = 0.0 if high_row.serial == low_row.serial else (row.serial - low_row.serial) / (high_row.serial - low_row.serial)
        dates.append(low_row.date + pd.Timedelta(days=round(gap * share)) if 0 <= gap <= SURE_GAP else pd.NaT)
    return articles.assign(date=dates)


def press_profile(articles: pd.DataFrame, min_articles: int = MIN_PRESS_ARTICLES) -> pd.DataFrame:
    """언론사별 등급 분포와 루머 기사 중 당사자발 구체 보도 비율."""
    cols = ["press", "articles", "official", "sourced", "speculation", "mention", "sourced_share"]
    if articles.empty:
        return pd.DataFrame(columns=cols)
    df = articles.copy()
    df["press"] = [normalize_press(p, u) for p, u in zip(df.get("press", ""), df.get("url", ""))]
    counts = df.groupby(["press", "label"]).size().unstack(fill_value=0)
    for label in rumors.LABELS:
        if label not in counts.columns:
            counts[label] = 0
    counts["articles"] = counts[list(rumors.LABELS)].sum(axis=1)
    counts = counts[counts["articles"] >= min_articles].sort_values("articles", ascending=False)
    rumor_cnt = counts["sourced"] + counts["speculation"]
    counts["sourced_share"] = np.where(rumor_cnt > 0, counts["sourced"] / rumor_cnt, np.nan)
    return counts.reset_index()[cols]


def pre_signing_claims(articles: pd.DataFrame, contracts: pd.DataFrame) -> pd.DataFrame:
    """계약 발표 전 WINDOW일 안에 나온 당사자발·기자 관측 기사 중 (선수, 언급 구단) 주장 단위 표."""
    cols = ["fa_year", "player", "prev_team", "new_team", "moved", "press", "reporter", "label", "claimed_team", "hit"]
    if articles.empty or contracts.empty:
        return pd.DataFrame(columns=cols)
    dated_articles = infer_dates(articles, contracts)
    rumor_only = dated_articles[dated_articles.date.notna() & dated_articles.label.isin(["sourced", "speculation"])].copy()
    if rumor_only.empty:
        return pd.DataFrame(columns=cols)
    rumor_only["press"] = [normalize_press(p, u) for p, u in zip(rumor_only.get("press", ""), rumor_only.get("url", ""))]
    explicit_rep = rumor_only["reporter"] if "reporter" in rumor_only.columns else [""] * len(rumor_only)
    rumor_only["reporter"] = [extract_reporter(t, r) for t, r in zip(rumor_only["title"], explicit_rep)]

    c = contracts.copy()
    c["signed_dt"] = pd.to_datetime(c.signed_date, errors="coerce")
    c["prev_canon"] = comp.franchise(c.prev_team)
    c["new_canon"] = comp.franchise(c.new_team.fillna(""))
    c["player"] = c.player_id.str.split("_").str[0]
    signed_fa = c[c.total.notna() & c.signed_dt.notna() & (c.new_canon != "")]
    everyone = dict(zip(c.player, c.prev_canon))

    rows = []
    for fa in signed_fa.itertuples():
        window_rows = rumor_only[(rumor_only.date < fa.signed_dt) & (rumor_only.date >= fa.signed_dt - pd.Timedelta(days=WINDOW))]
        if window_rows.empty:
            continue
        linked = tracker.link(window_rows, {**everyone, fa.player: fa.prev_canon})
        # link()는 reporter 열을 버리므로 제목 기준으로 다시 매핑한다
        rep_of = dict(zip(window_rows["title"], window_rows["reporter"]))
        mine = linked[linked.player == fa.player]
        for item in mine.itertuples():
            for claimed_team in item.teams:
                rows.append({
                    "fa_year": int(fa.fa_year),
                    "player": fa.player,
                    "prev_team": fa.prev_canon,
                    "new_team": fa.new_canon,
                    "moved": bool(fa.prev_canon != fa.new_canon),
                    "press": item.press,
                    "reporter": rep_of.get(item.title, ""),
                    "label": item.label,
                    "claimed_team": claimed_team,
                    "hit": int(claimed_team == fa.new_canon),
                })
    return pd.DataFrame(rows, columns=cols)


def summarize_claims(claims: pd.DataFrame, by: str, min_claims: int = MIN_PRESS_CLAIMS) -> pd.DataFrame:
    """언론사(press), 등급(label), 기자(reporter) 기준으로 행선지 언급 적중률을 집계한다."""
    cols = [by, "claims", "hits", "hit_rate", "moved_claims", "moved_hits", "moved_hit_rate", "sourced_claims"]
    if claims.empty:
        return pd.DataFrame(columns=cols)
    valid = claims[claims[by].astype(str).str.strip() != ""]
    if valid.empty:
        return pd.DataFrame(columns=cols)
    rows = []
    for key, group in valid.groupby(by):
        if len(group) < min_claims:
            continue
        moved = group[group.moved]
        rows.append({
            by: key,
            "claims": len(group),
            "hits": int(group.hit.sum()),
            "hit_rate": float(group.hit.mean()),
            "moved_claims": len(moved),
            "moved_hits": int(moved.hit.sum()) if len(moved) else 0,
            "moved_hit_rate": float(moved.hit.mean()) if len(moved) else np.nan,
            "sourced_claims": int((group.label == "sourced").sum()),
        })
    if not rows:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(rows, columns=cols).sort_values(["claims", "hit_rate"], ascending=[False, False]).reset_index(drop=True)


def run(data_dir: Path = RAW_DIR, graded_tracked: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """라벨된 과거 기사와 현재 추적 기사로 언론사 성향·적중률 표를 만든다."""
    labeled_path = Path(data_dir) / rumors.LABELED_FILE
    if not labeled_path.exists():
        return {}
    labeled = pd.read_csv(labeled_path, encoding="utf-8-sig")
    combined = [labeled[["title", "label", "press", "url"]]]
    if graded_tracked is not None and len(graded_tracked):
        combined.append(graded_tracked[["title", "label", "press", "url"]])
    else:
        tracked = tracker.read_tracked(data_dir)
        if len(tracked):
            label_of = {name: code for code, name in rumors.NAMES.items()}
            graded = [label_of[row["등급"]] for row in rumors.grade(tracked.title.tolist())["기사"]]
            combined.append(tracked.assign(label=graded)[["title", "label", "press", "url"]])
    all_articles = pd.concat(combined, ignore_index=True).drop_duplicates(subset=["title"])

    contracts = load("fa_contracts", data_dir)
    claims = pre_signing_claims(labeled, contracts)
    profile = press_profile(all_articles)
    by_press = summarize_claims(claims, "press", min_claims=1)
    by_grade = summarize_claims(claims, "label", min_claims=1)
    by_reporter = summarize_claims(claims, "reporter", min_claims=1)
    merged_press = profile.merge(by_press, on="press", how="left")
    out = {"press_report": merged_press, "press_grade_report": by_grade}
    if len(by_reporter):
        out["reporter_report"] = by_reporter
    return out


def main():
    results = run()
    if not results:
        print("라벨된 루머 파일이 없다.")
        return
    pd.set_option("display.width", 220)
    print("=== 등급별 계약 전 구단 언급 적중률 ===")
    print(results["press_grade_report"].round(3).to_string(index=False))
    print("\n=== 언론사별 보도 성향 및 적중률 ===")
    print(results["press_report"].round(3).to_string(index=False))
    if "reporter_report" in results:
        print("\n=== 제목 기명 기자·칼럼 적중률 ===")
        print(results["reporter_report"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
