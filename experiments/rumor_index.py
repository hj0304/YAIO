"""계약 가능성 지수가 과거 FA의 실제 행선지를 맞히는지 본 실험. 실행: python experiments/rumor_index.py

라벨을 붙인 기사 제목(data/raw/rumors/labeled.csv) 가운데 계약 전에 나온 것만 써서, 계약 전날 기준으로 지수를 계산하고
지수가 가장 높은 구단이 실제 계약한 구단인지 본다. 견주는 것은 "원 소속구단에 남는다"(기준선)와 팀 핏만 본 것이다.

- 기사 날짜: 라벨 파일에는 날짜가 없다. 주소에 날짜가 든 기사는 그 날짜를 쓴다. 나머지는 같은 언론사의 날짜를 아는 기사 둘
  (계약 표의 출처 기사, 주소에 날짜가 든 기사) 사이에 일련번호가 끼어 있고 그 둘의 간격이 SURE_GAP일 이내일 때만 그 사이 날짜로 본다.
  이렇게 날짜를 정하지 못한 기사는 계약 전인지 알 수 없어서 버린다. 뉴스 검색 API로 모으면 날짜가 같이 오므로 이 추정이 필요 없다.
- 공식 발표 기사는 답이 적혀 있어서 뺀다. 계약 WINDOW일 전부터 계약 전날까지의 기사만 쓴다.
- 팀 핏: 그 시장을 빼고 학습한 행선지 모형의 구단별 확률.
- 평가 대상은 계약 전 기사가 하나라도 달린 선수다. 수십 명뿐이라 적중률의 표준오차가 10%p쯤 된다.

결과(기사 345건 가운데 날짜를 정한 것 162건, 계약 전 기사가 달린 선수 26명, 그 가운데 이적 13명):
- "원 소속구단에 남는다"와 팀 핏은 둘 다 13명(50%)을 맞힌다. 팀 핏의 1순위는 늘 원 소속구단이라 둘이 같다.
- 지수는 PRIOR 2에서 14명(54%), 1에서 15명, 0.5에서 16명을 맞힌다. 실제 구단에 준 확률의 로그 평균은 팀 핏 -1.79, 지수 -1.63(PRIOR 2)이다.
- PRIOR가 작을수록(기사를 더 믿을수록) 잘 맞았지만 26명으로 값을 고르면 이 26명에 맞춘 것이 된다. 그래서 고르지 않고,
  당사자발 기사 한 건으로는 1순위가 바뀌지 않는 값(2)을 쓴다. 한두 명 차이라 지수가 기준선보다 낫다고 말하기에는 이르다.
- "결별·이탈이 나오면 원 소속구단은 세지 않는다"는 규칙을 끄면 로그 평균이 -1.63에서 -1.64로 조금 나빠진다.
  "소속 표기는 세지 않는다"는 규칙은 이 표본에서는 차이가 거의 없다(-1.629 → -1.630).
- 팀을 옮긴 13명 가운데 지수가 행선지를 맞힌 것은 1명이다. 제목에 새 구단이 계약 전에 나온 경우가 드물다.
"""

import re

import numpy as np
import pandas as pd

from yaio import compensation as c
from yaio import destination as d
from yaio import rumors, tracker
from yaio.data import load
from yaio.pipeline import OUTPUT_DIR
from yaio.league import league_constants

SURE_GAP, WINDOW = 10, 120
PRIORS = [0.5, 1.0, 2.0, 4.0, 8.0]


def _domain(url: str) -> str:
    return re.sub(r"^(www|m|sports)\.", "", re.match(r"https?://([^/]+)", url).group(1)) if url.startswith("http") else ""


def _url_date(url: str):
    match = re.search(r"/(20\d\d)/?([01]\d)/?([0-3]\d)(?:\D|$)", url) or re.search(r"(?<!\d)(20[12]\d)([01]\d)([0-3]\d)\d{0,11}(?!\d)", url)
    try:
        return pd.Timestamp(*map(int, match.groups())) if match else pd.NaT
    except ValueError:
        return pd.NaT


def _serial(url: str) -> float:
    match = re.search(r"(\d{6,})\D*$", url)
    return float(match.group(1)) if match else np.nan


def dated(articles: pd.DataFrame, contracts: pd.DataFrame) -> pd.DataFrame:
    """기사에 date를 붙인다. 정하지 못하면 NaT다."""
    def keys(urls):
        urls = urls.fillna("")
        return pd.DataFrame({"domain": urls.map(_domain), "serial": urls.map(_serial), "date": urls.map(_url_date)})

    signed = pd.to_datetime(contracts.signed_date, errors="coerce")
    known = keys(contracts.source_url).assign(date=signed.to_numpy())
    mine = keys(articles.url)
    # 선수 한 명의 계약을 알린 공식 발표 기사는 그 계약일에 나온 것으로 본다
    names, years = contracts.player_id.str.split("_").str[0], articles.period.str.split("-", expand=True).astype(int)
    official = mine.copy()
    for at in articles.index[articles.label == "official"]:
        found = [name for name in set(names) if name in articles.title[at]]
        day = signed[names.isin(found) & contracts.fa_year.between(years.loc[at, 0], years.loc[at, 1])].dropna()
        if len(found) == 1 and len(day) == 1:
            official.loc[at, "date"] = day.iloc[0]
    anchors = pd.concat([known, mine, official]).dropna().sort_values("serial")
    dates = []
    for row in mine.itertuples():
        same = anchors[anchors.domain == row.domain]
        low, high = same[same.serial <= row.serial].tail(1), same[same.serial >= row.serial].head(1)
        if pd.notna(row.date) or low.empty or high.empty:
            dates.append(row.date)
            continue
        low, high = low.iloc[0], high.iloc[0]
        gap = (high.date - low.date).days
        share = 0.0 if high.serial == low.serial else (row.serial - low.serial) / (high.serial - low.serial)
        dates.append(low.date + pd.Timedelta(days=round(gap * share)) if 0 <= gap <= SURE_GAP else pd.NaT)
    return articles.assign(date=dates)


def fits(table: pd.DataFrame, pools: pd.DataFrame) -> pd.DataFrame:
    """계약한 FA마다 그 시장을 빼고 학습한 모형의 구단별 확률."""
    signed, parts = table[table.signed], []
    for year in sorted(signed.fa_year.unique()):
        train = pools[pools.event.isin(signed.index[signed.fa_year != year])]
        test = pools[pools.event.isin(signed.index[signed.fa_year == year])]
        parts.append(test.assign(fit=c.predict(c.fit(train, d.FEATURES), test)))
    return pd.concat(parts)[["event", "team", "fit"]]


def main():
    team_seasons, contracts = load("team_seasons"), load("fa_contracts")
    batting, pitching, players = c.read_rosters()
    table, pools = d.build(contracts, batting, pitching, players, league_constants(team_seasons), team_seasons, d.read_payroll())
    signed_date = pd.to_datetime(contracts.signed_date, errors="coerce").reindex(table.index)
    events = table[table.signed & signed_date.notna() & (table.fa_year >= 2020)].assign(signed_date=signed_date, player=lambda t: t.player_id.str.split("_").str[0])
    articles = dated(rumors.load_labeled(), contracts)
    print(f"기사 {len(articles)}건 가운데 날짜를 정한 것 {int(articles.date.notna().sum())}건")
    articles = articles[articles.date.notna() & (articles.label != "official")]
    everyone = dict(zip(contracts.player_id.str.split("_").str[0], c.franchise(contracts.prev_team)))  # 다른 선수의 소속 표기를 가려내는 데 쓴다
    fit, rows = fits(table, pools), []
    for event, fa in events.iterrows():
        before = articles[(articles.date < fa.signed_date) & (articles.date >= fa.signed_date - pd.Timedelta(days=WINDOW))]
        links = tracker.link(before, {**everyone, fa.player: fa.prev_team})
        links = links[links.player == fa.player]
        if links.empty:
            continue
        mine = fit[fit.event == event].assign(player=fa.player)
        score = tracker.scores(links, fa.signed_date - pd.Timedelta(days=1))
        row = {"fa_year": fa.fa_year, "player": fa.player, "prev_team": fa.prev_team, "new_team": fa.new_team, "moved": fa.moved,
               "articles": len(links), "with_team": int((links.teams.str.len() > 0).sum()), "score": round(float(score.sum()), 2),
               "fit": mine.loc[mine.fit.idxmax(), "team"]}
        for prior in PRIORS:
            board = tracker.index(mine, score, prior)
            row[f"index_{prior:g}"] = board.loc[board["index"].idxmax(), "team"]
            row[f"p_{prior:g}"] = float(board.loc[board.team == fa.new_team, "index"].iloc[0])
        row["p_fit"] = float(mine.loc[mine.team == fa.new_team, "fit"].iloc[0])
        rows.append(row)
    results = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(results.drop(columns=[column for column in results if column.startswith("p_")]).to_string(index=False))
    report = []
    for name, group in {"기사가 달린 선수 전체": results, "그 가운데 구단이 함께 나온 기사가 있는 선수": results[results.score > 0],
                        "그 가운데 팀을 옮긴 선수": results[results.moved]}.items():
        row = {"group": name, "players": len(group), "moved": int(group.moved.sum()), "stay_baseline": (group.prev_team == group.new_team).mean(),
               "fit": (group.fit == group.new_team).mean(), "fit_log": np.log(group.p_fit).mean()}
        for prior in PRIORS:
            row[f"index_{prior:g}"] = (group[f"index_{prior:g}"] == group.new_team).mean()
            row[f"index_{prior:g}_log"] = np.log(group[f"p_{prior:g}"]).mean()
        report.append(row)
    report = pd.DataFrame(report)
    print(report.round(3).T.to_string(header=False))
    report.to_csv(OUTPUT_DIR / "rumor_index_report.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
