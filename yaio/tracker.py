"""루머 트래커. 실행: python -m yaio.tracker

모아 둔 기사 제목에서 FA 선수와 구단을 찾고, 미계약 FA마다 구단별 계약 가능성 지수를 낸다. 기획서의 루머 트래커에 해당한다.

- 기사: data/raw/rumors/tracked.csv(date, press, title, url). 제목, 날짜, 링크만 두고 본문은 두지 않는다. 저장소에 올리지 않는다.
- 등급: 제목마다 신뢰 등급을 매긴다(yaio/rumors.py의 분류기).
- 선수와 구단 찾기: 제목에 선수 이름과 구단 이름(별칭 포함)이 글자 그대로 나오는지 본다. 구단 이름 바로 뒤에 선수 이름이 붙은
  "LG 오지환" 같은 표기는 그 선수의 소속을 적은 것이라 세지 않는다. 제목에 결별, 이탈 같은 말이 있으면 원 소속구단은 세지 않는다.
- 루머 점수: 선수와 구단이 한 제목에 나온 기사마다 등급 가중치 × 최신성을 더한다. 최신성은 14일마다 절반이 된다.
  당사자발 구체 보도는 1, 기자 관측은 0.5다. 단순 언급은 새 정보가 없어서 0이다. 공식 발표도 0이다. 미계약 선수의 이름이 나온
  공식 발표는 FA 공시나 다른 선수의 계약이기 때문이다. 본인 계약이 발표되면 계약 표(fa_contracts.csv)에 넣고, 그러면 트래커에서 빠진다.
  날짜가 없는 기사도 세지 않는다.
- 계약 가능성 지수: (PRIOR × 팀 핏 + 루머 점수) ÷ (PRIOR + 그 선수의 루머 점수 합). 팀 핏은 행선지 예측이 준 구단별 확률이다.
  기사가 없으면 지수는 팀 핏과 같고, 기사가 쌓일수록 기사 쪽으로 기운다. PRIOR는 팀 핏을 오늘 나온 당사자발 기사 몇 건만큼 믿을지다.
- 한계: 별명("두찬호")이나 "FA 투수 최대어" 같은 표현은 제목만으로는 누구인지 알 수 없다. 함께 나왔다고 해서 그 구단과 협상한다는
  뜻은 아니다. 과거 기사로 본 적중률은 experiments/rumor_index.py에 있다. 계약 전 기사가 달린 선수가 26명뿐이라
  PRIOR를 데이터로 정하지 못했다. 팀 핏이 0.5 넘게 앞선 구단이 오늘 나온 당사자발 기사 한 건으로는 뒤집히지 않고 두 건이면 뒤집히는 값(2)으로 두었다.
"""

import re
from pathlib import Path

import pandas as pd

from . import rumors
from .compensation import franchise
from .data import RAW_DIR, load

TRACKED_FILE = "rumors/tracked.csv"  # 없어도 된다
ALIASES = {
    "KIA": "KIA 기아 타이거즈", "LG": "LG 엘지 트윈스", "KT": "KT kt 케이티 위즈", "SSG": "SSG 랜더스 SK 와이번스", "NC": "NC 엔씨 다이노스",
    "삼성": "삼성 라이온즈", "두산": "두산 베어스", "롯데": "롯데 자이언츠", "한화": "한화 이글스", "키움": "키움 히어로즈 넥센",
}
_TEAM_OF = {alias: team for team, text in ALIASES.items() for alias in text.split()}
_TEAM = "|".join(sorted(map(re.escape, _TEAM_OF), key=len, reverse=True))
_LEAVING = re.compile("결별|이탈|떠나|떠난|떠날|유출|작별|외면")
WEIGHTS = {"official": 0.0, "sourced": 1.0, "speculation": 0.5, "mention": 0.0}
HALF_LIFE = 14  # 일
PRIOR = 2.0


def mentions(title: str, names) -> dict[str, list[str]]:
    """제목에 나온 선수마다 함께 나온 구단. {선수 이름: [구단, ...]}. names에 든 이름만 찾는다.

    두 글자 이름은 앞에 한글이 붙어 있으면 다른 이름의 일부로 본다("김정훈"의 "정훈").
    """
    found = [name for name in names if re.search((r"(?<![가-힣])" if len(name) == 2 else "") + re.escape(name), title)]
    if not found:
        return {}
    rest = re.sub(rf"({_TEAM})\s?(?={'|'.join(map(re.escape, names))})", " ", title)  # 소속 표기는 지운다
    teams = sorted({_TEAM_OF[alias] for alias in re.findall(_TEAM, rest)})
    return {name: teams for name in found}


def link(articles: pd.DataFrame, prev_team: dict[str, str]) -> pd.DataFrame:
    """기사와 선수가 만나는 곳마다 한 줄. teams는 그 선수에게 세는 구단 목록이다. prev_team은 {선수 이름: 원 소속구단}."""
    rows = []
    for article in articles.itertuples():
        for name, teams in mentions(article.title, list(prev_team)).items():
            if _LEAVING.search(article.title):
                teams = [team for team in teams if team != prev_team[name]]
            rows.append({"player": name, "date": article.date, "label": article.label, "teams": teams, "title": article.title,
                         "press": article.press, "url": article.url})
    return pd.DataFrame(rows, columns=["player", "date", "label", "teams", "title", "press", "url"])


def scores(links: pd.DataFrame, today) -> pd.Series:
    """(선수, 구단)마다 루머 점수. 등급 가중치 × 0.5^(지난 날수 ÷ HALF_LIFE)를 더한다."""
    links = links[links.date.notna()].explode("teams").dropna(subset="teams")
    age = (pd.Timestamp(today) - pd.to_datetime(links.date)).dt.days.clip(lower=0)
    weight = links.label.map(WEIGHTS) * 0.5 ** (age / HALF_LIFE)
    return weight.groupby([links.player, links.teams]).sum().rename_axis(["player", "team"]).rename("score")


def index(fit: pd.DataFrame, score: pd.Series, prior: float = PRIOR) -> pd.DataFrame:
    """팀 핏(player, team, fit. 선수마다 합이 1)에 루머 점수를 합쳐 구단별 계약 가능성 지수를 붙인다."""
    table = fit.join(score, on=["player", "team"]).fillna({"score": 0.0})
    total = table.groupby("player").score.transform("sum")
    return table.assign(index=(prior * table.fit + table.score) / (prior + total))


def read_tracked(data_dir=RAW_DIR) -> pd.DataFrame:
    """모아 둔 기사. 파일이 없으면 빈 표다."""
    path = Path(data_dir) / TRACKED_FILE
    if not path.exists():
        return pd.DataFrame(columns=["date", "press", "title", "url"])
    return pd.read_csv(path, encoding="utf-8-sig", dtype=str).fillna({"press": "", "url": ""})


def run(fit: pd.DataFrame, data_dir=RAW_DIR, today=None) -> dict[str, pd.DataFrame]:
    """미계약 FA의 기사 표(rumor_articles)와 구단별 지수 표(rumor_tracker)를 만든다. fit은 destination.fit_open의 결과다.

    제목에서는 그 시장의 FA를 모두 찾는다. 이미 계약한 선수의 소속 표기("삼성 구자욱")를 미계약 선수의 구단으로 세지 않기 위해서다.
    """
    articles = read_tracked(data_dir)
    if fit.empty or articles.empty:
        return {}
    today = pd.Timestamp(today or pd.Timestamp.today().date())
    label_of = {name: label for label, name in rumors.NAMES.items()}
    articles = articles.assign(label=[label_of[row["등급"]] for row in rumors.grade(articles.title.tolist())["기사"]])
    fit = fit.assign(player=fit.player_id.str.split("_").str[0]).rename(columns={"prob": "fit"})
    market = load("fa_contracts", data_dir).query("fa_year == @fit.fa_year.max()")
    links = link(articles, dict(zip(market.player_id.str.split("_").str[0], franchise(market.prev_team))))
    links = links[links.player.isin(fit.player)]
    board = index(fit, scores(links, today)).assign(as_of=today.date().isoformat())
    return {"rumor_articles": links.assign(teams=links.teams.str.join(";")).sort_values(["player", "date"], ascending=[True, False]),
            "rumor_tracker": board[["as_of", "fa_year", "player_id", "prev_team", "team", "fit", "score", "index"]]}


def main():
    from . import destination

    results = run(destination.run()["destination_fit"])
    if not results:
        print(f"기사 파일({TRACKED_FILE})이나 미계약 FA가 없다")
        return
    board, articles = results["rumor_tracker"], results["rumor_articles"]
    pd.set_option("display.width", 200)
    print(articles.groupby(["player", "label"]).size().unstack(fill_value=0).to_string())
    top = board.sort_values(["player_id", "index"], ascending=[True, False]).groupby("player_id").head(3)
    print(top.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
