"""모델이 계산해 둔 결과를 질문에 답하기 좋은 모양으로 꺼내는 도구. Agent, API 서버, MCP 서버가 같은 함수를 쓴다.

값은 data/processed의 표(python -m yaio.pipeline 결과)에서 읽고, 화면에 보일 자릿수로 미리 다듬어 돌려준다.
Agent는 여기서 나온 숫자만 답에 쓸 수 있으므로, 답에 필요한 숫자(차이, 비율)는 도구가 계산해서 준다.
함수의 설명글(docstring)은 모델이 어떤 도구를 부를지 고를 때 읽는 글이다.
"""
from pathlib import Path

import pandas as pd

DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
TEAM_ALIASES = {
    "기아": "KIA", "타이거즈": "KIA", "엘지": "LG", "트윈스": "LG", "케이티": "KT", "위즈": "KT", "에스에스지": "SSG", "랜더스": "SSG",
    "엔씨": "NC", "다이노스": "NC", "라이온즈": "삼성", "베어스": "두산", "자이언츠": "롯데", "이글스": "한화", "히어로즈": "키움",
}
_cache: dict[str, tuple[float, pd.DataFrame]] = {}
_rules = None
_records = None


def _table(name: str) -> pd.DataFrame:
    """결과 표를 읽는다. 파이프라인을 다시 돌려 파일이 바뀌면 새로 읽는다."""
    path = DIR / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path.name}이 없다. python -m yaio.pipeline을 먼저 실행한다")
    stamp = path.stat().st_mtime
    if _cache.get(name, (None,))[0] != stamp:
        _cache[name] = (stamp, pd.read_csv(path, encoding="utf-8-sig"))
    return _cache[name][1]


def _num(value: float, digits: int = 1) -> str:
    """54.0은 '54', 37.31은 '37.3'. 모델이 옮겨 적다 자릿수를 바꾸지 않게 끝의 0을 뗀다."""
    text = f"{value:.{digits}f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def _won(value: float) -> str:
    return f"{_num(value)}억"


def _pct(value: float, signed: bool = False) -> str:
    return f"{value:+.0%}" if signed else f"{value:.0%}"


def _name(player_id: str) -> str:
    return player_id.split("_")[0]


def _find(table: pd.DataFrame, player: str, column: str = "player_id") -> pd.DataFrame:
    """이름이 같은 줄. 없으면 이름에 그 글자가 든 줄."""
    names = table[column].map(_name)
    player = player.strip()
    exact = table[names == player]
    return exact if len(exact) else table[names.str.contains(player, regex=False)]


def _contract(row) -> str:
    option = f"+{row.option_years:.0f}" if row.option_years > 0 else ""
    return f"{row.years:.0f}{option}년 {_won(row.total)}"


def _judged(row) -> dict:
    return {
        "선수": _name(row.player_id), "FA 시장": int(row.fa_year), "결과": row.result, "구단": f"{row.prev_team} → {row.new_team}",
        "계약": _contract(row), "판정": row.verdict, "적정 금액": _won(row.fair_linear),
        "실제 − 적정": ("+" if row.total >= row.fair_linear else "-") + _won(abs(row.total - row.fair_linear)), "거품도(적정 금액 대비)": _pct(row.overpay, signed=True),
        "적정 구간(80%)": f"{_won(row.fair_low)}~{_won(row.fair_high)}", "적정 구간(50%)": f"{_won(row.fair_inner_low)}~{_won(row.fair_inner_high)}",
        "시장 예상가": _won(row.market_linear), "다음 시즌 예측 WAR": _num(row.proj_war), "계약 첫 시즌 나이": int(row.age),
        "비슷한 과거 계약": row.comparables,
    }


def _waiting(row) -> dict:
    chances = {f"{n}년{'+' if n == 5 else ''}": _pct(getattr(row, f"p_{n}y")) for n in range(1, 6) if getattr(row, f"p_{n}y") >= 0.1}
    out = {
        "선수": _name(row.player_id), "FA 시장": int(row.fa_year), "결과": "미계약", "다음 시즌 예측 WAR": _num(row.proj_war), "나이": int(row.age),
        "예상 계약": f"{row.term_expected:.0f}년 {_won(row.total_expected)}", "연수 확률": chances,
        "연수별 적정 금액": {f"{n}년": _won(getattr(row, f"fair_{n}y")) for n in range(1, 5)}, "비슷한 과거 계약": row.comparables,
    }
    if pd.notna(row.total_low):
        out["예상 총액 범위(80%)"] = f"{_won(row.total_low)}~{_won(row.total_high)}"
    return out


def fa_contract(player: str, year: int | None = None) -> dict:
    """선수의 FA 계약 판정과 계약 첫해(다음 시즌) 예측 WAR을 찾는다. 계약이 오버페이인지, 적정 금액과 구간·시장 예상가가 얼마인지, FA 선수의 다음 시즌 예측 WAR이나 미계약 선수의 예상 계약이 얼마인지 물을 때 쓴다.

    player: 선수 이름(예: 양의지). year: FA 시장 연도(예: 2027은 2026 시즌 뒤 열린 시장). 비우면 그 선수의 모든 FA 계약.
    """
    verdicts, features = _table("fa_verdicts"), _table("fa_features")
    unsigned = _table("fa_unsigned").merge(features[["fa_year", "player_id", "total"]], on=["fa_year", "player_id"])
    unsigned = unsigned[unsigned.total.isna()]  # 그 뒤 계약한 선수는 판정 표에 있다
    judged, waiting, known = _find(verdicts, player), _find(unsigned, player), _find(features, player)
    if year:
        judged, waiting, known = judged[judged.fa_year == year], waiting[waiting.fa_year == year], known[known.fa_year == year]
    found = [_judged(row) for row in judged.itertuples()] + [_waiting(row) for row in waiting.itertuples()]
    listed = set(zip(judged.fa_year, judged.player_id)) | set(zip(waiting.fa_year, waiting.player_id))
    for row in known.itertuples():
        if (row.fa_year, row.player_id) not in listed:  # 계약은 있지만 판정을 못 낸 경우
            reason = "학습할 앞선 계약이 부족한 시장" if pd.notna(row.proj_war) else "선수 기록이 없어 예측 WAR을 구하지 못함"
            entry = {"선수": _name(row.player_id), "FA 시장": int(row.fa_year), "결과": row.result, "판정": f"없음({reason})"}
            if pd.notna(row.total):
                entry["계약"] = _contract(row)
            found.append(entry)
    if not found:
        return {"결과": f"'{player}'의 FA 계약을 찾지 못했다. 2011~{int(features.fa_year.max())} FA 시장에 나온 선수만 있다."}
    found.sort(key=lambda entry: -entry["FA 시장"])
    return {"출처": "YAIO FA 계약 판정", "계약": found, "설명": "판정은 실제 총액이 적정 구간 어디에 있는지로 정한다. 50% 구간 안은 적정, 80% 구간 밖은 오버페이 또는 염가다."}


def fa_market(year: int | None = None) -> dict:
    """한 해 FA 시장 전체를 본다. 그 해 계약 목록과 판정, 시장 거품 지수, 미계약 선수, 연도별 거품 지수 추이를 물을 때 쓴다.

    year: FA 시장 연도. 비우면 가장 최근 시장.
    """
    report, verdicts, features = _table("fa_report"), _table("fa_verdicts"), _table("fa_features")
    year = int(year or features.fa_year.max())
    rows, judged = features[features.fa_year == year], verdicts[verdicts.fa_year == year]
    if rows.empty:
        return {"결과": f"{year} FA 시장 자료가 없다. 2011~{int(features.fa_year.max())} 시장만 있다."}
    out = {"출처": "YAIO FA 시장 분석", "FA 시장": year, "FA 선수 수": len(rows), "계약한 선수": int(rows.total.notna().sum()), "미계약 선수": int(rows.total.isna().sum())}
    scored = report[report.fa_year == year]
    if len(scored):
        score = scored.iloc[0]
        out |= {
            "거품 지수(거품도 중앙값)": _pct(score.bubble_index, signed=True), "예측 WAR 1당 단가": _won(score.price_per_war),
            "판정 분포": judged.verdict.value_counts().to_dict(),
            "계약": [{"선수": _name(row.player_id), "계약": _contract(row), "적정 금액": _won(row.fair_linear),
                    "거품도": _pct(row.overpay, signed=True), "판정": row.verdict} for row in judged.sort_values("overpay", ascending=False).itertuples()],
        }
    else:
        out["판정"] = "이 시장은 학습할 앞선 계약이 부족해 판정이 없다(판정은 2015 시장부터)"
    waiting = _table("fa_unsigned")
    waiting = waiting[(waiting.fa_year == year) & waiting.player_id.isin(rows[rows.total.isna()].player_id)]
    if len(waiting):
        out["미계약 선수의 예상 계약"] = [{"선수": _name(row.player_id), "예상 계약": f"{row.term_expected:.0f}년 {_won(row.total_expected)}"}
                               for row in waiting.sort_values("total_expected", ascending=False).itertuples()]
    out["연도별 거품 지수"] = {int(row.fa_year): _pct(row.bubble_index, signed=True) for row in report.itertuples()}
    out["설명"] = "거품 지수가 0보다 크면 그 시장이 앞선 시장들의 시세보다 비쌌다는 뜻이다."
    return out


def standings(team: str | None = None) -> dict:
    """다음 시즌 순위 예측을 본다. 구단의 예상 승수, 평균 순위, 1위 확률, 포스트시즌 확률, FA 이동을 반영한 값을 물을 때 쓴다.

    team: 구단 이름(예: 두산, KIA). 비우면 열 구단 모두.
    """
    forecast = _table("standings_forecast").sort_values("mean_wins_fa", ascending=False).reset_index(drop=True)
    rows = [{
        "FA 반영 예상 순위": rank, "구단": row.team, "FA 반영 예상 승수": _num(row.mean_wins_fa), "FA 반영 포스트시즌 확률": _pct(row.p_postseason_fa),
        "FA 반영 전 예상 승수": _num(row.mean_wins), "FA 반영 전 포스트시즌 확률": _pct(row.p_postseason), "1위 확률(FA 반영 전)": _pct(row.p_first),
        "FA 이동으로 얻은 예측 WAR": f"{row.fa_net_war:+.1f}",
    } for rank, row in enumerate(forecast.itertuples(), 1)]
    if team:
        name = TEAM_ALIASES.get(team.strip(), team.strip()).upper()
        rows = [row for row in rows if row["구단"].upper() == name]
        if not rows:
            return {"결과": f"'{team}' 구단을 찾지 못했다. 구단: {', '.join(forecast.team)}"}
    return {"출처": "YAIO 순위 예측", "시즌": int(forecast.season.iloc[0]), "구단": rows,
            "설명": "직전 시즌 득실점으로 구한 기대 승률에서 출발해 시즌을 1만 번 돌린 결과다. 144경기 기준이고, 구단을 옮긴 FA의 예측 WAR만 반영한다."}


def _weighted(table: pd.DataFrame, column: str, weight: str) -> float:
    rows = table.dropna(subset=[column])
    return (rows[column] * rows[weight]).sum() / rows[weight].sum()


def model_scorecard() -> dict:
    """모델을 믿어도 되는지 본다. 과거 시즌으로 검증한 오차와 단순 기준선과의 비교(FA 적정가, 가치 지표, 성적 예측, 순위 예측, 보상선수 예측, 행선지 예측, 루머 등급 분류, 루머 트래커 지수, 기록류 문서 검색, 선수·유니폼 시각 인식), 그리고 판정 사후 검증(오버페이·적정·염가 등 판정별 계약 기간에 실제로 WAR 1당 치른 금액)을 물을 때 쓴다."""
    fa, projection, ranks = _table("fa_report"), _table("projection_report"), _table("standings_report")
    realized = _table("fa_realized")
    span = f"{int(fa.fa_year.min())}~{int(fa.fa_year.max())} 시장 {int(fa.contracts.sum())}건"
    out = {
        "출처": "YAIO 모델 성적표",
        "FA 적정가": {
            "검증": f"{span}, 시장마다 그 전 시장의 계약으로만 학습",
            "총액 오차(MAPE)": _pct(_weighted(fa, "mape_linear", "contracts")),
            "기준선(예측 WAR × 고정 단가) 오차": _pct(_weighted(fa, "mape_baseline", "contracts")),
            "시장 예상가 오차": _pct(_weighted(fa, "mape_market", "contracts")),
            "80% 구간 적중률": _pct(_weighted(fa, "in_band", "contracts")), "50% 구간 적중률": _pct(_weighted(fa, "in_inner", "contracts")),
            "계약 연수 적중률": _pct(_weighted(fa, "hit_term", "contracts")),
        },
        "성적 예측(다음 시즌 WAR 평균절대오차)": {
            role: {"모델": _num(_weighted(rows, "mae_marcel", "players"), 2), "기준선(직전 시즌 그대로)": _num(_weighted(rows, "mae_naive", "players"), 2)}
            for role, rows in projection.groupby("role")
        },
        "순위 예측(구단 승률 평균절대오차)": {
            "검증": f"{int(ranks.season.min())}~{int(ranks.season.max())} 시즌",
            "모델": _num(ranks.mae_win_pct.mean(), 3), "기준선(직전 시즌 승률 그대로)": _num(ranks.mae_naive.mean(), 3),
        },
        "판정 사후 검증(계약 기간에 WAR 1당 추정액)": {
            row.verdict: f"{_num(row.cost_per_war, 2)}억" if pd.notna(row.cost_per_war) else "산출 불가"
            for row in realized.itertuples()
        },
        "사후 검증 기준": "확인한 계약 조건 또는 옵션 포함 발표 총액을 연수에 균등 배분한 추정액이다. "
                     "확인된 무출전만 WAR 0으로 포함하며 미수집·계산 불가는 비용과 WAR 모두 보류한다.",
    }
    if "pending" in realized:
        out["사후 검증 표본"] = {"평가 시즌": int(realized.seasons.sum()), "그중 무출전": int(realized.absent.sum()),
                            "보류 시즌": int(realized.pending.sum())}
    if (DIR / "war_reference_report.csv").exists():
        out["가치 지표(자체 WAR 근사치와 공개된 WAR의 순위 상관, 1에 가까울수록 같은 순서)"] = {
            row.kind: {"검증": f"{row.seasons} 시즌 {row['sample']} {int(row.rows)}건", "순위 상관": _num(row.spearman, 2), "평균 차이(자체 − 공개)": _num(row.mean_diff, 2)}
            for _, row in _table("war_reference_report").query("sample != '전체'").iterrows()
        }
    if (DIR / "compensation_report.csv").exists():
        out["보상선수 예측(실제 지명 선수가 상위 후보에 든 비율)"] = {
            row.method: {"사건 수": int(row.events), "상위 5명": _pct(row.top5), "상위 10명": _pct(row.top10)}
            for row in _table("compensation_report").itertuples()
        }
    if (DIR / "destination_report.csv").exists():
        report = _table("destination_report")
        out["행선지 예측"] = {
            "검증": f"FA 계약 {int(report.contracts.iloc[0])}건, 그 가운데 이적 {int(report.moved.iloc[0])}건",
            **{row.method: {"남을 확률 Brier 점수(작을수록 좋음)": _num(row.stay_brier, 3), "이적 선수의 행선지 1순위 적중": _pct(row.top1),
                            "상위 3구단 적중": _pct(row.top3)} for row in report.itertuples()},
        }
    if (DIR / "rumor_report.csv").exists():
        from .rumors import METHODS
        report = _table("rumor_report")
        out["루머 신뢰 등급 분류(macro-F1, 1에 가까울수록 좋음)"] = {
            "검증": "5겹은 전체를 다섯으로 나눈 교차 검증, 앞→뒤는 2020~2023 시장 기사로 학습해 2024~2027 시장 기사를 평가한 것, 뒤→앞은 그 반대",
            **{METHODS[method]: {row.split: _num(row.macro_f1, 3) for row in report[report.method == method].itertuples()} for method in METHODS if method in set(report.method)},
        }
    if (DIR / "rumor_index_report.csv").exists():
        from .tracker import PRIOR
        row = _table("rumor_index_report").iloc[0]
        out["루머 트래커 계약 가능성 지수(지수가 가장 높은 구단이 실제 계약한 구단인 비율)"] = {
            "검증": f"계약 전에 나온 기사가 있는 과거 FA {int(row.players)}명(이적 {int(row.moved)}명). 표본이 작아 참고만 한다",
            "지수": _pct(row[f"index_{PRIOR:g}"]), "팀 핏만": _pct(row.fit), "기준선(원 소속구단 잔류)": _pct(row.stay_baseline),
        }
    if (DIR / "records_report.csv").exists():
        report = _table("records_report")
        out["기록류 문서 검색(가이드북·레코드북·연감 30문제, 정답 조각이 상위 후보에 든 비율)"] = {
            row.method: {"1위": _pct(row.top1), "상위 5개": _pct(row.top5), "MRR": _num(row.mrr, 3)}
            for row in report.itertuples()
        }
    if (DIR / "vision_report.csv").exists():
        report = _table("vision_report")
        out["선수·유니폼 시각 인식(10개 구단 5겹 교차 검증)"] = {
            row.label: {"원본 정확도": _pct(row.cv_acc), "변형 정확도": _pct(row.perturbed_acc), "원본 macro-F1": _num(row.cv_f1, 3)}
            for row in report.itertuples()
        }
    return out


def destination(player: str | None = None) -> dict:
    """미계약 FA의 행선지 예측을 본다. 아직 계약하지 않은 FA가 원 소속구단에 남을지, 옮긴다면 어느 구단으로 갈지 물을 때 쓴다.

    player: 미계약 FA 선수 이름(예: 최재훈). 비우면 미계약 선수 전부.
    """
    if not (DIR / "destination_open.csv").exists():
        return {"결과": "행선지 예측 결과가 없다."}
    table = _table("destination_open")
    rows = _find(table, player) if player else table
    if rows.empty:
        waiting = ", ".join(sorted(set(table.player_id.map(_name))))
        return {"결과": f"'{player}'의 행선지 예측이 없다. 아직 계약하지 않은 FA만 예측한다: {waiting or '없음'}"}
    players = [{
        "선수": _name(key[1]), "FA 시장": int(key[0]), "원 소속구단": key[2], "원 소속구단에 남을 확률": _pct(group.p_stay.iloc[0]),
        "옮긴다면 갈 구단(확률순)": [{"순위": int(row.order), "구단": row.team, "확률": _pct(row.prob),
                             "그 포지션이 빈 순서(1이 가장 빔)": int(row.need_rank),
                             **({"경쟁균형세 상한까지 여유(직전 시즌 연봉 기준)": _won(row.room)} if pd.notna(row.room) else {})}
                            for row in group.itertuples()],
    } for key, group in rows.groupby(["fa_year", "player_id", "prev_team"], sort=False)]
    return {"출처": "YAIO 행선지 예측", "선수": players, "설명": "옮긴다면 갈 구단의 확률은 구단을 옮긴다고 할 때의 값이다. 선수 본인의 뜻은 모델이 모른다. "
            "과거 이적에서 실제 행선지가 상위 3구단에 든 비율은 모델 성적표(model_scorecard)에 있다."}


def compensation(player: str | None = None) -> dict:
    """FA 보상선수 예측을 본다. FA가 팀을 옮겼을 때 원 소속구단이 누구를 보상선수로 데려갈지, 후보와 확률을 물을 때 쓴다.

    player: 팀을 옮긴 FA 선수 이름(예: 박동원). 비우면 보상선수가 아직 정해지지 않은 모든 이적.
    """
    if not (DIR / "compensation_open.csv").exists():
        return {"결과": "보상선수 예측 결과가 없다."}
    table = _table("compensation_open")
    rows = _find(table, player) if player else table
    if rows.empty:
        waiting = ", ".join(sorted(set(table.player_id.map(_name))))
        return {"결과": f"'{player}'의 보상선수 예측이 없다. 보상선수가 정해지지 않은 이적만 예측한다: {waiting or '없음'}"}
    cases = [{
        "FA 선수": _name(key[1]), "FA 시장": int(key[0]), "이적": f"{key[2]} → {key[3]}", "보호선수 수": int(group.protected.iloc[0]),
        "후보(확률순)": [{"순위": int(row.order), "선수": _name(row.candidate), "확률": f"{row.prob:.1%}", "나이": int(row.age),
                     "포지션": "투수" if row.pitcher else "야수", "다음 시즌 예측 WAR": _num(row.proj_war)} for row in group.itertuples()],
    } for key, group in rows.groupby(["fa_year", "player_id", "prev_team", "new_team"])]
    return {"출처": "YAIO 보상선수 예측", "사건": cases, "설명": "영입 구단에서 직전 시즌 1군에 나온 선수만 후보다. 실제 보호 명단은 공개되지 않아 확률로만 예측한다. "
            "과거 사건에서 실제 지명 선수가 상위 후보에 든 비율은 모델 성적표(model_scorecard)에 있다."}


def player_value(player: str) -> dict:
    """선수의 지나간 시즌별 실제 기록 가치를 본다. 과거 연도별 WAR, wOBA(타자), FIP(투수)를 물을 때 쓴다(다음 시즌 예측 WAR은 fa_contract에 있다). FA 시장에 나온 적이 있는 선수만 있다.

    player: 선수 이름.
    """
    batters, pitchers = _find(_table("batter_values"), player), _find(_table("pitcher_values"), player)
    seasons = [{"시즌": int(row.season), "구단": row.team, "구분": "타자", "타석": int(row.pa), "wOBA": _num(row.woba, 3), "WAR": _num(row.war)}
               for row in batters.dropna(subset=["war"]).itertuples()]
    seasons += [{"시즌": int(row.season), "구단": row.team, "구분": "투수", "이닝": _num(row.ip), "FIP": _num(row.fip, 2), "WAR": _num(row.war)}
                for row in pitchers.dropna(subset=["war"]).itertuples()]
    if not seasons:
        return {"결과": f"'{player}'의 기록을 찾지 못했다. FA 시장에 나온 적이 있는 선수만 있다."}
    seasons.sort(key=lambda row: row["시즌"])
    names = sorted({_name(pid) for pid in [*batters.player_id, *pitchers.player_id]})
    return {"출처": "YAIO 선수 가치(타자 oWAR · 투수 WAR)", "선수": ", ".join(names), "시즌별 가치": seasons,
            "설명": "타자는 개인 수비 기록을 빼고 포지션 보정(수비 이닝·DH 선발 기준 리그 영점 조정, 자료가 없으면 주 포지션·타석 비례)을 반영한 공격 WAR(oWAR)이고, 투수는 선발(70:30)·구원(80:20) 차등 FIP·실점 혼합과 세이브·홀드 레버리지를 반영한 자체 WAR이다."}


def search_rules(query: str) -> dict:
    """KBO 야구규약, 리그규정, 공식 야구규칙에서 조문을 찾는다. 제도와 규칙(FA 자격과 보상, 경쟁균형세, 외국인선수, 경기 규칙 등)을 물을 때 쓴다.

    query: 찾을 내용. 은어나 별명은 규정집에 쓰일 공식 용어로 바꿔 한 문장으로 적는다(예: 용병 → 외국인선수).
    """
    global _rules
    if _rules is None:
        from .rules_chat import Rules  # 임베딩 모델을 불러오는 데 30초쯤 걸려 처음 쓸 때만 불러온다
        _rules = Rules()
    return {"조문": [{"이름": f"{chunk.id} [{chunk.title}]", "쪽": chunk.page, "본문": chunk.text} for chunk in _rules.search(query)],
            "설명": "2026년판 규정이다. KBO 리그규정과 거기 딸린 규정(피치클락, ABS 등)이 야구규칙과 다르면 리그규정을 따른다."}


def rumor_grade(title: str) -> dict:
    """FA 기사 제목의 신뢰 등급을 매긴다. 어떤 기사 제목이 공식 발표인지, 당사자발 보도인지, 기자의 관측인지, 단순 언급인지 물을 때 쓴다.

    title: 기사 제목. 여러 개면 줄을 바꿔 적는다. 열 개까지 본다.
    """
    from . import rumors  # 분류 모델은 처음 부를 때 불러온다
    return rumors.grade([line for line in title.splitlines() if line.strip()][:10])  # 요청 하나가 서버를 오래 붙잡지 못하게 한다


def rumor_tracker(player: str | None = None) -> dict:
    """미계약 FA의 루머 트래커를 본다. 어떤 선수에 대해 어떤 기사가 나왔는지, 기사와 팀 핏을 합친 구단별 계약 가능성 지수가 얼마인지 물을 때 쓴다.

    player: 미계약 FA 선수 이름(예: 최재훈). 비우면 미계약 선수 전부의 지수만 본다. 이름을 주면 최근 기사 목록도 준다.
    """
    if not (DIR / "rumor_tracker.csv").exists():
        return {"결과": "루머 트래커 결과가 없다. 모아 둔 기사가 없거나 미계약 FA가 없다."}
    board, articles = _table("rumor_tracker"), _table("rumor_articles")
    rows = _find(board, player) if player else board
    if rows.empty:
        waiting = ", ".join(sorted(set(board.player_id.map(_name))))
        return {"결과": f"'{player}'의 루머 트래커가 없다. 아직 계약하지 않은 FA만 본다: {waiting}"}
    from .rumors import NAMES
    players = []
    for (player_id, prev_team), group in rows.groupby(["player_id", "prev_team"], sort=False):
        mine = articles[articles.player == _name(player_id)]
        entry = {"선수": _name(player_id), "원 소속구단": prev_team, "기사 수": len(mine),
                 "등급별 기사 수": {NAMES[label]: int(count) for label, count in mine.label.value_counts().items()},
                 "계약 가능성 지수(높은 순)": [{"구단": row.team, "지수": _pct(row.index_), "팀 핏": _pct(row.fit), "루머 점수": _num(row.score, 2)}
                                     for row in group.rename(columns={"index": "index_"}).nlargest(3, "index_").itertuples()]}
        if player:
            entry["최근 기사"] = [{"날짜": row.date, "등급": NAMES[row.label], "언론사": row.press, "제목": row.title, "링크": row.url}
                              for row in mine.fillna("").head(5).itertuples()]
        players.append(entry)
    return {"출처": "YAIO 루머 트래커", "기준일": str(board.as_of.iloc[0]), "선수": players,
            "설명": "지수는 팀 핏(행선지 예측의 구단별 확률)에 루머 점수를 합친 값이다. 루머 점수는 선수와 구단이 한 제목에 나온 기사를 "
                    "신뢰 등급과 최신성으로 가중해 더한 것이다(공식 발표와 단순 언급은 넣지 않는다). 기사가 없으면 지수는 팀 핏과 같다. "
                    "제목만 보므로 함께 나왔다고 협상 중이라는 뜻은 아니다. 지수가 과거에 얼마나 맞았는지는 모델 성적표(model_scorecard)에 있다."}


def search_records(query: str, team: str | None = None, number: str | None = None) -> dict:
    """KBO 가이드북·레코드북·연감 3권에서 2026 선수단 등번호(배번)·코칭스태프·출신교·프로필, 역대 외국인선수, KBO 역대 통산·최초·최고 기록, 2025 시즌 구단 회고·수상자(MVP·골든글러브·수비상)·과거 연도별 관중 기록을 찾는다. 미래 시즌 관중 수나 미래 우승팀 예측은 없다.

    query: 찾을 내용(예: 통산 최고 탈삼진율, 2025 KBO MVP, 함덕주 출신 고등학교). team: 특정 구단 배번부를 볼 때 구단 이름(선택). number: 등번호 숫자(선택, 예: 27).
    """
    global _records
    if _records is None:
        from .records import Records
        _records = Records()
    found = _records.search(query, team=team, number=number)
    if not found["배번부"] and not found["기록"]:
        return {"결과": "기록류 PDF(가이드북·레코드북·연감)가 data/raw/rules에 없어 검색할 수 없다."}
    return {"출처": "KBO 가이드북·레코드북·연감(2026년판)", **found,
            "설명": "2026년판 가이드북·레코드북·연감에서 찾은 과거 기록과 2026 등록 배번부다. 미래 시즌 관중 수나 미래 우승팀 예측은 제공하지 않는다."}


def press_accuracy(press: str | None = None) -> dict:
    """언론사·매체별 FA 루머 보도 성향(공식 발표·당사자발·기자 관측·단순 언급 기사 비중)과 계약 전 구단 언급 적중률, 신뢰 등급별 행선지 적중률을 본다. 어떤 언론사가 당사자발 보도를 많이 쓰는지, 당사자발 보도와 기자 관측의 실제 행선지 적중률이 얼마나 다른지 물을 때 쓴다.

    press: 언론사 이름(예: 스포츠조선, OSEN). 비우면 집계된 언론사 전체와 신뢰 등급별 적중률을 함께 본다.
    """
    if not (DIR / "press_report.csv").exists():
        return {"결과": "언론사·등급별 루머 적중률 표가 없다. python -m yaio.pipeline을 먼저 실행한다."}
    from .rumors import NAMES
    report = _table("press_report")
    grades = _table("press_grade_report") if (DIR / "press_grade_report.csv").exists() else pd.DataFrame()
    if press:
        wanted = press.strip().lower()
        rows = report[report["press"].astype(str).str.lower().str.contains(wanted, regex=False)]
        if rows.empty:
            known = ", ".join(report["press"].astype(str).tolist())
            return {"결과": f"'{press}' 언론사 집계가 없다(최소 기사 수 기준 이상 매체: {known or '없음'})."}
    else:
        rows = report
    out = {"출처": "YAIO 언론사·등급별 루머 적중률 분석"}
    if len(grades):
        out["신뢰 등급별 계약 전 구단 언급 적중률"] = [{
            "등급": NAMES.get(row.label, row.label),
            "구단 언급 수": int(row.claims),
            "적중 수": int(row.hits),
            "적중률": _pct(row.hit_rate),
            "이적 선수 언급 수": int(row.moved_claims),
            **({"이적 적중률": _pct(row.moved_hit_rate)} if pd.notna(row.moved_hit_rate) else {}),
        } for row in grades.itertuples()]
    out["언론사별 보도 성향과 적중률"] = [{
        "언론사": row.press,
        "전체 기사": int(row.articles),
        "공식 발표": int(row.official),
        "당사자발": int(row.sourced),
        "기자 관측": int(row.speculation),
        "단순 언급": int(row.mention),
        **({"루머 중 당사자발 비중": _pct(row.sourced_share)} if pd.notna(row.sourced_share) else {}),
        **({"계약 전 구단 언급": int(row.claims), "언급 적중률": _pct(row.hit_rate)} if pd.notna(row.claims) and row.claims > 0 else {}),
    } for row in rows.itertuples()]
    if (DIR / "reporter_report.csv").exists() and not press:
        rep = _table("reporter_report")
        if len(rep):
            out["제목 기명 기자·칼럼 적중률"] = [{
                "기자": row.reporter, "구단 언급 수": int(row.claims), "적중 수": int(row.hits), "적중률": _pct(row.hit_rate),
            } for row in rep.itertuples()]
    out["설명"] = ("계약 발표 전 120일 안에 선수와 구단이 한 제목에 함께 나온 당사자발·기자 관측 기사에서 언급 구단이 실제 계약 구단과 일치한 비율이다. "
                 "과거 기사 표본이 작으므로 개별 매체의 우열보다는 당사자발 보도와 기자 관측의 등급별 적중률 차이를 보는 참고치다.")
    return out


TOOLS = [fa_contract, fa_market, standings, model_scorecard, destination, compensation, player_value, search_rules, search_records, rumor_grade, rumor_tracker, press_accuracy]
