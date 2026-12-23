"""가상 스토브리그 시뮬레이터.

사용자가 FA 선수(미계약 또는 그 해 FA)의 영입 구단·계약 연수·총액을 가정하면 네 가지를 한 번에 계산한다.
1. 적정가·거품도·5단계 판정(yaio/fa_price.py의 앞선 시장 학습 모형 그대로)
2. 외부 영입 시 KBO 규약 제172조에 따른 보상 규정·보상금 액수와, 조건부 로짓(yaio/compensation.py)으로 추정한 유력 보상선수 후보 상위 5명
3. 구단별 경쟁균형세(샐러리캡) 상위 40명 합계 변동과 상한 초과 시 1회 초과 제재금(초과분의 50%, 규약 제186조)
4. 선수 이동과 보상선수 기대 WAR 이동을 반영한 다음 시즌 10개 구단 몬테카를로 순위·예상 승수·포스트시즌 확률 변화(yaio/standings.py)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import compensation as comp
from . import destination as dest
from . import fa_price, standings
from .data import RAW_DIR, load
from .league import league_constants
from .tools import DIR as PROCESSED_DIR, TEAM_ALIASES, _num, _pct, _won

FIRST_PENALTY_RATE = 0.5  # 경쟁균형세 1회 초과 시 초과분의 50% 야구발전기금 납부(규약 제186조)
_MODEL_CACHE: dict[tuple, dict] = {}


def _canon_team(team: str) -> str:
    clean = str(team or "").strip()
    mapped = TEAM_ALIASES.get(clean, clean)
    return comp.FRANCHISE.get(mapped, mapped)


def _price_context(features: pd.DataFrame, verdicts: pd.DataFrame, year: int) -> dict:
    key = (len(features), len(verdicts), year)
    if key not in _MODEL_CACHE:
        usable = fa_price._signed(features)
        train = usable[usable.fa_year < year]
        past = verdicts[verdicts.fa_year < year]
        errors = [fa_price._errors(market) for _, market in past.groupby("fa_year")]
        _MODEL_CACHE[key] = {
            "train": train,
            "coef_fair": fa_price.fit_linear(train),
            "coef_market": fa_price.fit_linear(train, market=True),
            "errors": errors,
        }
    return _MODEL_CACHE[key]


def judge_contract(row: pd.Series, years: int, total: float, ctx: dict) -> dict:
    """가정한 (연수, 총액) 계약을 앞선 시장 모형으로 판정한다."""
    sample = pd.DataFrame([row.to_dict()]).assign(years=float(years), option_years=0.0, term=float(years), total=float(total))
    fair = float(fa_price.predict_linear(ctx["coef_fair"], sample).iloc[0])
    market = float(fa_price.predict_linear(ctx["coef_market"], sample).iloc[0])
    low_m, high_m = fa_price.calibrated_band(ctx["errors"], ctx["coef_fair"], ctx["train"], np.array([fair]), fa_price.BAND)
    in_low_m, in_high_m = fa_price.calibrated_band(ctx["errors"], ctx["coef_fair"], ctx["train"], np.array([fair]), fa_price.INNER_BAND)
    fair_low, fair_high = float(low_m[0] * fair), float(high_m[0] * fair)
    inner_low, inner_high = float(in_low_m[0] * fair), float(in_high_m[0] * fair)
    overpay = total / fair - 1.0
    if total > fair_high:
        verdict = "오버페이"
    elif total < fair_low:
        verdict = "염가"
    elif total > inner_high:
        verdict = "다소 비쌈"
    elif total < inner_low:
        verdict = "다소 쌈"
    else:
        verdict = "적정"
    return {
        "fair": fair,
        "market": market,
        "fair_low": fair_low,
        "fair_high": fair_high,
        "inner_low": inner_low,
        "inner_high": inner_high,
        "overpay": overpay,
        "verdict": verdict,
    }


def compensation_terms(fa_row: pd.Series, new_team: str) -> dict:
    """KBO 규약 제172조에 따른 FA 이적 보상 조건과 보상금(억 원)."""
    prev_team = _canon_team(fa_row.prev_team)
    target = _canon_team(new_team)
    salary = float(fa_row.prev_salary) if pd.notna(fa_row.prev_salary) else fa_price.TYPICAL_SALARY
    if target == prev_team:
        return {"구분": "원 소속 잔류(보상 없음)", "protected": None, "cash_with_pick": 0.0, "cash_only": 0.0}

    birth_year = float(fa_row.fa_year) - float(fa_row.age)
    protected = comp.protected_count(fa_row, birth_year)
    grade = str(fa_row.fa_grade) if pd.notna(fa_row.fa_grade) and str(fa_row.fa_grade).strip() else ""
    if protected is None:
        reason = "C등급" if grade == "C" else "만 35세 이상 신규·3회 이상 FA"
        return {
            "구분": f"{reason} (보상선수 없음 · 직전 연봉 150%)",
            "protected": None,
            "cash_with_pick": 0.0,
            "cash_only": round(salary * 1.5, 2),
        }
    if protected == 20:
        return {
            "구분": "A등급 (보호 20명 외 1명 + 연봉 200%, 또는 연봉 300%)",
            "protected": 20,
            "cash_with_pick": round(salary * 2.0, 2),
            "cash_only": round(salary * 3.0, 2),
        }
    label = f"{grade}등급" if grade == "B" else "재자격 FA"
    return {
        "구분": f"{label} (보호 25명 외 1명 + 연봉 100%, 또는 연봉 200%)",
        "protected": 25,
        "cash_with_pick": round(salary * 1.0, 2),
        "cash_only": round(salary * 2.0, 2),
    }


def _comp_predictor(raw_dir: Path, year: int):
    key = ("comp", str(raw_dir), year)
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    netsong = Path(raw_dir) / comp.NETSONG / comp.BATTING_FILE
    if not netsong.exists():
        _MODEL_CACHE[key] = None
        return None
    league = league_constants(load("team_seasons", raw_dir))
    batting, pitching, players = comp.read_rosters(raw_dir)
    contracts = load("fa_contracts", raw_dir)
    moves = comp.read_moves(raw_dir)
    table, pools = comp.build(contracts, batting, pitching, players, league, moves)
    labeled = pools[pools.event.isin(table.index[table.found])]
    if labeled.empty or not labeled.chosen.any():
        _MODEL_CACHE[key] = None
        return None
    model = comp.fit(labeled)
    bat_val = comp.batter_values(batting, league)
    pit_val = comp.pitcher_values(pitching, league)
    proj_war = comp.projections(bat_val, pit_val, players, league, year)
    excluded = set(contracts[contracts.fa_year == year].player_id)
    _MODEL_CACHE[key] = {
        "model": model, "batting": batting, "pitching": pitching, "players": players,
        "proj_war": proj_war, "excluded": excluded, "moves": moves,
    }
    return _MODEL_CACHE[key]


def predict_comp_candidates(year: int, new_team: str, protected: int, raw_dir: Path = RAW_DIR, top: int = 5) -> tuple[list[dict], float]:
    """외부 FA를 영입한 new_team에서 원 소속구단이 데려갈 유력 보상선수 후보 top명과 기대 유출 WAR."""
    helper = _comp_predictor(raw_dir, year)
    if helper is None:
        return [], 0.0
    left = set(helper["moves"][(helper["moves"].fa_year == year) & (comp.franchise(helper["moves"].team) == new_team)].player_id)
    fake_event = pd.Series({"fa_year": year, "new_team": new_team, "protected": protected, "pick": np.nan, "pick_birth_year": np.nan})
    pool = comp.candidates(fake_event, helper["batting"], helper["pitching"], helper["players"],
                           helper["proj_war"], helper["excluded"] | left)
    if pool.empty:
        return [], 0.0
    pool = pool.assign(event=0)
    probs = comp.predict(helper["model"], pool)
    pool = pool.assign(prob=probs).sort_values("prob", ascending=False).reset_index(drop=True)
    expected_war_loss = float((pool["prob"] * pool["proj_war"].clip(lower=0)).sum())
    picks = [
        {"순위": idx + 1, "선수": row.name, "나이": int(row.age), "포지션": "투수" if row.pitcher else "야수",
         "예측 WAR": _num(row.proj_war, 2), "확률": f"{row.prob:.1%}"}
        for idx, row in enumerate(pool.head(top).itertuples())
    ]
    return picks, expected_war_loss


def options(processed_dir: Path = PROCESSED_DIR, raw_dir: Path = RAW_DIR) -> dict:
    """웹 화면에서 선택할 최신 시장 FA 선수 목록과 구단 목록, 경쟁균형세 기준액을 돌려준다."""
    features = pd.read_csv(Path(processed_dir) / "fa_features.csv", encoding="utf-8-sig")
    unsigned = pd.read_csv(Path(processed_dir) / "fa_unsigned.csv", encoding="utf-8-sig")
    forecast = pd.read_csv(Path(processed_dir) / "standings_forecast.csv", encoding="utf-8-sig")
    year = int(features.fa_year.max())
    market = features[features.fa_year == year].copy()
    u_map = unsigned[unsigned.fa_year == year].set_index("player_id") if len(unsigned) else pd.DataFrame()
    teams = sorted(forecast.team.unique().tolist())

    players = []
    for row in market.sort_values(["total", "proj_war"], ascending=[True, False], na_position="first").itertuples():
        name = row.player_id.split("_")[0]
        signed = pd.notna(row.total)
        rec_years = int(row.term) if signed else int(u_map.loc[row.player_id, "term_expected"]) if row.player_id in u_map.index else 2
        rec_total = float(row.total) if signed else round(float(u_map.loc[row.player_id, "total_expected"]), 1) if row.player_id in u_map.index else 10.0
        players.append({
            "player_id": row.player_id,
            "선수": name,
            "원 소속구단": _canon_team(row.prev_team),
            "상태": row.result,
            "현재 구단": _canon_team(row.new_team) if signed and pd.notna(row.new_team) else "",
            "등급": str(row.fa_grade) if pd.notna(row.fa_grade) else "",
            "구분": str(row.fa_type) if pd.notna(row.fa_type) else "",
            "포지션": str(row.position) if pd.notna(row.position) else ("투수" if row.pitcher else "야수"),
            "나이": int(row.age) if pd.notna(row.age) else 30,
            "예측 WAR": round(float(row.proj_war), 2) if pd.notna(row.proj_war) else 0.0,
            "기본 연수": rec_years,
            "기본 총액": rec_total,
        })
    cap = dest.CAP.get(year, 151.1709)
    return {"FA 시장": year, "구단": teams, "경쟁균형세 상한": _won(cap), "선수": players}


def simulate(moves: list[dict], n_sims: int = 10_000, processed_dir: Path = PROCESSED_DIR, raw_dir: Path = RAW_DIR) -> dict:
    """가상 FA 계약 목록(moves)을 적용해 계약 판정, 보상선수, 샐러리캡, 순위 변화를 돌려준다."""
    if not moves:
        raise ValueError("시뮬레이션할 FA 계약을 하나 이상 넣어야 한다.")
    features = pd.read_csv(Path(processed_dir) / "fa_features.csv", encoding="utf-8-sig")
    verdicts = pd.read_csv(Path(processed_dir) / "fa_verdicts.csv", encoding="utf-8-sig")
    team_seasons = load("team_seasons", raw_dir)
    year = int(features.fa_year.max())
    ctx = _price_context(features, verdicts, year)

    base_strength = standings.baseline_win_pct(team_seasons, year)
    teams = list(base_strength.index)
    current_market = features[features.fa_year == year].copy()
    current_market["prev_team"] = current_market.prev_team.map(_canon_team)
    current_market["new_team"] = current_market.new_team.map(lambda x: _canon_team(x) if pd.notna(x) else np.nan)
    sim_market = current_market.copy()

    deals, comp_war_delta = [], pd.Series(0.0, index=teams)
    cap_delta = pd.Series(0.0, index=teams)

    for item in moves[:22]:
        query_name = str(item.get("player", "")).strip()
        target_team = _canon_team(item.get("new_team", ""))
        years = int(item.get("years", 0))
        total = float(item.get("total", 0.0))
        if target_team not in teams:
            raise ValueError(f"알 수 없는 구단이다: {item.get('new_team')}")
        if not (1 <= years <= 10) or not (0.5 <= total <= 600):
            raise ValueError("계약 연수는 1~10년, 총액은 0.5~600억 원 사이여야 한다.")

        exact = sim_market[sim_market.player_id == query_name]
        if exact.empty:
            exact = sim_market[sim_market.player_id.str.split("_").str[0] == query_name]
        if exact.empty:
            raise ValueError(f"{year} FA 시장에서 '{query_name}' 선수를 찾지 못했다.")
        idx = exact.index[0]
        orig_row = current_market.loc[idx]
        judged = judge_contract(orig_row, years, total, ctx)
        comp_info = compensation_terms(orig_row, target_team)

        picks, exp_loss_war = ([], 0.0)
        if comp_info["protected"] is not None:
            picks, exp_loss_war = predict_comp_candidates(year, target_team, comp_info["protected"], raw_dir=raw_dir)
            # 이미 실제 계약과 같은 구단으로의 이적이 아니거나 미계약 선수의 새 이적일 때 보상선수 기대 WAR을 반영
            was_same_move = (orig_row.result == "이적" and orig_row.new_team == target_team)
            if not was_same_move:
                comp_war_delta[target_team] -= exp_loss_war
                if orig_row.prev_team in comp_war_delta.index:
                    comp_war_delta[orig_row.prev_team] += exp_loss_war

        # 경쟁균형세 변동: 새 계약 연평균(total / years) 반영, 직전 소속구단에서 빠져나간 직전 연봉 차감
        aav = total / years
        prev_sal = float(orig_row.prev_salary) if pd.notna(orig_row.prev_salary) else 0.0
        if pd.notna(orig_row.total) and pd.notna(orig_row.new_team) and orig_row.new_team in cap_delta.index:
            old_aav = float(orig_row.total) / float(orig_row.term)
            cap_delta[orig_row.new_team] -= old_aav
            if orig_row.new_team == orig_row.prev_team:
                cap_delta[orig_row.prev_team] += prev_sal
        if target_team == orig_row.prev_team:
            cap_delta[target_team] += (aav - prev_sal)
        else:
            cap_delta[target_team] += aav
            if orig_row.prev_team in cap_delta.index and pd.isna(orig_row.total):
                cap_delta[orig_row.prev_team] -= prev_sal

        sim_market.loc[idx, "new_team"] = target_team
        sim_market.loc[idx, "result"] = "잔류" if target_team == orig_row.prev_team else "이적"
        sim_market.loc[idx, "years"] = float(years)
        sim_market.loc[idx, "option_years"] = 0.0
        sim_market.loc[idx, "term"] = float(years)
        sim_market.loc[idx, "total"] = float(total)

        deals.append({
            "선수": orig_row.player_id.split("_")[0],
            "이동": f"{orig_row.prev_team} → {target_team}" if target_team != orig_row.prev_team else f"{target_team} 잔류",
            "가정 계약": f"{years}년 {_won(total)} (연평균 {_won(aav)})",
            "판정": judged["verdict"],
            "적정 금액": _won(judged["fair"]),
            "적정 구간(80%)": f"{_won(judged['fair_low'])}~{_won(judged['fair_high'])}",
            "시장 예상가": _won(judged["market"]),
            "거품도": _pct(judged["overpay"], signed=True),
            "다음 시즌 예측 WAR": _num(orig_row.proj_war),
            "보상 규정": comp_info["구분"],
            "보상금": (_won(comp_info["cash_only"]) if comp_info["protected"] is None and comp_info["cash_only"] > 0
                     else f"선수 지명 시 {_won(comp_info['cash_with_pick'])} / 금전만 {_won(comp_info['cash_only'])}"
                     if comp_info["protected"] is not None else "없음"),
            "유력 보상선수 후보": picks,
        })

    before_moves = standings.apply_fa_moves(base_strength, current_market)
    after_moves = standings.apply_fa_moves(base_strength, sim_market)
    after_win_pct = (after_moves.win_pct + comp_war_delta / 144.0).clip(0.05, 0.95)

    sim_before = standings.simulate_season(before_moves.win_pct, n_sims=n_sims, seed=year)
    sim_after = standings.simulate_season(after_win_pct, n_sims=n_sims, seed=year)

    standings_table = []
    combined = sim_after.assign(
        before_wins=sim_before.mean_wins,
        before_ps=sim_before.p_postseason,
        before_first=sim_before.p_first,
        net_war=after_moves.fa_net_war + comp_war_delta,
        delta_wins=sim_after.mean_wins - sim_before.mean_wins,
    ).sort_values("mean_wins", ascending=False)
    before_ranks = sim_before.mean_wins.rank(ascending=False, method="min").astype(int)
    for rank_after, row in enumerate(combined.itertuples(), 1):
        team = row.Index
        standings_table.append({
            "예상 순위": f"{before_ranks[team]}위 → {rank_after}위",
            "구단": team,
            "예상 승수": f"{_num(row.before_wins)} → {_num(row.mean_wins)} ({row.delta_wins:+.1f}승)",
            "포스트시즌 확률": f"{_pct(row.before_ps)} → {_pct(row.p_postseason)}",
            "1위 확률": f"{_pct(row.before_first)} → {_pct(row.p_first)}",
            "FA·보상 순증 WAR": f"{row.net_war:+.1f}",
        })

    payroll = dest.read_payroll(raw_dir)
    cap_limit = dest.CAP.get(year)
    cap_rows = []
    if not payroll.empty and cap_limit is not None:
        latest_pay = payroll[payroll.season == year - 1].copy()
        latest_pay["team"] = comp.franchise(latest_pay.team)
        spent_map = latest_pay.set_index("team").top40_total.to_dict()
        touched = {d["이동"].split(" → ")[-1].replace(" 잔류", "") for d in deals} | {
            t for t, v in cap_delta.items() if abs(v) > 1e-6
        }
        for team in sorted(touched):
            if team not in spent_map:
                continue
            before_spent = float(spent_map[team])
            after_spent = before_spent + float(cap_delta.get(team, 0.0))
            room = cap_limit - after_spent
            over = max(0.0, -room)
            cap_rows.append({
                "구단": team,
                "직전 상위 40명 합계": _won(before_spent),
                "시뮬레이션 후 추정 합계": _won(after_spent),
                "상한까지 여유": ("+" if room >= 0 else "-") + _won(abs(room)),
                "1회 초과 제재금(50%)": _won(over * FIRST_PENALTY_RATE) if over > 0 else "초과 없음",
            })

    return {
        "출처": "YAIO 가상 스토브리그 시뮬레이터",
        "FA 시장": year,
        "계약 평가": deals,
        "경쟁균형세 영향": cap_rows,
        "순위 변화": standings_table,
        "설명": "현재 시장 상태에서 가정한 계약을 덮어쓰고 같은 난수 시드로 1만 번 다시 시뮬레이션한 결과다. "
                "경쟁균형세 추정치는 직전 시즌 상위 40명 합계에 가정 계약의 연평균(총액 ÷ 연수) 변동을 단순 가감한 어림값이다.",
    }
