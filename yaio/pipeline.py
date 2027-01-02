"""data/raw에서 결과 표까지 한 번에 계산한다. 실행: python -m yaio.pipeline

결과는 data/processed/에 CSV로 저장하고, 한눈에 보는 report.html도 함께 만든다.
원본 기록에서 나온 값이므로 공개 저장소에는 올리지 않는다.
"""

from pathlib import Path

import pandas as pd

from . import compensation, destination, press, tracker
from .crowd import consensus, scorecard
from .data import RAW_DIR, load
from .fa_price import backtest, build_features, price_unsigned, realized_seasons, summarize_realized
from .league import league_constants
from .projection import backtest_projections
from .report import render
from .standings import apply_fa_moves, backtest_baseline, baseline_win_pct, simulate_season
from .validate import ERROR, validate
from .value import batter_values, pitcher_values

OUTPUT_DIR = Path("data/processed")


def run(data_dir=RAW_DIR) -> dict[str, pd.DataFrame]:
    errors = [str(issue) for issue in validate(data_dir) if issue.level == ERROR]
    if errors:
        raise ValueError("입력 검산 실패\n" + "\n".join(errors))
    teams = load("team_seasons", data_dir)
    players = load("players", data_dir)
    league = league_constants(teams)
    batters = batter_values(load("batting_seasons", data_dir), league)
    pitchers = pitcher_values(load("pitching_seasons", data_dir), league)
    features = build_features(load("fa_contracts", data_dir), players, batters, pitchers, league)
    verdicts, report = backtest(features)
    seasons = realized_seasons(verdicts, batters, pitchers, contracts=features, last_season=teams.season.max(),
                               absences=load("fa_absences", data_dir), terms=load("fa_terms", data_dir))
    crowd = consensus(load("crowd_predictions", data_dir))
    results = {
        "league": league.reset_index(),
        "batter_values": batters,
        "pitcher_values": pitchers,
        "fa_features": features,
        "fa_verdicts": verdicts,
        "fa_report": report,
        "fa_realized_seasons": seasons,
        "fa_realized": summarize_realized(seasons),
        "fa_unsigned": price_unsigned(features),
        "fa_crowd": crowd,
        "crowd_report": scorecard(crowd, verdicts),
        "projection_report": backtest_projections(batters, pitchers, players, league),
        "standings_report": backtest_baseline(teams),
    }
    if len(teams):
        next_season = int(teams.season.max()) + 1
        strength = baseline_win_pct(teams, next_season)
        moves = apply_fa_moves(strength, features[features.fa_year == next_season])
        forecast = simulate_season(strength, seed=next_season)
        after = simulate_season(moves.win_pct, seed=next_season)  # 같은 난수로 돌려 FA 이동의 효과만 본다
        previous = teams[teams.season == next_season - 1]
        forecast = forecast.assign(
            fa_net_war=moves.fa_net_war, mean_wins_fa=after.mean_wins, mean_rank_fa=after.mean_rank,
            p_postseason_fa=after.p_postseason,
            from_record=previous[["rs", "ra"]].isna().any(axis=1).to_numpy(),  # 득실점이 없어 실제 승률을 쓴 구단
        )
        results["standings_forecast"] = forecast.rename_axis("team").reset_index().assign(season=next_season)
    # 보상선수 예측과 행선지 예측은 전체 선수 기록(Kaggle 파일)이 있을 때만 한다
    if (Path(data_dir) / compensation.NETSONG / compensation.BATTING_FILE).exists():
        results.update(compensation.run(data_dir))
        results.update(destination.run(data_dir))
        results.update(tracker.run(results["destination_fit"], data_dir))
    results.update(press.run(data_dir, graded_tracked=results.get("rumor_articles")))
    if (Path(data_dir) / "rules" / "2026_가이드북.pdf").exists():
        from . import records
        results["roster_2026"] = records.extract_roster(Path(data_dir) / "rules")
    return results


def saved_evaluations(output_dir=OUTPUT_DIR) -> dict[str, pd.DataFrame]:
    """실험 스크립트가 따로 저장해 둔 평가 표(루머 분류기 비교, 루머 지수 검증, 공개 WAR과의 비교, 기록류 검색, Agent 평가). 있으면 보고서에 싣는다."""
    found = {}
    for name in ("rumor_report", "rumor_index_report", "war_reference_report", "records_report", "vision_report"):
        if (Path(output_dir) / f"{name}.csv").exists():
            found[name] = pd.read_csv(Path(output_dir) / f"{name}.csv")
    runs = [pd.read_csv(path).assign(run=path.stem.removeprefix("agent_eval_")) for path in sorted(Path(output_dir).glob("agent_eval_*.csv"))]
    if runs:
        found["agent_eval"] = pd.concat(runs, ignore_index=True)
    return found


def main():
    results = run()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, table in results.items():
        table.to_csv(OUTPUT_DIR / f"{name}.csv", index=False, encoding="utf-8-sig")
        print(f"{name}: {len(table)}행")
    (OUTPUT_DIR / "report.html").write_text(render({**results, **saved_evaluations()}), encoding="utf-8")
    priced = results["fa_features"].proj_war.notna().sum()
    detail = results["fa_realized_seasons"]
    print(f"사후평가 {detail.war.notna().sum()}시즌, 무출전 확인 {detail.status.eq('무출전 확인').sum()}시즌, "
          f"보류 {detail.war.isna().sum()}시즌 (fa_realized_seasons.csv)")
    print(f"예측 WAR을 구한 FA 계약: {priced}건 / 전체 {len(results['fa_features'])}건")
    if len(results["fa_report"]):
        print(results["fa_report"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
