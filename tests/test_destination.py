import numpy as np
import pandas as pd
import pytest

from yaio import compensation, destination as d

TEAMS = ["두산", "LG", "KT"]


def player(name, pitcher=False, year=1995, foreign=False):
    return dict(player_id=f"{name}_{year}0101", name=name, birth_date=f"{year}-01-01", pitcher=pitcher, foreign=foreign, top_pick=False)


@pytest.fixture
def league(monkeypatch):
    """세 구단, 2026 시즌. 포수 FA 갑(두산)이 LG로 옮겼고 을(LG)은 아직 계약하지 않았다."""
    players = pd.DataFrame([
        player("갑", year=1992), player("을", year=1990), player("두포"), player("엘포"), player("케포"), player("외포", foreign=True),
        player("두투", pitcher=True),
    ])
    batting = pd.DataFrame([
        dict(season=2026, player_id="갑_19920101", team="두산", pos="C"), dict(season=2026, player_id="을_19900101", team="LG", pos="C"),
        dict(season=2026, player_id="두포_19950101", team="두산", pos="C"), dict(season=2026, player_id="엘포_19950101", team="LG", pos="C"),
        dict(season=2026, player_id="케포_19950101", team="KT", pos="C"), dict(season=2026, player_id="외포_19950101", team="LG", pos="C"),
    ])
    pitching = pd.DataFrame([dict(season=2026, player_id="두투_19950101", team="두산")])
    war = pd.Series({"갑_19920101": 3.0, "을_19900101": 1.0, "두포_19950101": 2.0, "엘포_19950101": -0.5, "케포_19950101": 1.0, "외포_19950101": 5.0})
    monkeypatch.setattr(d, "batter_values", lambda batting, league: batting)
    monkeypatch.setattr(d, "pitcher_values", lambda pitching, league: pitching)
    monkeypatch.setattr(compensation, "projections", lambda *args: war)
    contracts = pd.DataFrame([
        dict(fa_year=2027, player_id="갑_19920101", prev_team="두산", new_team="LG", result="이적"),
        dict(fa_year=2027, player_id="을_19900101", prev_team="LG", new_team=None, result="미계약"),
        dict(fa_year=2027, player_id="없음_19900101", prev_team="KT", new_team="KT", result="잔류"),  # 선수 기록에 없으면 빠진다
    ])
    team_seasons = pd.DataFrame([dict(season=season, team=team, w=w, l=144 - w) for season in (2025, 2026)
                                 for team, w in zip(TEAMS, (80, 60, 72))])
    return contracts, batting, pitching, players, pd.DataFrame(index=[2025, 2026]), team_seasons


def test_position_groups():
    players = pd.DataFrame([player("외야"), player("지명"), player("투수", pitcher=True), player("기록없음")])
    batting = pd.DataFrame([dict(player_id="외야_19950101", pos="RF"), dict(player_id="지명_19950101", pos="DH"),
                            dict(player_id="투수_19950101", pos="DH")])
    assert d.position_groups(batting, players).tolist() == ["CF", "1B", "P", "1B"]


def test_build_makes_one_row_per_team_and_leaves_out_free_agents(league):
    table, pools = d.build(*league)
    assert table.player_id.tolist() == ["갑_19920101", "을_19900101"]
    assert table.signed.tolist() == [True, False] and table.moved.tolist() == [True, False] and table.group.tolist() == ["C", "C"]
    assert table.age.tolist() == [35, 37] and table.proj_war.tolist() == [3.0, 1.0]
    mine = pools[pools.event == 0].set_index("team")
    assert mine.index.tolist() == ["KT", "LG", "두산"] and mine.chosen.to_dict() == {"KT": False, "LG": True, "두산": False}
    assert mine.home.to_dict() == {"KT": 0, "LG": 0, "두산": 1} and mine.home_age["두산"] == 35 and mine.home_war["두산"] == 3
    # 주전 포수의 예측 WAR: 두산 2.0(FA 갑은 뺀다), LG -0.5(FA 을과 외국인은 뺀다), KT 1.0. 낮을수록 자리가 비었다
    assert mine.need_rank.to_dict() == {"KT": 2, "LG": 1, "두산": 3} and mine.need["LG"] < mine.need["KT"] < mine.need["두산"]
    assert mine.win_pct["LG"] < mine.win_pct["KT"] < mine.win_pct["두산"] and not mine.expansion.any()
    assert abs(mine.need.mean()) < 1e-9 and not pools[pools.event == 1].chosen.any()
    assert mine.room.isna().all() and not mine.cap_room.any()  # 연봉 자료가 없으면 여유는 빈칸, 특성은 0이다


def test_build_turns_payroll_into_cap_room(league):
    payroll = pd.DataFrame([dict(season=2026, team=team, top40_total=total) for team, total in zip(TEAMS, (131.1709, 101.1709, 51.1709))])
    mine = d.build(*league, payroll)[1].query("event == 0").set_index("team")
    assert mine.room.round(4).to_dict() == {"KT": 100, "LG": 50, "두산": 20}  # 2027 상한액 151.1709억에서 뺀 값
    assert mine.cap_room["두산"] < mine.cap_room["LG"] < mine.cap_room["KT"] and abs(mine.cap_room.mean()) < 1e-9


def test_read_payroll_is_empty_without_the_file(tmp_path):
    assert d.read_payroll(tmp_path).empty and d.read_payroll(tmp_path).columns.tolist() == ["season", "team", "top40_total"]


def synthetic(markets=8, per_market=12, teams=6, seed=0):
    """나이가 많을수록 남고, 옮기면 need가 낮은 구단으로 가는 가짜 시장."""
    rng = np.random.default_rng(seed)
    fa_rows, pool_rows = [], []
    for event in range(markets * per_market):
        age = rng.uniform(28, 40)
        need = rng.normal(size=teams)
        score = -1.5 * need + rng.gumbel(size=teams)
        score[0] += 0.4 * (age - 32)
        pick = int(np.argmax(score))
        fa_rows.append(dict(event=event, fa_year=2015 + event // per_market, player_id=f"선수{event}_19900101", prev_team="팀0",
                            new_team=f"팀{pick}", signed=True, moved=pick != 0, group="C", age=age, proj_war=1.0))
        pool_rows += [dict(event=event, team=f"팀{i}", chosen=i == pick, home=float(i == 0), home_age=age * (i == 0), home_war=float(i == 0),
                           need=need[i], win_pct=rng.normal(), expansion=0.0, cap_room=0.0, need_rank=1.0, room=np.nan) for i in range(teams)]
    return pd.DataFrame(fa_rows).set_index("event"), pd.DataFrame(pool_rows)


def test_backtest_beats_baselines_on_synthetic_markets():
    table, pools = synthetic()
    results = d.backtest(table, pools)
    assert len(results) == len(table) and results.p_stay.between(0, 1).all()
    assert results["rank"].notna().equals(results.moved) and (results.teams == 5).all()
    report = d.summarize(results).set_index("method")
    assert report.index.tolist() == ["모델", "기준선"] and report.contracts.iloc[0] == len(table) and report.moved.iloc[0] == table.moved.sum()
    assert report.stay_brier["모델"] < report.stay_brier["기준선"] and report.top1["모델"] > report.top1["기준선"]
    assert report.top3["기준선"] == pytest.approx(0.6) and report.log_likelihood["모델"] > report.log_likelihood["기준선"]
    assert d.summarize(results.iloc[:0]).empty


def test_predict_open_shows_only_the_latest_market():
    table, pools = synthetic()
    table.loc[[0, 95], ["signed", "moved"]] = False  # 0번은 지난 시장의 미계약, 95번은 최근 시장의 미계약
    pools.loc[pools.event.isin([0, 95]), "chosen"] = False
    open_ = d.predict_open(table, pools)
    assert open_.player_id.unique().tolist() == ["선수95_19900101"] and open_.order.tolist() == [1, 2, 3]
    assert open_.prob.is_monotonic_decreasing and open_.prob.sum() < 1 and "팀0" not in set(open_.team)
    assert 0 < open_.p_stay.iloc[0] < 1 and d.predict_open(table[table.signed], pools).empty
    fit = d.fit_open(table, pools)  # 원 소속구단을 포함한 모든 구단의 확률
    assert fit.player_id.unique().tolist() == ["선수95_19900101"] and len(fit) == 6 and fit.prob.sum() == pytest.approx(1)
    assert fit.prob[fit.team == "팀0"].iloc[0] == pytest.approx(open_.p_stay.iloc[0]) and d.fit_open(table[table.signed], pools).empty


def test_fit_stays_finite_when_one_feature_decides_everything():
    # 모든 FA가 원 소속구단에 남으면 home의 가중치가 끝없이 커지려 한다. 걸음을 줄여 가능도가 나빠지지 않게 한다
    pools = pd.DataFrame([dict(event=event, home=float(team == 0), chosen=team == 0) for event in range(30) for team in range(10)])
    model = compensation.fit(pools, ["home"], l2=1.0)
    prob = compensation.predict(model, pools)
    assert np.isfinite(model["weights"]).all() and prob[pools.chosen].min() > 0.9
