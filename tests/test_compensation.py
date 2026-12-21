import numpy as np
import pandas as pd
import pytest

from yaio import compensation as c


def contract(fa_year=2027, grade="A", fa_type="신규", note=""):
    return pd.Series(dict(fa_year=fa_year, fa_grade=grade, fa_type=fa_type, note=note))


@pytest.mark.parametrize("row, birth_year, expected", [
    (contract(2020, grade=None), 1985, 20),  # 등급제 이전은 모두 20명
    (contract(2027, "A"), 1995, 20),
    (contract(2027, "B"), 1995, 25),
    (contract(2027, "C"), 1995, None),
    (contract(2027, "A"), 1990, None),  # 2026년에 만 36세인 신규 FA는 보상금만
    (contract(2027, "B", "재자격", "두 번째 FA"), 1990, 25),
    (contract(2027, "B", "자격유지", "두 번째 FA"), 1990, 25),
    (contract(2027, "C", "재자격", "두 번째 FA"), 1990, None),
    (contract(2027, "B", "재자격", "세 번째 FA"), 1990, None),
])
def test_protected_count_follows_article_172(row, birth_year, expected):
    assert c.protected_count(row, birth_year) == expected


def test_events_read_picks_from_notes():
    contracts = pd.DataFrame([
        dict(fa_year=2025, player_id="갑_19950101", fa_grade="A", fa_type="신규", prev_team="SK", new_team="넥센",
             result="이적", signed_date="2024-11-10", note="보상선수 김하나 + 보상금 8억"),
        dict(fa_year=2025, player_id="을_19950101", fa_grade="B", fa_type="신규", prev_team="LG", new_team="KT",
             result="이적", signed_date="2024-11-11", note="보상선수 박둘은 곧 트레이드"),
        dict(fa_year=2025, player_id="병_19950101", fa_grade="A", fa_type="신규", prev_team="LG", new_team="KT",
             result="이적", signed_date="2024-11-12", note="보상선수 최셋(1999년생)"),
        dict(fa_year=2025, player_id="정_19950101", fa_grade="A", fa_type="신규", prev_team="LG", new_team="NC",
             result="이적", signed_date="2024-11-13", note="보상금 15억 (보상선수 없음)"),
        dict(fa_year=2025, player_id="무_19950101", fa_grade="A", fa_type="신규", prev_team="LG", new_team="NC",
             result="이적", signed_date="2024-11-14", note=""),
        dict(fa_year=2025, player_id="기_19950101", fa_grade="C", fa_type="신규", prev_team="LG", new_team="NC",
             result="이적", signed_date="2024-11-15", note=""),
        dict(fa_year=2025, player_id="경_19950101", fa_grade="A", fa_type="신규", prev_team="LG", new_team="NC",
             result="사인앤트레이드", signed_date="2024-11-16", note=""),
    ])
    players = pd.DataFrame({"player_id": contracts.player_id, "birth_date": "1995-01-01"})
    table = c.events(contracts, players)
    # C 등급과 사인앤트레이드는 보상선수가 없어 빠진다
    assert table.player_id.str[0].tolist() == ["갑", "을", "병", "정", "무"]
    assert table.pick.tolist()[:3] == ["김하나", "박둘", "최셋"] and table.pick.iloc[3:].isna().all()
    assert table.pick_birth_year.iloc[2] == 1999 and table.protected.tolist() == [20, 25, 20, 20, 20]
    assert table.open.tolist() == [False, False, False, False, True]
    assert table.new_team.iloc[0] == "키움" and table.prev_team.iloc[0] == "SSG"


def roster(rows):
    """(이름, 출생연도, 투수 여부, 외국인 여부, 경기 수) 목록으로 선수 표와 투구·타격 기록을 만든다."""
    players = pd.DataFrame([
        dict(player_id=f"{name}_{year}0101", name=name, birth_date=f"{year}-01-01", pitcher=pitcher, foreign=foreign, top_pick=False)
        for name, year, pitcher, foreign, _ in rows
    ])
    games = pd.DataFrame([dict(season=2026, player_id=f"{name}_{year}0101", team="두산", g=g, sv=0, hld=0)
                          for name, year, _, _, g in rows])
    return players, games


def test_candidates_drop_foreign_excluded_and_resolve_namesakes():
    players, games = roster([
        ("가", 2000, True, False, 30), ("나", 1995, True, False, 50), ("나", 2001, False, False, 10),
        ("외", 1995, True, True, 30), ("떠", 1999, False, False, 100),
    ])
    event = pd.Series(dict(fa_year=2027, new_team="두산", protected=1, pick="나", pick_birth_year=2001.0))
    war = pd.Series({"가_20000101": 2.0, "나_19950101": 1.0})
    pool = c.candidates(event, games, games.iloc[:0], players, war, {"떠_19990101"})
    assert pool.player_id.tolist() == ["가_20000101", "나_19950101", "나_20010101"]
    assert pool.chosen.tolist() == [False, False, True]
    assert pool.exposed.tolist() == [False, True, True] and pool.proj_war.tolist() == [2.0, 1.0, 0.0]
    assert pool.age.tolist() == [27, 32, 26] and np.allclose(pool.games, np.log1p([30, 50, 10]))
    # 출생연도 없이 이름만으로는 두 명이 걸리므로 정답에서 뺀다
    event["pick_birth_year"] = np.nan
    pool = c.candidates(event, games, games.iloc[:0], players, war, set())
    assert not pool.chosen.any()


def test_fit_learns_direction_and_probabilities_sum_to_one():
    rng = np.random.default_rng(0)
    rows = []
    for event in range(60):
        x = rng.normal(size=20)
        pick = int(np.argmax(x + rng.normal(size=20)))
        rows += [dict(event=event, good=value, noise=rng.normal(), chosen=i == pick) for i, value in enumerate(x)]
    pools = pd.DataFrame(rows)
    model = c.fit(pools, ["good", "noise"], l2=0.1)
    assert model["weights"][0] > 1 and abs(model["weights"][1]) < 0.5
    prob = c.predict(model, pools)
    assert np.allclose(prob.groupby(pools.event).sum(), 1)
    table = pd.DataFrame({"fa_year": np.arange(60) // 10 + 2020, "found": True, "player_id": "갑_19950101", "new_team": "두산"})
    report = c.summarize(c.backtest(table, pools.assign(rank=1.0, exposed=True, name="가"), ["good", "noise"], 0.1))
    model_row, random_row = report.iloc[0], report.iloc[2]
    assert report.method.tolist() == ["모델", "기준선", "무작위"]
    assert model_row.top5 > random_row.top5 and model_row.log_likelihood > random_row.log_likelihood


def test_read_rosters_converts_netsong_files(tmp_path):
    folder = tmp_path / c.NETSONG
    folder.mkdir()
    common = "Id,URL,Player,Age,Born,Position,BatThrow,HtWt,Career,career_kbo,Draft,draft_kbo,Season,Team"
    (folder / c.BATTING_FILE).write_text(
        f"{common},G,PA,AB,R,H,2B,3B,HR,TB,RBI,SB,CS,BB,HBP,SO,GDP,SF,SH,E,AVG,SLG,OBP\n"
        "1,u,김타자,30,1996-03-04,OF,R/R,x,서울초-서울고,,15 SK 1차,,2020,SK,100,400,350,50,100,20,2,10,154,50,5,2,40,5,80,8,3,2,3,.286,.440,.366\n"
        "2,u,스미스,30,1996-01-01,1B,R/R,x,미국 Texas(대),,26 LG 자유선발,,2026,LG,10,40,35,5,10,2,0,1,15,5,0,0,4,1,8,1,0,0,0,.286,.429,.375\n",
        encoding="utf-8")
    (folder / c.PITCHING_FILE).write_text(
        f"{common},ERA,G,CG,SHO,W,L,SV,HLD,WPCT,TBF,IP,H,HR,BB,HBP,SO,R,ER\n"
        "3,u,타나카,25,2001-01-01,P,R/R,x,일본 시즈오카고,,26 두산 아시아쿼터,,2026,두산,3.00,30,0,0,3,2,0,5,.600,150,36 1/3,30,3,10,1,35,13,12\n"
        "4,u,박투수,22,2004-05-06,P,L/L,x,부산초-부산고,,23 넥센 2라운드 12순위,,2026,넥센,4.50,20,0,0,1,1,0,0,.500,100,22 2/3,25,2,9,0,15,12,11\n"
        # 야수가 크게 진 경기에서 한 번 던진 기록. 이 선수는 투수로 잡히면 안 된다
        "1,u,김타자,30,1996-03-04,P,R/R,x,서울초-서울고,,15 SK 1차,,2020,SK,9.00,1,0,0,0,0,0,0,-,5,1,2,0,1,0,0,1,1\n",
        encoding="utf-8")
    batting, pitching, players = c.read_rosters(tmp_path)
    assert batting.player_id.tolist() == ["김타자_19960304", "스미스_19960101"] and batting.team.iloc[0] == "SSG"
    assert batting.pos.iloc[0] == "CF" and batting.doubles.iloc[0] == 20
    assert pitching.team.tolist() == ["두산", "키움", "SSG"] and pitching.ip.round(3).tolist() == [36.333, 22.667, 1.0]
    info = players.set_index("player_id")
    assert info.foreign.to_dict() == {"김타자_19960304": False, "스미스_19960101": True, "타나카_20010101": True, "박투수_20040506": False}
    assert info.top_pick.to_dict() == {"김타자_19960304": True, "스미스_19960101": False, "타나카_20010101": False, "박투수_20040506": False}
    assert info.pitcher.to_dict() == {"김타자_19960304": False, "스미스_19960101": False, "타나카_20010101": True, "박투수_20040506": True}
