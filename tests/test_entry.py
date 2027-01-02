import pytest

from conftest import TEAM_LINE, write_csv
from yaio import entry
from yaio.data import load

BATTING = "연도\t팀명\tG\tPA\tAB\tH\t2B\t3B\tHR\tBB\tHBP\tSO\n2025\t가\t130\t560\t480\t144\t25\t1\t20\t60\t10\t70\n2026\t가\t120\t500\t440\t120\t20\t0\t15\t45\t5\t60\n"
PITCHING = "연도\t팀명\tG\tGS\tIP\tH\tHR\tBB\tHBP\tSO\tR\tER\n2026\t가\t28\t28\t180 2/3\t160\t15\t40\t5\t170\t70\t62\n"


def contract(fa_year, name, position="", note=""):
    return dict(fa_year=fa_year, player_id=f"{name}_19900101", position=position, prev_team="가", result="미계약", note=note)


ENTERED = dict(player_id="입력한타자_19900101", team="가", g=120, pa=500, ab=440, h=120, doubles=20, triples=0, hr=15, bb=45)


def write_raw(folder, team_seasons):
    write_csv(folder, "players", [])
    write_csv(folder, "pitching_seasons", [])
    write_csv(folder, "batting_seasons", [dict(ENTERED, season=2026)])
    write_csv(folder, "team_seasons", team_seasons)
    write_csv(folder, "fa_contracts", [
        contract(2027, "포수", "C"),
        contract(2027, "빈칸투수", note="포지션 기사 표기: 투수 (좌완)"),
        contract(2027, "입력한타자", "1B"),
        contract(2026, "포수", "C"),
        contract(2026, "빈칸타자", note="포지션 기사 표기: 외야수"),
    ])


def test_todo_lists_missing_tables_from_the_latest_market(tmp_path):
    write_raw(tmp_path, [
        dict(season=2026, team="가", **TEAM_LINE),
        dict(season=2025, team="가", g=144, w=72, l=70, d=2),  # 승패무만 넣은 시즌
    ])
    tasks = entry.todo(tmp_path)
    assert [task[:3] for task in tasks] == [
        ("team-batting", "2025", ""), ("team-pitching", "2025", ""),
        ("team-batting", "2024", ""), ("team-pitching", "2024", ""), ("team-record", "2024", ""),
        ("team-batting", "2023", ""), ("team-pitching", "2023", ""), ("team-record", "2023", ""),
        ("team-batting", "2022", ""), ("team-pitching", "2022", ""), ("team-record", "2022", ""),
        ("batting", "포수_19900101", "C"), ("pitching", "빈칸투수_19900101", ""),
        ("team-batting", "2021", ""), ("team-pitching", "2021", ""), ("team-record", "2021", ""),
        ("batting", "빈칸타자_19900101", ""),  # 포수는 2027 시장에서 이미 물었다
    ]
    assert tasks[0][3] == "2025 시즌 구단별 타격 합계"
    assert tasks[12][3] == "빈칸투수 (2027 시장, 투수) 시즌별 기록"


def test_todo_asks_for_a_player_whose_last_season_is_missing(tmp_path):
    write_raw(tmp_path, [dict(season=season, team="가", **TEAM_LINE) for season in range(2023, 2027)])
    write_csv(tmp_path, "batting_seasons", [dict(ENTERED, season=2025)])
    assert ("batting", "입력한타자_19900101", "1B") in [task[:3] for task in entry.todo(tmp_path)]


def test_todo_asks_for_a_player_whose_last_season_has_a_blank_cell(tmp_path):
    write_raw(tmp_path, [dict(season=season, team="가", **TEAM_LINE) for season in range(2023, 2027)])
    write_csv(tmp_path, "batting_seasons", [dict(ENTERED, season=2026, bb=None)])
    assert ("batting", "입력한타자_19900101", "1B") in [task[:3] for task in entry.todo(tmp_path)]


def test_todo_asks_again_for_a_partly_filled_team_table(tmp_path):
    partial = dict(TEAM_LINE, sb=None, bb=None, ibb=None)
    write_raw(tmp_path, [dict(season=season, team="가", **(partial if season == 2026 else TEAM_LINE))
                         for season in range(2023, 2027)])
    task = entry.todo(tmp_path)[0]
    assert task == ("team-batting", "2026", "", "2026 시즌 구단별 타격 합계 (남은 컬럼: sb, bb, ibb)")


@pytest.fixture
def session(tmp_path, monkeypatch):
    """구단 합계는 다 있고 선수 기록만 없는 data/raw에서 도우미를 돌린다. 돌려주는 함수에 입력과 클립보드 내용을 차례로 준다."""
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    write_raw(raw, [dict(season=season, team="가", **TEAM_LINE) for season in range(2021, 2027)])
    monkeypatch.chdir(tmp_path)

    def run(answers, clips=()):
        answers, clips, prompts = iter(answers), iter(clips), []
        monkeypatch.setattr("builtins.input", lambda prompt: prompts.append(prompt) or next(answers))
        monkeypatch.setattr(entry, "clipboard", lambda: next(clips))
        entry.main()
        return prompts

    return raw, run


def test_main_stores_each_table_and_refuses_a_repeated_or_empty_clipboard(session, capsys):
    raw, run = session
    prompts = run(["", "", "", "", ""], [BATTING, BATTING, "", PITCHING, BATTING.replace("560", "561")])
    assert prompts[0] == "[1/3] 포수 (2027 시장, 타자) 시즌별 기록 > "
    assert [prompt[:5] for prompt in prompts] == ["[1/3]", "[2/3]", "[2/3]", "[2/3]", "[3/3]"]
    printed = capsys.readouterr().out
    assert "방금 넣은 표와 같다" in printed and "표에서 넣을 줄을 찾지 못했다" in printed

    batting = load("batting_seasons", raw)
    assert sorted(batting.player_id.unique()) == ["빈칸타자_19900101", "입력한타자_19900101", "포수_19900101"]
    assert batting[batting.player_id == "포수_19900101"].pos.tolist() == ["C", "C"]
    assert load("pitching_seasons", raw).player_id.tolist() == ["빈칸투수_19900101"]

    run([])  # 다 넣었으면 더 묻지 않는다
    assert "넣을 기록이 없다." in capsys.readouterr().out


def test_main_skips_and_quits_without_reading_the_clipboard(session):
    raw, run = session
    assert len(run(["s", "q"])) == 2
    assert len(load("batting_seasons", raw)) == 1 and load("pitching_seasons", raw).empty


def test_main_keeps_asking_for_a_team_table_until_its_columns_are_filled(session, capsys):
    raw, run = session
    teams = [dict(season=season, team="가", **TEAM_LINE) for season in range(2021, 2026)]
    pitching_only = {name: TEAM_LINE[name] for name in ["g", "w", "l", "d", "ra", "ip", "p_h", "p_hr", "p_bb", "p_hbp", "p_so", "er"]}
    write_csv(raw, "team_seasons", teams + [dict(season=2026, team="가", **pitching_only)])
    first = "팀명\tG\tPA\tAB\tR\tH\t2B\t3B\tHR\tSAC\tSF\n가\t144\t5585\t4900\t720\t1330\t240\t20\t140\t50\t45\n"
    second = "팀명\tBB\tIBB\tHBP\tSO\tSB\tCS\n가\t520\t20\t70\t1000\t100\t40\n"
    prompts = run(["", "", "q"], [first, second])
    assert [prompt[:5] for prompt in prompts] == ["[1/4]", "[1/4]", "[2/4]"]
    assert "아직 빈 컬럼: sb, cs, bb, ibb, hbp, so." in capsys.readouterr().out
    assert entry.todo(raw)[0][0] == "batting"
