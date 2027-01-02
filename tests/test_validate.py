from pathlib import Path

from conftest import TEAM_LINE, write_csv
from yaio.data import COLUMNS
from yaio.validate import CHECK, ERROR, validate

PLAYER = dict(player_id="홍길동_19900101", name="홍길동", birth_date="1990-01-01")
CONTRACT = dict(
    fa_year=2027, player_id="홍길동_19900101", fa_grade="A", fa_type="신규", position="CF", prev_team="가",
    new_team="나", result="이적", signed_date="2026-12-01", years=4, option_years=0, total=50,
    signing_bonus=20, salary=24, incentive=6,
)
BATTING = dict(
    season=2026, player_id="홍길동_19900101", team="가", pos="CF", g=140, pa=600, ab=520, r=90, h=160,
    doubles=30, triples=3, hr=20, rbi=80, sb=15, cs=5, bb=60, ibb=3, hbp=8, so=90, gdp=10, sh=5, sf=7,
)
PITCHING = dict(
    season=2026, player_id="홍길동_19900101", team="가", g=30, gs=30, w=12, l=8, sv=0, hld=0, ip="180 1/3",
    tbf=750, h=170, hr=15, bb=50, ibb=2, hbp=6, so=150, r=75, er=70,
)
TEAMS = [dict(season=2026, team=f"구단{i}", **TEAM_LINE) for i in range(10)]
for team in TEAMS:  # 승패 합이 맞도록 무승부 없는 5할로 둔다
    team.update(w=72, l=72, d=0)


def write_all(folder, **overrides):
    """정상 값으로 다섯 파일을 쓴다. overrides로 표 하나의 줄 목록을 바꾼다."""
    tables = dict(players=[PLAYER], fa_contracts=[CONTRACT], batting_seasons=[BATTING],
                  pitching_seasons=[PITCHING], team_seasons=TEAMS)
    tables.update(overrides)
    for name, rows in tables.items():
        write_csv(folder, name, rows)


def messages(folder, level=ERROR):
    return [issue.message for issue in validate(folder) if issue.level == level]


def test_valid_files_have_no_issues(tmp_path):
    write_all(tmp_path)
    assert validate(tmp_path) == []


def test_header_only_templates_pass():
    assert validate(Path(__file__).parent.parent / "data" / "templates") == []


def test_missing_file_and_wrong_header(tmp_path):
    write_all(tmp_path)
    (tmp_path / "players.csv").unlink()
    (tmp_path / "team_seasons.csv").write_text("season,team\n", encoding="utf-8")
    issues = {(issue.table, issue.message) for issue in validate(tmp_path)}
    assert ("players", "파일이 없다") in issues
    assert ("team_seasons", "헤더가 템플릿과 다르다") in issues


def test_player_id_must_match_name_and_birth_date(tmp_path):
    write_all(tmp_path, players=[PLAYER | dict(birth_date="1990-01-02")])
    assert any("이름_생년월일" in message for message in messages(tmp_path))


def test_format_errors(tmp_path):
    write_all(tmp_path, fa_contracts=[CONTRACT | dict(fa_grade="D", signed_date="2026/12/01", years="사", result="")])
    found = messages(tmp_path)
    assert any(message.startswith("fa_grade: 허용되지 않는 값") for message in found)
    assert any(message.startswith("signed_date: YYYY-MM-DD") for message in found)
    assert any(message.startswith("years: 0 이상의 숫자") for message in found)
    assert "result: 값이 비어 있다" in found


def test_contract_amounts_and_result(tmp_path):
    write_all(tmp_path, fa_contracts=[
        CONTRACT | dict(total=51),
        CONTRACT | dict(fa_year=2026, result="미계약"),
        CONTRACT | dict(fa_year=2025, new_team="가"),
    ])
    found = messages(tmp_path)
    assert "계약금 + 연봉 + 옵션이 총액과 다르다" in found
    assert "미계약인데 new_team이 있다" in found
    assert "이적인데 구단이 같다" in found


def test_unknown_and_duplicate_player(tmp_path):
    other = BATTING | dict(player_id="김철수_19950505")
    write_all(tmp_path, batting_seasons=[BATTING, BATTING, other])
    found = messages(tmp_path)
    assert any(message.startswith("players.csv에 없는 player_id") for message in found)
    assert any("같은 값이 여러 줄" in message for message in found)


def test_batting_and_pitching_arithmetic(tmp_path):
    write_all(
        tmp_path,
        batting_seasons=[BATTING | dict(pa=590), BATTING | dict(season=2025, h=40), BATTING | dict(season=2024, pa=610),
                         BATTING | dict(season=2023, h=BATTING["ab"] + 1)],
        pitching_seasons=[PITCHING | dict(er=80), PITCHING | dict(season=2025, ip="180.5")],
    )
    errors, checks = messages(tmp_path), messages(tmp_path, CHECK)
    assert "pa가 ab + bb + hbp + sh + sf보다 작다" in errors
    assert "h가 doubles + triples + hr보다 작다" in errors
    assert "h가 ab보다 크다" in errors
    assert "er이 r보다 크다" in errors
    assert any(message.startswith("ip: 이닝 표기가 아니다") for message in errors)
    assert "타석 차이 확인 필요 (방해 출루 대조표 없음)" in checks


def test_team_totals(tmp_path):
    broken = [dict(team) for team in TEAMS]
    broken[0].update(w=73, l=71, rs=721)
    write_all(tmp_path, team_seasons=broken)
    found = messages(tmp_path)
    assert "2026 시즌: 전 구단 승과 패의 합이 다르다" in found
    assert "2026 시즌: 전 구단 득점과 실점의 합이 다르다" in found

    batting_only = [dict(team, ra=None) for team in TEAMS]  # 타격 표만 넣어 실점이 아직 없을 때는 비교하지 않는다
    write_all(tmp_path, team_seasons=batting_only)
    assert messages(tmp_path) == []

    write_all(tmp_path, team_seasons=TEAMS[:3])
    assert messages(tmp_path) == []
    assert any("3개만 입력" in message for message in messages(tmp_path, CHECK))

    blank = [dict(team) for team in TEAMS]
    blank[0].update(ibb="", p_so="")
    write_all(tmp_path, team_seasons=blank)
    assert any(message.endswith("선수 가치를 구하지 못한다 (ibb, p_so)") for message in messages(tmp_path, CHECK))


def test_columns_match_templates():
    templates = Path(__file__).parent.parent / "data" / "templates"
    for name, columns in COLUMNS.items():
        header = (templates / f"{name}.csv").read_text(encoding="utf-8-sig").splitlines()[0]
        assert header.split(",") == columns


def test_flag_inconsistent_opportunities_but_allow_short_appearances(tmp_path):
    short = dict(PITCHING, ip="0", g=1, gs=0, h=1, bb=1, hbp=0, ibb=0, so=0, hr=0, tbf=2, r=0, er=0)
    write_all(tmp_path, pitching_seasons=[short])
    assert validate(tmp_path) == []
    write_all(tmp_path, pitching_seasons=[dict(short, tbf=262), dict(short, season=2025, ip="1", tbf=284),
                                         dict(short, season=2024, h=1220, tbf=41)],
              batting_seasons=[dict(BATTING, ab=100, so=1, h=100, hr=None)])
    assert sum("아웃·피안타" in m for m in messages(tmp_path, CHECK)) == 3
    assert any("삼진과 안타" in m for m in messages(tmp_path))
    assert any("상대 타자보다" in m for m in messages(tmp_path))
    assert any("필수 기록" in m for m in messages(tmp_path, CHECK))


def test_outcome_evidence_and_contract_limits(tmp_path):
    terms = dict(fa_year=2027, player_id=PLAYER["player_id"], effective_years=4, effective_total=50, evidence="발표")
    write_all(tmp_path, fa_terms=[terms])
    assert validate(tmp_path) == []
    write_all(tmp_path, fa_terms=[dict(terms, effective_years=5, evidence=""), dict(terms, fa_year=2028)],
              fa_absences=[dict(season=2026, player_id=PLAYER["player_id"], evidence="대조")])
    errors = messages(tmp_path)
    assert any("evidence" in m for m in errors)
    assert any("사후평가 대상" in m for m in errors)
    assert any("계약 범위" in m for m in errors)
    assert any("무출전 확인" in m for m in errors)

def _interference(folder, count="1"):
    rows = ["table,season,id,interference", f"batting_seasons,2026,{PLAYER['player_id']},{count}"]
    rows.extend(f"team_seasons,2026,{t['team']},0" for t in TEAMS)
    (folder / "pa_interference.csv").write_text("\n".join(rows) + "\n", encoding="utf8")


def test_pa_interference_is_independent_and_bb_includes_ibb(tmp_path):
    from yaio.data import load

    write_all(tmp_path, batting_seasons=[BATTING | {"pa": 601}])
    assert any("타석 차이" in m for m in messages(tmp_path, CHECK))
    _interference(tmp_path)
    assert not validate(tmp_path)
    assert load("batting_seasons", tmp_path).interference.tolist() == [1]
    _interference(tmp_path, "0")
    assert any("interference" in m for m in messages(tmp_path))


def test_team_pa_gap_and_missing_or_invalid_reference(tmp_path):
    teams = [TEAMS[0] | {"pa": TEAMS[0]["pa"] + 1}, *TEAMS[1:]]
    write_all(tmp_path, team_seasons=teams)
    _interference(tmp_path, "0")
    assert any(i.table == "team_seasons" and i.level == ERROR for i in validate(tmp_path))
    for value in ("-1", "0.5", ""):
        _interference(tmp_path, value)
        assert any("정수" in m for m in messages(tmp_path))
    _interference(tmp_path)
    path = tmp_path / "pa_interference.csv"
    lines = path.read_text(encoding="utf8").splitlines()
    path.write_text("\n".join(lines[:-1]), encoding="utf8")
    assert any("누락" in m for m in messages(tmp_path))
    path.write_text("\n".join(lines + [lines[1]]), encoding="utf8")
    assert any("중복" in m for m in messages(tmp_path))
