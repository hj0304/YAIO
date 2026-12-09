import pytest

from conftest import write_csv
from yaio.data import load, read_raw
from yaio.paste import KINDS, parse, store
from yaio.validate import validate

BATTING = (
    "선수 기록\n"
    "연도\t팀명\tAVG\tG\tPA\tAB\tR\tH\t2B\t3B\tHR\tTB\tRBI\tSB\tCS\tBB\tHBP\tSO\tGDP\n"
    "2025\t두산\t0.300\t130\t560\t480\t70\t144\t25\t1\t20\t231\t85\t2\t1\t60\t10\t70\t12\n"
    "2026\t두산\t0.290\t120\t1,010\t900\t60\t261\t20\t0\t15\t326\t70\t-\t0\t80\t20\t60\t10\n"
    "통산\t\t0.295\t250\t1570\t1380\t130\t405\t45\t1\t35\t557\t155\t2\t1\t140\t30\t130\t22\n"
)
PITCHING = "시즌\t팀\t경기\t선발\t승\t패\t세이브\t홀드\t이닝\t피안타\t피홈런\t볼넷\t사구\t탈삼진\t실점\t자책점\n2026\t삼성\t28\t28\t12\t8\t0\t0\t180 2/3\t160\t15\t40\t5\t170\t70\t62\n"


@pytest.fixture
def raw(tmp_path):
    for name in ["players", "fa_contracts", "batting_seasons", "pitching_seasons", "team_seasons"]:
        write_csv(tmp_path, name, [])
    return tmp_path


def test_parse_maps_columns_by_header_and_skips_total_row():
    rows, unused = parse(BATTING, KINDS["batting"][2], "season")
    assert list(rows) == ["2025", "2026"]
    assert rows["2025"]["doubles"] == "25" and rows["2025"]["team"] == "두산"
    assert rows["2026"]["pa"] == "1010"  # 천 단위 쉼표 제거
    assert "sb" not in rows["2026"]  # "-"는 빈칸
    assert unused == {"AVG", "TB"}


def test_parse_rejects_season_split_across_two_lines():
    with pytest.raises(ValueError, match="두 번"):
        parse(BATTING + "2026\tKT\t0.2\t10\t30\t28\t1\t5\t1\t0\t0\t6\t2\t0\t0\t2\t0\t7\t1\n", KINDS["batting"][2], "season")


def test_store_batting_fills_pos_and_reports_blank_columns(raw):
    write_csv(raw, "players", [dict(player_id="가_19900101", name="가", birth_date="1990-01-01")])
    summary = store("batting", "가_19900101", BATTING, raw, pos="C")
    assert "새 줄 2개, 고친 줄 0개" in summary and "ibb, sh, sf" in summary
    table = load("batting_seasons", raw)
    assert list(table.pos) == ["C", "C"] and list(table.h) == [144, 261]

    # 나머지 컬럼을 담은 표를 넣으면 같은 줄에 합쳐지고, 이미 넣은 pos는 바뀌지 않는다.
    summary = store("batting", "가_19900101", "연도\t팀명\tIBB\tSAC\tSF\n2025\t두산\t3\t2\t8\n2026\t두산\t2\t3\t7\n", raw, pos="DH")
    assert "새 줄 0개, 고친 줄 2개" in summary and summary.endswith("아직 빈 컬럼: sb")  # 2026의 "-"
    table = load("batting_seasons", raw)
    assert list(table.pos) == ["C", "C"] and list(table.sf) == [8, 7] and list(table.pa) == [560, 1010]
    assert not [issue for issue in validate(raw) if issue.level == "오류"]


def test_store_pitching_reads_korean_labels_and_keeps_innings(raw):
    store("pitching", "나_19950505", PITCHING, raw)
    assert read_raw("pitching_seasons", raw).ip[0] == "180 2/3"
    line = load("pitching_seasons", raw).iloc[0]
    assert (line.gs, line.so, line.er, line.hld) == (28, 170, 62, 0)
    assert line.ip == pytest.approx(180 + 2 / 3)


def test_store_team_tables_merge_into_one_line_per_team(raw):
    batting = "순위\t팀명\tAVG\tG\tPA\tAB\tR\tH\t2B\t3B\tHR\n1\tLG\t0.28\t144\t5600\t4900\t760\t1370\t250\t20\t150\n2\t두산\t0.27\t144\t5500\t4850\t700\t1310\t230\t15\t130\n합계\t\t\t288\t11100\t9750\t1460\t2680\t480\t35\t280\n"
    batting += "\n순위\t팀명\tBB\tIBB\tHBP\tSO\tSAC\tSF\tSB\tCS\n1\tLG\t550\t20\t70\t1000\t40\t50\t120\t40\n2\t두산\t500\t15\t60\t1050\t50\t40\t90\t35\n"
    pitching = "팀명\tERA\tG\tW\tL\tIP\tH\tHR\tBB\tHBP\tSO\tR\tER\nLG\t3.9\t144\t80\t62\t1290 1/3\t1300\t120\t450\t60\t1100\t700\t560\n두산\t4.5\t144\t62\t80\t1280\t1380\t150\t520\t70\t1000\t760\t640\n"
    record = "순위\t팀명\t경기\t승\t패\t무\n1\tLG\t144\t80\t62\t2\n2\t두산\t144\t62\t80\t2\n"
    store("team-batting", "2026", batting, raw)
    store("team-pitching", "2026", pitching, raw)
    summary = store("team-record", "2026", record, raw)
    assert "빈 컬럼" not in summary

    table = load("team_seasons", raw).set_index("team")
    assert len(table) == 2
    assert (table.loc["LG", "rs"], table.loc["LG", "ra"], table.loc["LG", "h"], table.loc["LG", "p_h"]) == (760, 700, 1370, 1300)
    assert (table.loc["두산", "d"], table.loc["두산", "sf"], table.loc["두산", "p_so"], table.loc["두산", "er"]) == (2, 40, 1000, 640)
    assert table.loc["LG", "ip"] == pytest.approx(1290 + 1 / 3)


def test_store_refuses_a_table_of_another_kind(raw):
    with pytest.raises(ValueError, match="ab 컬럼이 빈 줄"):
        store("batting", "나_19950505", PITCHING, raw)  # 투수 표를 타자 표로 넣으려는 경우
    with pytest.raises(ValueError, match="ip 컬럼이 빈 줄"):
        store("pitching", "가_19900101", BATTING, raw)
    assert load("batting_seasons", raw).empty and load("pitching_seasons", raw).empty


def test_store_without_header_line_fails(raw):
    with pytest.raises(ValueError, match="찾지 못했다"):
        store("batting", "가_19900101", "2026\t두산\t130\t560\n", raw)
