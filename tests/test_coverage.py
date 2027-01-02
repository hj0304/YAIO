from conftest import TEAM_LINE, write_csv
from yaio.coverage import coverage


def test_coverage_counts_entered_seasons_in_the_projection_window(tmp_path):
    write_csv(tmp_path, "fa_contracts", [
        dict(fa_year=2027, player_id="타자_19900101"),
        dict(fa_year=2027, player_id="투수_19900101"),
        dict(fa_year=2026, player_id="없음_19900101"),
    ])
    batting = dict(player_id="타자_19900101", team="가", g=120, ab=440, h=120, doubles=20, triples=0, hr=15, bb=45)
    pitching = dict(player_id="투수_19900101", team="가", g=28, ip="180 2/3", hr=15, bb=40, so=170)
    write_csv(tmp_path, "batting_seasons", [dict(batting, season=season) for season in [2022, 2025, 2026]])
    write_csv(tmp_path, "pitching_seasons", [
        dict(pitching, season=2024),
        dict(pitching, season=2026, bb=None),  # 볼넷 칸이 비어 가치를 구하지 못하는 줄은 세지 않는다
    ])
    write_csv(tmp_path, "team_seasons", [
        dict(season=2026, team="가", **TEAM_LINE),
        dict(season=2025, team="가", g=144, w=72, l=70, d=2),  # 승패무만 있는 시즌은 세지 않는다
    ])

    table = coverage(tmp_path)
    assert table.window.tolist() == [4, 3, 4]
    assert table.player_seasons.tolist() == [2, 1, 0]  # 2022 시즌은 타자 예측에서 빠지고 시장가에는 들어간다
    assert table.recent_seasons.tolist() == [3, 1, 0]
    assert table.league_seasons.tolist() == [1, 1, 0]
    assert table.last_season.tolist() == [True, False, False]  # 투수의 2026 시즌은 칸이 비었다
