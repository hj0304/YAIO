import numpy as np
import pandas as pd
import pytest

from conftest import TEAM_LINE, write_csv
from yaio import pipeline
from yaio.report import render

SEASONS = range(2015, 2027)
MARKETS = range(2019, 2028)


def write_league(folder, n_players=60):
    """실력(talent)만 다른 타자 60명과 9년치 FA 시장을 가짜로 만든다. 선수별 실력을 돌려준다."""
    rng = np.random.default_rng(0)
    talent = pd.Series(rng.uniform(0.8, 1.3, n_players), index=[f"선수{i}_19900101" for i in range(n_players)])
    write_csv(folder, "team_seasons", [dict(season=s, team=team, **TEAM_LINE) for s in SEASONS for team in "가나"])
    write_csv(folder, "players", [dict(player_id=pid, name=pid[:-9], birth_date="1990-01-01") for pid in talent.index])
    write_csv(folder, "pitching_seasons", [])
    write_csv(folder, "batting_seasons", [
        dict(season=season, player_id=pid, team="가", pos="LF", g=125, pa=498, ab=440, h=round(120 * t), doubles=22,
             triples=2, hr=round(12 * t), sb=5, cs=2, bb=45, ibb=2, hbp=5, so=90, sh=3, sf=5)
        for pid, t in talent.items() for season in SEASONS
    ])
    contracts = []
    for market in MARKETS:
        for i, pid in enumerate(rng.choice(talent.index, 10, replace=False)):
            years = int(rng.integers(2, 5))
            option = int(i == 0)  # 시장마다 한 건은 마지막 해가 옵션인 계약
            contracts.append(dict(fa_year=market, player_id=pid, position="LF", prev_team="가", new_team="가",
                                  result="잔류", years=years - option, option_years=option,
                                  total=round(8 * years * talent[pid] ** 4, 1)))
    contracts.append(dict(fa_year=2027, player_id=rng.choice(talent.index), prev_team="가", result="미계약"))
    write_csv(folder, "fa_contracts", contracts)
    signed = contracts[-2]  # 2027 시장의 계약 한 건을 팬 세 명이 예측했다
    write_csv(folder, "crowd_predictions", [
        dict(fa_year=2027, player_id=signed["player_id"], user=user, years=3, total=signed["total"], submitted_at="2026-11-01")
        for user in "abc"
    ])
    return talent


def test_pipeline_runs_from_csv_to_reports(tmp_path, monkeypatch, capsys):
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    talent = write_league(raw)

    results = pipeline.run(raw)
    features = results["fa_features"]
    assert len(features) == 91 and features.proj_war.notna().all()
    assert features.proj_war.corr(features.player_id.map(talent)) > 0.9
    # 학습 계약이 30건 쌓이는 2022 시장부터 판정한다
    assert results["fa_report"].fa_year.tolist() == list(range(2022, 2028))
    assert results["fa_report"].mape_linear.lt(0.5).all()
    assert len(results["fa_verdicts"]) == 60
    seasons = results["fa_realized_seasons"]
    assert not seasons.duplicated(["player_id", "season"]).any()
    assert seasons.season.max() == 2026
    assert results["fa_realized"].seasons.sum() == len(seasons)
    assert len(results["standings_report"]) == len(SEASONS) - 1
    projection = results["projection_report"]
    assert projection.season.tolist() == list(SEASONS)[1:] and projection.role.eq("타자").all()
    assert projection.players.eq(60).all() and projection.mae_marcel.lt(1).all()
    forecast = results["standings_forecast"]
    assert forecast.team.tolist() == ["가", "나"] and forecast.season.eq(2027).all()
    # 가짜 시장은 모두 잔류라 FA 이동을 반영해도 그대로다
    assert forecast.fa_net_war.eq(0).all() and forecast.mean_wins_fa.equals(forecast.mean_wins)
    assert not forecast.from_record.any()

    monkeypatch.chdir(tmp_path)
    pipeline.main()
    saved = sorted(path.stem for path in (tmp_path / "data" / "processed").glob("*.csv"))
    assert saved == sorted(results)
    page = (tmp_path / "data" / "processed" / "report.html").read_text(encoding="utf-8")
    assert page == render(results)
    assert "<h2>2027 FA 시장</h2>" in page and "<h2>2019 FA 시장</h2>" in page
    assert 'id="sources"' in page and "비상업" in page
    assert "총액이 없는 선수의 계약 연수별 적정 총액" in page and "4년 계약" in page and "예상 총액 범위(80%)" in page
    assert results["fa_unsigned"][["total_low", "total_high"]].notna().all(axis=None)
    assert "학습 계약 부족" in page  # 2019~2021 시장
    # 2022~2024 시장은 앞서 예측해 본 시장이 셋보다 적어 구간을 학습 잔차로 잡았다고 적는다
    assert results["fa_report"].band_calibrated.tolist() == [False] * 3 + [True] * 3
    assert page.count("학습 계약의 잔차로 잡았다") == 3
    assert page.count("+1</td>") == len(MARKETS)  # 옵션이 붙은 계약은 연수를 "2+1"처럼 적는다
    assert "<h2>2027 순위 예측</h2>" in page and "모델 성적표" in page
    # 판정한 계약마다 그림이 하나씩 있고, 거품 지수와 단가 차트, 순위 분포 표가 있다
    assert page.count('<svg class="mark"') == 60 and page.count("<figure>") == 2
    assert page.count('<path class="bar') == 6 and page.count('<circle class="point"') == 6
    assert '<table class="heat">' in page and "<th>2위</th>" in page
    # 판정마다 비슷한 과거 계약을 적고, 팬 예측이 있는 2027 시장의 두 표에만 팬 예상 열을 단다
    assert page.count("<th>비슷한 과거 계약</th>") == len(MARKETS) + 1 and page.count("<th>팬 예상</th>") == 2
    assert results["crowd_report"].fa_year.tolist() == [2027] and results["crowd_report"].mape_crowd.iloc[0] == 0
    assert "예측 WAR을 구한 FA 계약: 91건 / 전체 91건" in capsys.readouterr().out


def test_pipeline_stops_on_invalid_inputs(tmp_path):
    write_league(tmp_path)
    write_csv(tmp_path, "fa_absences", [dict(player_id="선수0_19900101", season=2026, evidence="테스트")])
    with pytest.raises(ValueError, match="무출전 확인"):
        pipeline.run(tmp_path)


def test_pipeline_runs_on_empty_templates(tmp_path):
    for name in ["team_seasons", "players", "batting_seasons", "pitching_seasons", "fa_contracts"]:
        write_csv(tmp_path, name, [])
    results = pipeline.run(tmp_path)
    assert all(table.empty for table in results.values())
    page = render(results)
    assert page.count("아직 결과가 없다.") == 6 and "<figure>" not in page
    assert "standings_forecast" not in results


def test_report_shows_saved_rumor_and_agent_evaluations(tmp_path):
    for name in ["team_seasons", "players", "batting_seasons", "pitching_seasons", "fa_contracts"]:
        write_csv(tmp_path, name, [])
    assert pipeline.saved_evaluations(tmp_path) == {}
    pd.DataFrame([
        dict(method=method, split=split, macro_f1=score, parameters=parameters, test=test)
        for method, parameters, scores in [("lora", 900, [0.7, 0.6]), ("keyword", 0, [0.5, 0.4])]
        for (split, test), score in zip([("5겹", 30), ("앞→뒤", 20)], scores)
    ]).to_csv(tmp_path / "rumor_report.csv", index=False)
    answers = pd.DataFrame({"번호": [1, 2], "종류": ["fa", "none"], "정답": [1, 0], "지어낸 숫자": ["", "3 7"], "근거 표기": [1, 0], "초": [2.0, 4.0]})
    answers.to_csv(tmp_path / "agent_eval_모델.csv", index=False)
    answers.assign(정답=0).to_csv(tmp_path / "agent_eval_모델_baseline.csv", index=False)
    saved = pipeline.saved_evaluations(tmp_path)
    page = render({**pipeline.run(tmp_path), **saved})
    assert 'href="#rumors"' in page and 'href="#agent"' in page and "기사 제목 30건" in page
    # 방법은 정해 둔 순서(기준선 먼저)로, 검증 방식은 열로 놓는다
    assert page.index("키워드 규칙(기준선)") < page.index("작은 인코더(roberta-small) LoRA") and "<td>0.600</td>" in page and "<td>없음</td>" in page
    assert page.count("<td>모델</td>") == 2 and "<td>없음(기준선)</td>" in page and "<td>1 / 1</td>" in page


def test_report_shows_the_war_reference_check(tmp_path):
    for name in ["team_seasons", "players", "batting_seasons", "pitching_seasons", "fa_contracts"]:
        write_csv(tmp_path, name, [])
    pd.DataFrame([dict(kind="타자", sample="전체", seasons="2008~2025", rows=1522, spearman=0.93, pearson=0.943, spearman_min=0.864, spearman_max=0.955, mean_diff=-0.396, mae=0.566),
                  dict(kind="타자", sample="300타석 이상", seasons="2008~2025", rows=920, spearman=0.906, pearson=0.917, spearman_min=0.799, spearman_max=0.936, mean_diff=-0.58, mae=0.74)]).to_csv(tmp_path / "war_reference_report.csv", index=False)
    page = render({**pipeline.run(tmp_path), **pipeline.saved_evaluations(tmp_path)})
    assert "<h3>가치 지표</h3>" in page and "<td>300타석 이상</td>" in page and "<td>0.91</td>" in page and "<td>0.80~0.94</td>" in page and "<td>-0.58</td>" in page
    assert "<h3>가치 지표</h3>" not in render(pipeline.run(tmp_path))


def test_report_shows_the_rumor_tracker_without_titles(tmp_path):
    for name in ["team_seasons", "players", "batting_seasons", "pitching_seasons", "fa_contracts"]:
        write_csv(tmp_path, name, [])
    board = pd.DataFrame([dict(as_of="2026-12-15", fa_year=2027, player_id="갑_19900101", prev_team="두산", team=team, fit=fit, score=score, index=index)
                          for team, fit, score, index in [("두산", 0.6, 0.0, 0.4), ("한화", 0.3, 1.0, 0.5333), ("LG", 0.1, 0.0, 0.0667)]])
    articles = pd.DataFrame([dict(player="갑", date="2026-12-15", label="sourced", teams="한화", title="[단독] 한화, 갑에 4년 제안", press="가나일보", url="https://example.com/1")])
    pd.DataFrame([dict(group="기사가 달린 선수 전체", players=26, moved=13, stay_baseline=0.5, fit=0.5, fit_log=-1.79, index_2=0.54, index_2_log=-1.63)]
                 ).to_csv(tmp_path / "rumor_index_report.csv", index=False)
    page = render({**pipeline.run(tmp_path), **pipeline.saved_evaluations(tmp_path), "rumor_tracker": board, "rumor_articles": articles})
    assert 'href="#tracker"' in page and "2027 시장 미계약 선수 (2026-12-15 기준)" in page
    assert "<td>한화 53%, 두산 40%, LG 7%</td>" in page and "<td>두산 60%</td>" in page and "26명뿐" in page and "<td>54%</td>" in page and "<td>-1.63</td>" in page
    assert "4년 제안" not in page and "example.com" not in page  # 기사 제목과 링크는 싣지 않는다
