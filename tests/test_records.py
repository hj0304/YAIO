"""기록류 3권(가이드북·레코드북·연감) 청킹, 배번부 추출, 하이브리드 검색 단위 테스트."""
import numpy as np
import pandas as pd

from yaio import records


def test_clean_text_collapses_spaced_teams_and_middle_dots():
    raw = "전․반․기․록\n1 2009. 5.21 L G - K I A 무 등\nKBO MVP 폰 세 한 화\n두 산 잠 실"
    cleaned = records.clean_text(raw)
    assert "전반기록" in cleaned
    assert "LG - KIA 무등" in cleaned
    assert "폰세 한화" in cleaned
    assert "두산 잠실" in cleaned


def test_parse_roster_page_extracts_roles_and_normalizes_two_syllable_names():
    sample = "\n".join([
        "10",
        "\t 위치\t 배번\t 성명\t 비고",
        "\t 감독\t 71\t 이숭용",
        "\t 코치\t 83\t 임 훈",
        "\t 투수\t 11\t 함덕주",
        "\t \t 68\t 라클란 웰스\t 외국인",
        "\t외야수\t 17\t 박해민\t 주장",
        "2026년 선수단 현황",
        "SSG LANDERS www.ssglanders.com",
    ])
    rows = records.parse_roster_page(sample, page=63)
    assert len(rows) == 5
    assert rows[0] == {"team": "SSG", "role": "감독", "number": "71", "name": "이숭용", "note": "", "page": 63}
    assert rows[1]["name"] == "임훈" and rows[1]["role"] == "코치"
    assert rows[3]["name"] == "라클란 웰스" and rows[3]["note"] == "외국인"
    assert rows[4]["role"] == "외야수" and rows[4]["note"] == "주장"


def test_lookup_roster_filters_by_team_alias_number_and_name():
    roster = pd.DataFrame([
        {"team": "LG", "role": "감독", "number": "85", "name": "염경엽", "note": "", "page": 12},
        {"team": "LG", "role": "포수", "number": "27", "name": "박동원", "note": "", "page": 12},
        {"team": "삼성", "role": "투수", "number": "18", "name": "원태인", "note": "", "page": 89},
    ])
    assert records.lookup_roster(roster, team="엘지", number="27")[0]["성명"] == "박동원"
    assert records.lookup_roster(roster, query="LG 85번 누구야")[0]["성명"] == "염경엽"
    assert records.lookup_roster(roster, query="원태인 등번호")[0]["배번"] == "18"
    assert records.lookup_roster(roster, query="KBO 통산 최다 안타 기록") == []


def test_bm25_and_rrf_rank_matching_record_chunk_first():
    texts = [
        "KBO 레코드북 104쪽 [투수기록 · 통산 최고 탈삼진율]\n1 선동열(해태) 9.28 1,698탈삼진",
        "KBO 레코드북 204쪽 [타자기록 · 2,000안타]\n1 양준혁(삼성) 2007. 6. 9 잠실 두산전",
        "KBO 연감 554쪽 [수상자 명단]\n2025 KBO MVP 폰세 한화 평균자책점 1.89 17승",
    ]
    bm25 = records.BM25Index(texts)
    kw = bm25.score("2025 KBO MVP 수상자는 누구야")
    emb_fake = np.array([0.2, 0.1, 0.9])
    fused = records.rrf_fuse(emb_fake, kw)
    assert int(fused.argmax()) == 2


def test_empty_folder_returns_empty_gracefully(tmp_path, monkeypatch):
    monkeypatch.setattr(records, "ROSTER_CSV", tmp_path / "none.csv")
    rec = records.Records(folder=tmp_path, embedder=None)
    assert rec.roster.empty and rec.chunks == []
    assert rec.search("선동열 탈삼진율") == {"배번부": [], "기록": []}


def test_tools_search_records_and_scorecard_entry(tmp_path, monkeypatch, processed):
    from yaio import tools

    monkeypatch.setattr(records, "ROSTER_CSV", tmp_path / "none.csv")
    monkeypatch.setattr(tools, "_records", records.Records(folder=tmp_path, embedder=None))
    assert "없어 검색할 수 없다" in tools.search_records("선동열")["결과"]

    fake = records.Records(folder=tmp_path, embedder=None)
    fake.roster = pd.DataFrame([{"team": "LG", "role": "포수", "number": "27", "name": "박동원", "note": "", "page": 12}])
    monkeypatch.setattr(tools, "_records", fake)
    hit = tools.search_records("LG 27번", team="LG", number="27")
    assert hit["배번부"][0]["성명"] == "박동원"

    path = processed / "records_report.csv"
    pd.DataFrame([dict(method="하이브리드(e5-small + BM25 RRF)", questions=30, top1=0.8, top3=0.9, top5=0.967, top10=1.0, mrr=0.87, build_sec=25.0, query_ms=15.0)]).to_csv(path, index=False)
    try:
        monkeypatch.setattr(tools, "DIR", processed)
        tools._cache.clear()
        card = tools.model_scorecard()["기록류 문서 검색(가이드북·레코드북·연감 30문제, 정답 조각이 상위 후보에 든 비율)"]
    finally:
        path.unlink()
    assert card["하이브리드(e5-small + BM25 RRF)"]["상위 5개"] == "97%"

