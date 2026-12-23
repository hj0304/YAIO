"""도구 함수 테스트. 가짜 리그의 결과 표를 읽어, 질문에 답할 모양으로 꺼내는지 확인한다."""
import pandas as pd
import pytest

from yaio import tools


@pytest.fixture(autouse=True)
def use_processed(processed, monkeypatch):
    monkeypatch.setattr(tools, "DIR", processed)
    tools._cache.clear()


def test_num_drops_trailing_zeros():
    assert [tools._num(54.0), tools._num(37.31), tools._num(0.9101, 2), tools._num(100)] == ["54", "37.3", "0.91", "100"]


def test_fa_contract_judged_unsigned_and_unknown(processed):
    features = pd.read_csv(processed / "fa_features.csv")
    market = features[features.fa_year == 2027]
    signed, waiting = market[market.total.notna()].iloc[0], market[market.total.isna()].iloc[0]

    judged = tools.fa_contract(signed.player_id.split("_")[0], 2027)["계약"][0]
    assert judged["FA 시장"] == 2027 and judged["판정"] in ["염가", "다소 쌈", "적정", "다소 비쌈", "오버페이"]
    assert judged["계약"].endswith("억") and "~" in judged["적정 구간(80%)"] and judged["적정 금액"].endswith("억")

    entries = tools.fa_contract(waiting.player_id.split("_")[0])["계약"]
    assert entries[0]["결과"] == "미계약" and "예상 계약" in entries[0] and "4년" in entries[0]["연수별 적정 금액"]
    assert [entry["FA 시장"] for entry in entries] == sorted((entry["FA 시장"] for entry in entries), reverse=True)

    early = features[features.fa_year == 2019].iloc[0]  # 학습 계약이 모자라 판정이 없는 시장
    assert tools.fa_contract(early.player_id.split("_")[0], 2019)["계약"][0]["판정"].startswith("없음")
    assert "찾지 못했다" in tools.fa_contract("없는선수")["결과"]


def test_fa_market_lists_contracts_and_bubble_history():
    market = tools.fa_market()
    assert market["FA 시장"] == 2027 and market["계약한 선수"] == 10 and market["미계약 선수"] == 1
    assert len(market["계약"]) == 10 and sum(market["판정 분포"].values()) == 10
    assert len(market["미계약 선수의 예상 계약"]) == 1 and list(market["연도별 거품 지수"]) == list(range(2022, 2028))
    assert "판정" in tools.fa_market(2019) and "계약" not in tools.fa_market(2019)
    assert "자료가 없다" in tools.fa_market(1999)["결과"]


def test_standings_filters_by_team():
    table = tools.standings()
    assert table["시즌"] == 2027 and [row["구단"] for row in table["구단"]] == ["가", "나"]
    assert [row["FA 반영 예상 순위"] for row in table["구단"]] == [1, 2]
    assert [row["구단"] for row in tools.standings("나")["구단"]] == ["나"]
    assert "찾지 못했다" in tools.standings("요미우리")["결과"]


def test_scorecard_value_and_missing_compensation():
    card = tools.model_scorecard()
    assert card["FA 적정가"]["총액 오차(MAPE)"].endswith("%") and set(card["성적 예측(다음 시즌 WAR 평균절대오차)"]) == {"타자"}
    assert not any("보상선수" in key or "행선지" in key for key in card)  # 가짜 리그에는 보상선수와 행선지 예측이 없다
    assert "없다" in tools.compensation()["결과"] and "없다" in tools.destination()["결과"]
    value = tools.player_value("선수0")
    assert len(value["시즌별 가치"]) == 12 and value["시즌별 가치"][0]["구분"] == "타자"
    assert "찾지 못했다" in tools.player_value("없는선수")["결과"]


def test_destination_lists_teams_for_unsigned_players(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "DIR", tmp_path)
    pd.DataFrame([
        dict(fa_year=2027, player_id="갑_19900101", prev_team="한화", p_stay=0.8, order=order, team=team, prob=prob, need_rank=rank, room=room)
        for order, (team, prob, rank, room) in enumerate([("키움", 0.2, 4.0, None), ("SSG", 0.12, 5.0, 27.49)], start=1)
    ]).to_csv(tmp_path / "destination_open.csv", index=False)
    found = tools.destination("갑")
    assert found["출처"] == "YAIO 행선지 예측" and found["선수"][0]["원 소속구단에 남을 확률"] == "80%"
    assert [team["구단"] for team in found["선수"][0]["옮긴다면 갈 구단(확률순)"]] == ["키움", "SSG"]
    assert found["선수"][0]["옮긴다면 갈 구단(확률순)"][0] == {"순위": 1, "구단": "키움", "확률": "20%", "그 포지션이 빈 순서(1이 가장 빔)": 4}
    assert found["선수"][0]["옮긴다면 갈 구단(확률순)"][1]["경쟁균형세 상한까지 여유(직전 시즌 연봉 기준)"] == "27.5억"  # 자료가 없는 구단에는 이 칸이 없다
    assert tools.destination() == found and "갑" in tools.destination("없는선수")["결과"]


def test_scorecard_lists_rumor_classifiers_by_name(processed):
    path = processed / "rumor_report.csv"
    pd.DataFrame({"method": ["lora", "keyword"], "split": "5겹", "macro_f1": [0.8123, 0.7]}).to_csv(path, index=False)
    try:
        scores = tools.model_scorecard()["루머 신뢰 등급 분류(macro-F1, 1에 가까울수록 좋음)"]
    finally:
        path.unlink()  # 다른 테스트와 함께 쓰는 폴더라 치운다
    assert list(scores)[1:] == ["키워드 규칙(기준선)", "작은 인코더(roberta-small) LoRA"] and scores["작은 인코더(roberta-small) LoRA"] == {"5겹": "0.812"}


def test_scorecard_shows_the_rumor_index_check(processed):
    path = processed / "rumor_index_report.csv"
    pd.DataFrame([dict(group="기사가 달린 선수 전체", players=26, moved=13, stay_baseline=0.5, fit=0.5, index_2=0.538)]).to_csv(path, index=False)
    try:
        scores = tools.model_scorecard()["루머 트래커 계약 가능성 지수(지수가 가장 높은 구단이 실제 계약한 구단인 비율)"]
    finally:
        path.unlink()
    assert scores["지수"] == "54%" and scores["기준선(원 소속구단 잔류)"] == "50%" and "26명(이적 13명)" in scores["검증"]


def test_scorecard_shows_the_war_reference_check(processed):
    path = processed / "war_reference_report.csv"
    pd.DataFrame([dict(kind="타자", sample="전체", seasons="2008~2025", rows=1522, spearman=0.93, pearson=0.943, spearman_min=0.864, spearman_max=0.955, mean_diff=-0.396, mae=0.566),
                  dict(kind="타자", sample="300타석 이상", seasons="2008~2025", rows=920, spearman=0.906, pearson=0.917, spearman_min=0.799, spearman_max=0.936, mean_diff=-0.58, mae=0.74)]).to_csv(path, index=False)
    try:
        scores = tools.model_scorecard()["가치 지표(자체 WAR 근사치와 공개된 WAR의 순위 상관, 1에 가까울수록 같은 순서)"]
    finally:
        path.unlink()
    assert scores == {"타자": {"검증": "2008~2025 시즌 300타석 이상 920건", "순위 상관": "0.91", "평균 차이(자체 − 공개)": "-0.58"}}


def test_rumor_grade_takes_one_title_per_line(tmp_path, monkeypatch):
    from yaio import rumors
    monkeypatch.setattr(rumors, "MODEL_DIR", tmp_path)  # 학습한 모델이 없으면 키워드 규칙으로 매긴다
    found = tools.rumor_grade("[오피셜] 가나구단, 홍길동과 FA 계약\nFA 최대어 홍길동, 어디로 갈까")
    assert found["출처"] == "YAIO 루머 신뢰 등급" and [row["등급"] for row in found["기사"]] == ["공식 발표", "기자 관측"]
    assert len(tools.rumor_grade("\n\n".join(["홍길동 FA 소식"] * 12))["기사"]) == 10  # 빈 줄은 빼고 열 개까지만 본다


def test_rumor_tracker_shows_index_and_recent_articles(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "DIR", tmp_path)
    assert "없다" in tools.rumor_tracker()["결과"]
    pd.DataFrame([dict(as_of="2026-12-15", fa_year=2027, player_id="갑_19900101", prev_team="두산", team=team, fit=fit, score=score, index=index)
                  for team, fit, score, index in [("두산", 0.6, 0.0, 0.4), ("한화", 0.3, 1.0, 0.5333), ("LG", 0.06, 0.0, 0.04), ("KT", 0.04, 0.0, 0.0267)]]
                 ).to_csv(tmp_path / "rumor_tracker.csv", index=False)
    pd.DataFrame([dict(player="갑", date="2026-12-15", label="sourced", teams="한화", title="[단독] 한화, 갑에 4년 제안", press="가나일보", url="https://example.com/1"),
                  dict(player="갑", date=None, label="mention", teams=None, title="갑이 돌아본 지난 시즌", press=None, url=None)]
                 ).to_csv(tmp_path / "rumor_articles.csv", index=False)
    found = tools.rumor_tracker("갑")
    mine = found["선수"][0]
    assert found["기준일"] == "2026-12-15" and mine["기사 수"] == 2 and mine["등급별 기사 수"] == {"당사자발 구체 보도": 1, "단순 언급": 1}
    assert mine["계약 가능성 지수(높은 순)"] == [{"구단": "한화", "지수": "53%", "팀 핏": "30%", "루머 점수": "1"}, {"구단": "두산", "지수": "40%", "팀 핏": "60%", "루머 점수": "0"},
                                         {"구단": "LG", "지수": "4%", "팀 핏": "6%", "루머 점수": "0"}]
    assert mine["최근 기사"][0] == {"날짜": "2026-12-15", "등급": "당사자발 구체 보도", "언론사": "가나일보", "제목": "[단독] 한화, 갑에 4년 제안", "링크": "https://example.com/1"}
    assert mine["최근 기사"][1]["날짜"] == "" and "최근 기사" not in tools.rumor_tracker()["선수"][0]  # 이름 없이 부르면 지수만 준다
    assert "갑" in tools.rumor_tracker("없는선수")["결과"]


def test_press_accuracy_and_vision_scorecard(tmp_path, monkeypatch, processed):
    monkeypatch.setattr(tools, "DIR", tmp_path)
    assert "없다" in tools.press_accuracy()["결과"]
    pd.DataFrame([
        dict(label="sourced", claims=5, hits=5, hit_rate=1.0, moved_claims=2, moved_hits=2, moved_hit_rate=1.0, sourced_claims=5),
        dict(label="speculation", claims=12, hits=6, hit_rate=0.5, moved_claims=5, moved_hits=1, moved_hit_rate=0.2, sourced_claims=0),
    ]).to_csv(tmp_path / "press_grade_report.csv", index=False)
    pd.DataFrame([
        dict(press="가나스포츠", articles=10, official=2, sourced=4, speculation=3, mention=1, sourced_share=4 / 7,
             claims=3, hits=3, hit_rate=1.0, moved_claims=1, moved_hits=1, moved_hit_rate=1.0, sourced_claims=3),
    ]).to_csv(tmp_path / "press_report.csv", index=False)
    found = tools.press_accuracy()
    assert found["신뢰 등급별 계약 전 구단 언급 적중률"][0]["적중률"] == "100%"
    assert tools.press_accuracy("가나")["언론사별 보도 성향과 적중률"][0]["루머 중 당사자발 비중"] == "57%"
    assert "없다" in tools.press_accuracy("없는신문")["결과"]

    monkeypatch.setattr(tools, "DIR", processed)
    tools._cache.clear()
    vpath = processed / "vision_report.csv"
    pd.DataFrame([dict(method="resnet18", label="사전학습 CNN(ResNet-18)", samples=1267, parameters=5130,
                       cv_acc=0.88, cv_f1=0.875, perturbed_acc=0.81, perturbed_f1=0.805, seconds=12.0)]).to_csv(vpath, index=False)
    try:
        vis = tools.model_scorecard()["선수·유니폼 시각 인식(10개 구단 5겹 교차 검증)"]
    finally:
        vpath.unlink()
    assert vis["사전학습 CNN(ResNet-18)"]["원본 정확도"] == "88%" and vis["사전학습 CNN(ResNet-18)"]["변형 정확도"] == "81%"


def test_missing_table_tells_how_to_make_it(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match="yaio.pipeline"):
        tools.standings()
