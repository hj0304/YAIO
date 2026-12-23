"""언론사·기자별 루머 성향과 계약 전 행선지 적중률 집계 테스트."""
import pandas as pd

from yaio import press


def test_extract_reporter_and_press_profile():
    assert press.extract_reporter("[김태우의 스토브리그] 한화, 포수 FA 시장 참전할까") == "김태우"
    assert press.extract_reporter("[단독] 두산, FA 투수와 접촉") == ""
    articles = pd.DataFrame([
        {"title": f"기사 {i}", "label": "sourced" if i < 3 else "speculation", "press": "OSEN", "url": ""}
        for i in range(6)
    ])
    prof = press.press_profile(articles, min_articles=5)
    assert len(prof) == 1 and prof.iloc[0]["articles"] == 6 and prof.iloc[0]["sourced_share"] == 0.5


def test_pre_signing_claims_and_accuracy_summary():
    contracts = pd.DataFrame([
        {"fa_year": 2027, "player_id": "박동원_19900407", "prev_team": "LG", "new_team": "두산",
         "signed_date": "2026-11-25", "total": 50.0, "source_url": "https://www.osen.co.kr/article/100010"},
    ])
    articles = pd.DataFrame([
        # 계약 전 당사자발 보도 → 두산 언급 (적중)
        {"title": "[김기자의 시선] 두산, FA 포수 박동원 영입전 선두", "label": "sourced", "period": "2024-2027",
         "press": "OSEN", "url": "https://www.osen.co.kr/2026/11/20/100001"},
        # 계약 전 기자 관측 → 롯데 언급 (불발)
        {"title": "롯데도 박동원 노리나… 포수 보강 시나리오", "label": "speculation", "period": "2024-2027",
         "press": "OSEN", "url": "https://www.osen.co.kr/2026/11/18/100000"},
        # 계약 당일 공식 발표 → 사후이므로 제외되어야 함
        {"title": "[오피셜] 두산, 박동원과 4년 50억 FA 계약", "label": "official", "period": "2024-2027",
         "press": "OSEN", "url": "https://www.osen.co.kr/2026/11/25/100011"},
    ])
    claims = press.pre_signing_claims(articles, contracts)
    assert len(claims) == 2
    by_press = press.summarize_claims(claims, "press", min_claims=1)
    assert by_press.iloc[0]["claims"] == 2 and by_press.iloc[0]["hits"] == 1 and by_press.iloc[0]["hit_rate"] == 0.5
    by_grade = press.summarize_claims(claims, "label", min_claims=1).set_index("label")
    assert by_grade.loc["sourced", "hit_rate"] == 1.0 and by_grade.loc["speculation", "hit_rate"] == 0.0
    by_rep = press.summarize_claims(claims, "reporter", min_claims=1)
    assert by_rep.iloc[0]["reporter"] == "김기자" and by_rep.iloc[0]["hits"] == 1
