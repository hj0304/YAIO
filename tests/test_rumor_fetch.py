"""루머 자동 수집기(Naver JSON / Google News RSS 파싱, 중복 제거, 필터링) 테스트."""
import pandas as pd

from yaio import rumor_fetch


def test_parse_naver_json_cleans_html_tags_and_maps_press():
    payload = {
        "items": [
            {
                "title": "[단독] <b>한화</b>, FA <b>최재훈</b>과 2차 협상 돌입 &quot;긍정적&quot;",
                "originallink": "https://www.osen.co.kr/article/G1112450001",
                "link": "https://n.news.naver.com/sports/kbo/article/109/0005000001",
                "pubDate": "Mon, 21 Dec 2026 14:20:00 +0900",
            }
        ]
    }
    rows = rumor_fetch.parse_naver_json(payload)
    assert rows == [{
        "date": "2026-12-21",
        "press": "OSEN",
        "title": '[단독] 한화, FA 최재훈과 2차 협상 돌입 "긍정적"',
        "url": "https://www.osen.co.kr/article/G1112450001",
    }]


def test_parse_google_rss_strips_press_suffix():
    xml = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel>
      <item>
        <title>두산 박치국 FA 잔류 협상 속도는? - 스포티비뉴스</title>
        <link>https://news.google.com/rss/articles/abc123</link>
        <pubDate>Sun, 20 Dec 2026 09:00:00 GMT</pubDate>
        <source url="https://www.spotvnews.co.kr">스포티비뉴스</source>
      </item>
    </channel></rss>"""
    rows = rumor_fetch.parse_google_rss(xml)
    assert rows[0]["press"] == "스포티비뉴스"
    assert rows[0]["title"] == "두산 박치국 FA 잔류 협상 속도는?"
    assert rows[0]["date"] == "2026-12-20"


def test_merge_articles_deduplicates_and_filters_irrelevant_items():
    existing = pd.DataFrame([{"date": "2026-12-19", "press": "OSEN", "title": "한화 최재훈 FA 협상 진행 중", "url": "https://a.com/1"}])
    incoming = [
        {"date": "2026-12-19", "press": "OSEN", "title": "한화, 최재훈 FA 협상 진행 중!", "url": "https://a.com/dup"},  # 구두점만 다른 중복
        {"date": "2026-12-20", "press": "스타뉴스", "title": "박치국 두산과 FA 잔류 교감", "url": "https://b.com/2"},
        {"date": "2026-12-20", "press": "일반경제", "title": "최재훈 동명이인 배우 드라마 출연", "url": "https://c.com/3"},  # 야구 무관
    ]
    merged, added = rumor_fetch.merge_articles(existing, incoming, player_names=["최재훈", "박치국"])
    assert added == 1 and len(merged) == 2
    assert merged.iloc[0]["title"] == "박치국 두산과 FA 잔류 교감"


def test_collect_uses_injected_fetcher_and_writes_tracked_csv(tmp_path):
    pd.DataFrame([
        {"fa_year": 2027, "player_id": "최재훈_19890827", "fa_grade": "B", "fa_type": "재자격", "position": "C",
         "prev_team": "한화", "new_team": None, "result": "미계약", "signed_date": None, "years": None,
         "option_years": None, "total": None, "signing_bonus": None, "salary": None, "incentive": None,
         "prev_salary": 6.0, "prev_salary_url": None, "source_url": None, "note": None}
    ]).to_csv(tmp_path / "fa_contracts.csv", index=False, encoding="utf-8-sig")

    fake_fetcher = lambda q, n: [{"date": "2026-12-22", "press": "MK스포츠", "title": f"{q} 잔류 협상 임박", "url": "https://mksports.co.kr/1"}]
    summary = rumor_fetch.collect(source="rss", data_dir=tmp_path, fetcher=fake_fetcher)
    assert summary["players"] == ["최재훈"] and summary["added"] == 1
    saved = pd.read_csv(tmp_path / "rumors" / "tracked.csv")
    assert len(saved) == 1 and saved.iloc[0]["press"] == "MK스포츠"
