import pandas as pd
import pytest

from yaio import rumors, tracker

NAMES = ["홍길동", "임꺽정", "정훈"]


@pytest.mark.parametrize("title, expected", [
    ("홍길동, 한화행 유력", {"홍길동": ["한화"]}),
    ("기아·엘지, 홍길동 영입전", {"홍길동": ["KIA", "LG"]}),  # 별칭은 구단 이름으로 바꾼다
    ("kt 떠나는 홍길동, 랜더스와 접촉", {"홍길동": ["KT", "SSG"]}),
    ("홍길동 '100억설', LG 임꺽정 넘어서나", {"홍길동": [], "임꺽정": []}),  # 구단 바로 뒤의 이름은 소속 표기라 세지 않는다
    ("두산홍길동 잔류할까", {"홍길동": []}),
    ("FA 시장 개막, 최대어는 어디로", {}),
    ("김정훈 영입한 롯데", {}),  # 두 글자 이름은 다른 이름의 일부면 찾지 않는다
    ("롯데, 정훈과 재계약", {"정훈": ["롯데"]}),
])
def test_mentions_finds_players_and_the_clubs_named_with_them(title, expected):
    assert tracker.mentions(title, NAMES) == expected


def articles(rows):
    return pd.DataFrame(rows, columns=["date", "title", "label"]).assign(press="가나일보", url="https://example.com/1")


def test_link_drops_the_old_club_when_the_title_says_the_player_is_leaving():
    links = tracker.link(articles([("2026-12-01", "홍길동, 두산과 결별 수순… 한화가 부른다", "sourced"),
                                   ("2026-12-02", "홍길동, 두산과 두 번째 만남", "sourced"),
                                   ("2026-12-03", "FA 시장 중간 점검", "mention")]), {"홍길동": "두산", "임꺽정": "LG"})
    assert links.teams.tolist() == [["한화"], ["두산"]] and links.player.tolist() == ["홍길동", "홍길동"]


def test_scores_weigh_grade_and_recency():
    links = tracker.link(articles([
        ("2026-12-15", "홍길동, 한화와 만났다", "sourced"),      # 오늘: 1
        ("2026-12-01", "홍길동 한화행 유력", "speculation"),     # 14일 전: 0.5 × 0.5
        ("2026-12-15", "홍길동이 돌아본 한화전", "mention"),      # 단순 언급: 0
        (None, "홍길동, 한화 제안 받았다", "sourced"),           # 날짜가 없으면 세지 않는다
        ("2026-12-15", "KBO, 두산 임꺽정·홍길동 등 FA 공시", "official"),  # 공식 발표: 0
    ]), {"홍길동": "두산"})
    score = tracker.scores(links, "2026-12-15")
    assert score.to_dict() == {("홍길동", "두산"): 0.0, ("홍길동", "한화"): 1.25}


def test_index_mixes_fit_with_scores_and_equals_fit_without_articles():
    fit = pd.DataFrame({"player": ["홍길동"] * 3 + ["임꺽정"] * 2, "team": ["두산", "한화", "LG", "LG", "KT"], "fit": [0.6, 0.3, 0.1, 0.7, 0.3]})
    score = pd.Series({("홍길동", "한화"): 2.0}).rename_axis(["player", "team"]).rename("score")
    board = tracker.index(fit, score, prior=2.0).set_index(["player", "team"])
    assert board["index"].round(4).to_dict() == {("홍길동", "두산"): 0.3, ("홍길동", "한화"): 0.65, ("홍길동", "LG"): 0.05,
                                                  ("임꺽정", "LG"): 0.7, ("임꺽정", "KT"): 0.3}
    assert board.groupby("player")["index"].sum().round(9).tolist() == [1.0, 1.0]


def test_run_grades_tracked_titles_and_builds_the_board(tmp_path, monkeypatch):
    monkeypatch.setattr(rumors, "MODEL_DIR", tmp_path)  # 학습한 모델이 없으면 키워드 규칙으로 등급을 매긴다
    fit = pd.DataFrame({"fa_year": 2027, "player_id": "홍길동_19900101", "prev_team": "두산", "team": ["두산", "한화", "LG"], "prob": [0.6, 0.3, 0.1]})
    market = pd.DataFrame({"fa_year": [2027, 2027, 2026], "player_id": ["홍길동_19900101", "임꺽정_19910101", "옛선수_19800101"], "prev_team": ["두산", "LG", "SK"]})
    monkeypatch.setattr(tracker, "load", lambda name, data_dir: market)
    assert tracker.run(fit, tmp_path) == {} and tracker.read_tracked(tmp_path).empty  # 기사 파일이 없다
    (tmp_path / "rumors").mkdir()
    pd.DataFrame([dict(date="2026-12-15", press="가나일보", title="[단독] 한화, 홍길동에 4년 제안", url="https://example.com/1"),
                  dict(date="2026-12-12", press="", title="LG 임꺽정 보낸 구단들, 홍길동은 어디로", url=""),  # 같은 시장 FA의 소속 표기는 세지 않는다
                  dict(date="2026-12-10", press="", title="홍길동이 돌아본 지난 시즌", url="")]).to_csv(tmp_path / tracker.TRACKED_FILE, index=False)
    results = tracker.run(fit, tmp_path, today="2026-12-15")
    found = results["rumor_articles"]
    assert found.label.tolist() == ["sourced", "speculation", "mention"] and found.teams.tolist() == ["한화", "", ""]
    assert found.date.is_monotonic_decreasing and set(found.player) == {"홍길동"}  # 계약한 선수(임꺽정)의 줄은 만들지 않는다
    board = results["rumor_tracker"].set_index("team")
    assert board["index"].round(4).to_dict() == {"두산": 0.4, "한화": 0.5333, "LG": 0.0667} and set(board.as_of) == {"2026-12-15"}
    assert tracker.run(fit.iloc[:0], tmp_path) == {}
