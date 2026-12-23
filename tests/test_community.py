"""유저 대 모델 예측 대결(FA 예측·보상선수 투표)과 커뮤니티 게시판 테스트."""
import pandas as pd
import pytest

from yaio import community


def test_fa_prediction_syncs_csv_and_builds_battle_board(tmp_path, processed):
    db = tmp_path / "community.db"
    csv_path = tmp_path / "crowd_predictions.csv"
    features = pd.read_csv(processed / "fa_features.csv")
    waiting = features[(features.fa_year == 2027) & features.total.isna()].iloc[0]
    pname = waiting.player_id.split("_")[0]

    for idx, (yrs, tot) in enumerate([(3, 25.0), (4, 30.0), (4, 35.0)], 1):
        board = community.submit_fa_prediction(pname, yrs, tot, f"팬{idx}", db_path=db, processed_dir=processed, csv_path=csv_path)

    row = next(item for item in board["미계약 선수 대결"] if item["선수"] == pname)
    assert row["팬 예상(중앙값)"] == "4년 30억"
    assert row["참여 인원"] == "3명"
    saved = pd.read_csv(csv_path)
    assert len(saved) == 3

    signed = features[(features.fa_year == 2027) & features.total.notna()].iloc[0]
    with pytest.raises(ValueError, match="이미 계약"):
        community.submit_fa_prediction(signed.player_id.split("_")[0], 4, 50.0, "팬1", db_path=db, processed_dir=processed, csv_path=csv_path)


def test_compensation_vote_updates_on_same_nickname(tmp_path):
    db = tmp_path / "community.db"
    proc = tmp_path / "processed"
    proc.mkdir()
    pd.DataFrame([
        {"fa_year": 2027, "player_id": "박동원_19900407", "prev_team": "LG", "new_team": "두산", "protected": 25,
         "order": 1, "candidate": "양재훈_20030501", "age": 24, "pitcher": 1, "proj_war": 0.4, "prob": 0.07},
        {"fa_year": 2027, "player_id": "박동원_19900407", "prev_team": "LG", "new_team": "두산", "protected": 25,
         "order": 2, "candidate": "윤태호_20040101", "age": 23, "pitcher": 1, "proj_war": 0.3, "prob": 0.068},
    ]).to_csv(proc / "compensation_open.csv", index=False, encoding="utf-8-sig")

    community.submit_comp_vote("박동원", "양재훈", "엘지팬", db_path=db, processed_dir=proc)
    board = community.submit_comp_vote("박동원", "윤태호", "엘지팬", db_path=db, processed_dir=proc)  # 같은 닉네임 재투표 → 변경
    case = board["사건"][0]
    assert case["총 투표 수"] == 1
    assert case["후보"][1]["팬 득표"] == "100% (1표)"


def test_community_posts_comments_likes_and_scenario_attachment(tmp_path):
    db = tmp_path / "community.db"
    created = community.create_post(
        category="가상 스토브리그 공유",
        team="한화",
        title="한화 포수 잔류 시나리오 돌려봤다",
        author="이글스팬",
        body="최재훈 2년 10억 잔류 시 포스트시즌 확률 유지",
        scenario={"FA 시장": 2027, "계약 평가": [{"선수": "최재훈", "판정": "적정"}]},
        db_path=db,
    )
    pid = created["번호"]
    assert created["시뮬레이션"]["FA 시장"] == 2027

    community.add_comment(pid, "지나가던팬", "적정가 범위 안이네요", db_path=db)
    liked = community.like_post(pid, db_path=db)
    assert liked["추천"] == 1 and len(liked["댓글"]) == 1

    listed = community.list_posts(team="한화", q="시나리오", db_path=db)
    assert len(listed["게시글"]) == 1 and listed["게시글"][0]["시뮬레이션 첨부"] is True
