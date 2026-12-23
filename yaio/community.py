"""유저 대 모델 예측 대결(FA 계약 예측·보상선수 팬 투표)과 KBO 커뮤니티 게시판.

저장소는 표준 라이브러리 sqlite3(data/raw/community.db, 커밋 제외)를 쓴다.
- FA 계약 예측: 팬들이 미계약(또는 계약 전) 선수의 예상 연수와 총액을 제출하면 중앙값(팬 예상)을 내어
  YAIO 모델의 계약 전 예상과 나란히 보여 주고, data/raw/crowd_predictions.csv와 동기화해 파이프라인 성적표(yaio/crowd.py)에도 반영한다.
- 보상선수 팬 투표: 보상선수가 아직 정해지지 않은 이적 건에 대해 후보 투표를 받아 팬 득표 순위와 모델 확률 순위를 견준다.
- 커뮤니티 게시판: 주제(FA 판정 토론·구단 이야기·규정/기록·가상 스토브리그 공유)와 응원 구단 태그별 글·댓글·추천을 다루며,
  가상 스토브리그 시뮬레이션 결과를 글에 바로 첨부해 공유할 수 있다.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd

from . import crowd
from .data import RAW_DIR
from .tools import DIR as PROCESSED_DIR, _num, _pct, _won

DB_PATH = RAW_DIR / "community.db"
CROWD_CSV = RAW_DIR / "crowd_predictions.csv"
CATEGORIES = ("FA 판정 토론", "구단 이야기", "규정·기록", "가상 스토브리그 공유", "자유")
CLUBS = ("전체", "KIA", "LG", "KT", "SSG", "NC", "삼성", "두산", "롯데", "한화", "키움")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS fa_predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    fa_year INTEGER NOT NULL,
    player_id TEXT NOT NULL,
    nickname TEXT NOT NULL,
    years REAL NOT NULL,
    total REAL NOT NULL,
    submitted_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS comp_votes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    fa_year INTEGER NOT NULL,
    fa_player_id TEXT NOT NULL,
    candidate TEXT NOT NULL,
    nickname TEXT NOT NULL,
    submitted_at TEXT NOT NULL,
    UNIQUE(fa_year, fa_player_id, nickname)
);
CREATE TABLE IF NOT EXISTS posts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    category TEXT NOT NULL,
    team TEXT NOT NULL,
    title TEXT NOT NULL,
    author TEXT NOT NULL,
    body TEXT NOT NULL,
    scenario_json TEXT NOT NULL DEFAULT '',
    likes INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS comments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    post_id INTEGER NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
    author TEXT NOT NULL,
    body TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


def _connect(db_path: Path = DB_PATH) -> sqlite3.Connection:
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.executescript(_SCHEMA)
    return conn


def _clean_str(value: str, field: str, min_len: int = 1, max_len: int = 200) -> str:
    text = str(value or "").strip()
    if len(text) < min_len or len(text) > max_len:
        raise ValueError(f"{field} 길이는 {min_len}~{max_len}자여야 한다.")
    return text


def sync_crowd_csv(db_path: Path = DB_PATH, csv_path: Path = CROWD_CSV) -> pd.DataFrame:
    """DB에 쌓인 팬 FA 예측을 crowd_predictions.csv 형식으로 내보내고 기존 CSV 행과 합친다."""
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT fa_year, player_id, nickname AS user, years, total, substr(submitted_at, 1, 10) AS submitted_at "
            "FROM fa_predictions ORDER BY id ASC"
        ).fetchall()
    db_df = pd.DataFrame([dict(r) for r in rows], columns=["fa_year", "player_id", "user", "years", "total", "submitted_at"])
    csv_path = Path(csv_path)
    if csv_path.exists():
        old_df = pd.read_csv(csv_path, encoding="utf-8-sig")
        merged = pd.concat([old_df, db_df], ignore_index=True).drop_duplicates(
            subset=["fa_year", "player_id", "user", "years", "total", "submitted_at"], keep="last"
        )
    else:
        merged = db_df
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(csv_path, index=False, encoding="utf-8-sig")
    return merged


def submit_fa_prediction(player: str, years: int, total: float, nickname: str,
                         db_path: Path = DB_PATH, processed_dir: Path = PROCESSED_DIR,
                         csv_path: Path = CROWD_CSV) -> dict:
    """팬 한 명의 미계약 FA 계약 예측을 저장하고 최신 중앙값 요약을 돌려준다."""
    nick = _clean_str(nickname, "닉네임", 1, 24)
    if not (1 <= int(years) <= 10) or not (0.5 <= float(total) <= 600):
        raise ValueError("예상 계약 연수는 1~10년, 예상 총액은 0.5~600억 원 사이여야 한다.")
    features = pd.read_csv(Path(processed_dir) / "fa_features.csv", encoding="utf-8-sig")
    year = int(features.fa_year.max())
    market = features[features.fa_year == year]
    matched = market[(market.player_id == player) | (market.player_id.str.split("_").str[0] == player.strip())]
    if matched.empty:
        raise ValueError(f"{year} FA 시장에서 '{player}' 선수를 찾지 못했다.")
    target = matched.iloc[0]
    if pd.notna(target.total):
        raise ValueError(f"'{target.player_id.split('_')[0]}' 선수는 이미 계약이 발표되어 예측을 받지 않는다.")

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with _connect(db_path) as conn:
        conn.execute(
            "INSERT INTO fa_predictions (fa_year, player_id, nickname, years, total, submitted_at) VALUES (?, ?, ?, ?, ?, ?)",
            (year, target.player_id, nick, float(years), float(total), now),
        )
        conn.commit()
    sync_crowd_csv(db_path=db_path, csv_path=csv_path)
    return fa_battle_board(db_path=db_path, processed_dir=processed_dir, csv_path=csv_path)


def fa_battle_board(db_path: Path = DB_PATH, processed_dir: Path = PROCESSED_DIR, csv_path: Path = CROWD_CSV) -> dict:
    """미계약 FA에 대한 '팬 집단지성(중앙값) vs YAIO 모델 예상' 현황과 과거 성적 대결표를 돌려준다."""
    features = pd.read_csv(Path(processed_dir) / "fa_features.csv", encoding="utf-8-sig")
    unsigned = pd.read_csv(Path(processed_dir) / "fa_unsigned.csv", encoding="utf-8-sig")
    verdicts = pd.read_csv(Path(processed_dir) / "fa_verdicts.csv", encoding="utf-8-sig")
    year = int(features.fa_year.max())
    all_votes = sync_crowd_csv(db_path=db_path, csv_path=csv_path)

    live_consensus = crowd.consensus(all_votes, min_votes=1)
    live_map = live_consensus[live_consensus.fa_year == year].set_index("player_id") if len(live_consensus) else pd.DataFrame()
    waiting_ids = set(features[(features.fa_year == year) & features.total.isna()].player_id)
    waiting = unsigned[(unsigned.fa_year == year) & unsigned.player_id.isin(waiting_ids)]

    board = []
    for row in waiting.sort_values("total_expected", ascending=False).itertuples():
        has_fan = row.player_id in live_map.index
        votes = int(live_map.loc[row.player_id, "votes"]) if has_fan else 0
        fan_text = (
            f"{live_map.loc[row.player_id, 'crowd_years']:g}년 {_won(live_map.loc[row.player_id, 'crowd_total'])}"
            if has_fan else "예측 대기 중"
        )
        board.append({
            "player_id": row.player_id,
            "선수": row.player_id.split("_")[0],
            "예측 WAR": _num(row.proj_war),
            "YAIO 모델 예상": f"{row.term_expected:.0f}년 {_won(row.total_expected)}",
            "모델 80% 범위": f"{_won(row.total_low)}~{_won(row.total_high)}" if pd.notna(row.total_low) else "",
            "팬 예상(중앙값)": fan_text,
            "참여 인원": f"{votes}명" + (f" (공식 집계까지 {crowd.MIN_VOTES - votes}명 남음)" if 0 < votes < crowd.MIN_VOTES else ""),
        })

    official_consensus = crowd.consensus(all_votes, min_votes=crowd.MIN_VOTES)
    duel_report = crowd.scorecard(official_consensus, verdicts)
    duels = [
        {"시장": int(r.fa_year), "비교 계약 수": int(r.contracts), "팬 중앙값 오차(MAPE)": _pct(r.mape_crowd),
         "YAIO 모델 오차(MAPE)": _pct(r.mape_model), "팬 연수 적중률": _pct(r.hit_term_crowd)}
        for r in duel_report.itertuples()
    ]
    return {
        "FA 시장": year,
        "공식 집계 기준": f"선수당 {crowd.MIN_VOTES}명 이상 참여 시 보고서 성적표에 반영",
        "미계약 선수 대결": board,
        "누적 성적 대결": duels,
    }


def submit_comp_vote(fa_player: str, candidate: str, nickname: str,
                     db_path: Path = DB_PATH, processed_dir: Path = PROCESSED_DIR) -> dict:
    """보상선수 미정 이적 건에 대한 팬 지명 투표를 저장한다(닉네임당 1표, 다시 투표하면 갱신)."""
    nick = _clean_str(nickname, "닉네임", 1, 24)
    cand = _clean_str(candidate, "보상선수 후보", 1, 24)
    open_path = Path(processed_dir) / "compensation_open.csv"
    if not open_path.exists():
        raise ValueError("현재 진행 중인 보상선수 예측 대상 이적이 없다.")
    open_df = pd.read_csv(open_path, encoding="utf-8-sig")
    matched = open_df[(open_df.player_id == fa_player) | (open_df.player_id.str.split("_").str[0] == fa_player.strip())]
    if matched.empty:
        raise ValueError(f"'{fa_player}' 이적 건은 현재 보상선수 투표 대상이 아니다.")
    year = int(matched.fa_year.iloc[0])
    fa_pid = matched.player_id.iloc[0]
    valid_candidates = {cid.split("_")[0] for cid in matched.candidate}
    if cand not in valid_candidates:
        raise ValueError(f"후보 명단에 없는 선수다: {cand}")

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with _connect(db_path) as conn:
        conn.execute(
            "INSERT INTO comp_votes (fa_year, fa_player_id, candidate, nickname, submitted_at) VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(fa_year, fa_player_id, nickname) DO UPDATE SET candidate=excluded.candidate, submitted_at=excluded.submitted_at",
            (year, fa_pid, cand, nick, now),
        )
        conn.commit()
    return comp_battle_board(db_path=db_path, processed_dir=processed_dir)


def comp_battle_board(db_path: Path = DB_PATH, processed_dir: Path = PROCESSED_DIR) -> dict:
    """미정 보상선수 사건별 YAIO 모델 확률 순위와 팬 투표 득표율을 나란히 돌려준다."""
    open_path = Path(processed_dir) / "compensation_open.csv"
    if not open_path.exists():
        return {"사건": []}
    open_df = pd.read_csv(open_path, encoding="utf-8-sig")
    with _connect(db_path) as conn:
        votes_rows = conn.execute("SELECT fa_year, fa_player_id, candidate, COUNT(*) AS cnt FROM comp_votes GROUP BY 1, 2, 3").fetchall()
    vote_map = {(r["fa_year"], r["fa_player_id"], r["candidate"]): r["cnt"] for r in votes_rows}

    cases = []
    for (year, fa_pid, prev_team, new_team), group in open_df.groupby(["fa_year", "player_id", "prev_team", "new_team"], sort=False):
        total_votes = sum(cnt for (y, p, _), cnt in vote_map.items() if y == int(year) and p == fa_pid)
        candidates = []
        for row in group.itertuples():
            cname = row.candidate.split("_")[0]
            cnt = vote_map.get((int(year), fa_pid, cname), 0)
            share = f"{cnt / total_votes:.0%} ({cnt}표)" if total_votes > 0 else "0표"
            candidates.append({
                "모델 순위": int(row.order),
                "후보 선수": cname,
                "포지션": "투수" if row.pitcher else "야수",
                "나이": int(row.age),
                "예측 WAR": _num(row.proj_war, 2),
                "모델 확률": f"{row.prob:.1%}",
                "팬 득표": share,
            })
        cases.append({
            "fa_player_id": fa_pid,
            "FA 선수": fa_pid.split("_")[0],
            "이적": f"{prev_team} → {new_team}",
            "보호선수 수": int(group.protected.iloc[0]),
            "총 투표 수": total_votes,
            "후보": candidates,
        })
    return {"사건": cases}


def create_post(category: str, team: str, title: str, author: str, body: str,
                scenario: dict | None = None, db_path: Path = DB_PATH) -> dict:
    """커뮤니티 게시글을 등록한다. 가상 스토브리그 시뮬레이션 결과(scenario)를 첨부할 수 있다."""
    cat = category if category in CATEGORIES else "자유"
    club = team if team in CLUBS else "전체"
    clean_title = _clean_str(title, "제목", 2, 120)
    clean_author = _clean_str(author, "작성자", 1, 24)
    clean_body = _clean_str(body, "본문", 2, 4000)
    scenario_str = json.dumps(scenario, ensure_ascii=False) if scenario else ""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with _connect(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO posts (category, team, title, author, body, scenario_json, likes, created_at) VALUES (?, ?, ?, ?, ?, ?, 0, ?)",
            (cat, club, clean_title, clean_author, clean_body, scenario_str, now),
        )
        post_id = int(cur.lastrowid)
        conn.commit()
    return get_post(post_id, db_path=db_path)


def list_posts(category: str = "", team: str = "", q: str = "", limit: int = 30, db_path: Path = DB_PATH) -> dict:
    """조건에 맞는 게시글 목록(댓글 수 포함)을 최신순으로 돌려준다."""
    clauses, params = [], []
    if category and category != "전체":
        clauses.append("p.category = ?")
        params.append(category)
    if team and team != "전체":
        clauses.append("p.team = ?")
        params.append(team)
    if q and q.strip():
        clauses.append("(p.title LIKE ? OR p.body LIKE ? OR p.author LIKE ?)")
        like = f"%{q.strip()}%"
        params.extend([like, like, like])
    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    sql = (
        "SELECT p.id, p.category, p.team, p.title, p.author, p.likes, p.created_at, "
        "(p.scenario_json != '') AS has_scenario, COUNT(c.id) AS comment_count "
        f"FROM posts p LEFT JOIN comments c ON c.post_id = p.id {where} "
        "GROUP BY p.id ORDER BY p.id DESC LIMIT ?"
    )
    params.append(min(max(int(limit), 1), 100))
    with _connect(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    return {
        "분류 목록": list(CATEGORIES),
        "구단 목록": list(CLUBS),
        "게시글": [
            {"번호": r["id"], "분류": r["category"], "구단": r["team"], "제목": r["title"], "작성자": r["author"],
             "추천": r["likes"], "댓글": r["comment_count"], "시뮬레이션 첨부": bool(r["has_scenario"]), "작성일": r["created_at"]}
            for r in rows
        ],
    }


def get_post(post_id: int, db_path: Path = DB_PATH) -> dict:
    with _connect(db_path) as conn:
        row = conn.execute("SELECT * FROM posts WHERE id = ?", (int(post_id),)).fetchone()
        if row is None:
            raise KeyError(f"{post_id}번 게시글이 없다.")
        comments = conn.execute("SELECT id, author, body, created_at FROM comments WHERE post_id = ? ORDER BY id ASC", (int(post_id),)).fetchall()
    scenario = json.loads(row["scenario_json"]) if row["scenario_json"] else None
    return {
        "번호": row["id"],
        "분류": row["category"],
        "구단": row["team"],
        "제목": row["title"],
        "작성자": row["author"],
        "본문": row["body"],
        "추천": row["likes"],
        "작성일": row["created_at"],
        "시뮬레이션": scenario,
        "댓글": [{"번호": c["id"], "작성자": c["author"], "내용": c["body"], "작성일": c["created_at"]} for c in comments],
    }


def add_comment(post_id: int, author: str, body: str, db_path: Path = DB_PATH) -> dict:
    clean_author = _clean_str(author, "작성자", 1, 24)
    clean_body = _clean_str(body, "댓글", 1, 1000)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with _connect(db_path) as conn:
        exists = conn.execute("SELECT 1 FROM posts WHERE id = ?", (int(post_id),)).fetchone()
        if exists is None:
            raise KeyError(f"{post_id}번 게시글이 없다.")
        conn.execute("INSERT INTO comments (post_id, author, body, created_at) VALUES (?, ?, ?, ?)",
                     (int(post_id), clean_author, clean_body, now))
        conn.commit()
    return get_post(post_id, db_path=db_path)


def like_post(post_id: int, db_path: Path = DB_PATH) -> dict:
    with _connect(db_path) as conn:
        cur = conn.execute("UPDATE posts SET likes = likes + 1 WHERE id = ?", (int(post_id),))
        if cur.rowcount == 0:
            raise KeyError(f"{post_id}번 게시글이 없다.")
        conn.commit()
    return get_post(post_id, db_path=db_path)
