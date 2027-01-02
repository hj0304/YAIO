"""검증한 KBO 수비 아웃과 전체 경기 선발 명단으로 리그 전원의 출장량 표를 생성한다."""

import json
from pathlib import Path

import pandas as pd

from yaio.data import RAW_DIR, read_raw
from yaio.positions import FIELD, validate_usage


def dh_starts(year, folder, hitters):
    log = read_raw(f"{year}_log", folder)
    starters = log[log.DH.eq("True")].copy()
    if starters.duplicated(["game", "club"]).any():
        raise ValueError(f"{year} 지명타자 선발 중복")
    # FA 선수는 일자별 검증에서 확정한 경기·구단·타순표 행 번호로 연결한다.
    matched = read_raw(f"{year}_players", folder)
    keys = ["game", "club", "line"]
    starters = starters.merge(
        matched.loc[matched.DH.eq("True"), keys + ["pid"]],
        on=keys,
        how="left",
        validate="one_to_one",
    )
    by_name = hitters.groupby("선수명").pid.agg(list)
    by_team = hitters.groupby(["선수명", "팀명"]).pid.agg(list)
    # 같은 팀 동명이인. 개인 일자별 타격표와 박스스코어의 타수·안타·타점·득점·누적 타율로 확인.
    same_club = {
        ("2008", "김재현"): "94107",
        ("2008", "전준호"): "91511",
        ("2025", "김태훈"): "65040",
        ("2025", "이주형"): "50167",
        ("2026", "이주형"): "50167",
    }
    for i, x in starters[starters.pid.isna()].iterrows():
        options = by_name[x["name"]]
        if len(options) > 1:
            options = by_team[x["name"], x.club]
        if len(options) == 1:
            pid = options[0]
        elif x["name"] == "이병규" and x.club == "LG":
            # 97109 선수 기록은 이미 위에서 모두 연결했다.
            pid = "76100"
        elif x["name"] == "이주형" and x.game[:8] in ("20250629", "20250701"):
            pid = "51302"
        else:
            pid = same_club[year, x["name"]]
        if pid not in options:
            raise ValueError((x.game, x["name"], pid))
        starters.at[i, "pid"] = pid
    return starters.groupby("pid").size()


def build(raw=RAW_DIR):
    root = Path(raw) / "official_review"
    folder = root / "position"
    defenders = read_raw("defense", folder)
    defenders = defenders[defenders.position != "P"].copy()
    defenders["outs"] = defenders.outs.astype(int)
    outs = defenders.pivot(index=["season", "pid"], columns="position", values="outs")
    ids = read_raw("ids", root).set_index("pid").id
    teams = read_raw("team_seasons", raw)
    parts = []
    for year in sorted(teams.season.unique()):
        hitters = pd.DataFrame(
            json.loads(
                (root / "kbo" / f"{year}_HitterBasic_Basic1.json").read_text("utf8")
            )
        )
        frames = (
            hitters.set_index("pid")[["G"]].rename(columns={"G": "games"}).astype(int)
        )
        frames["DH"] = dh_starts(year, folder, hitters)
        yearly = outs.loc[year]
        if not yearly.index.isin(frames.index).all():
            raise ValueError((year, yearly.index.difference(frames.index)))
        frames = frames.join(yearly[list(FIELD)]).fillna(0).astype(int)
        frames["player_id"] = ids.reindex(frames.index).fillna("")
        parts.append(frames.assign(season=int(year)).reset_index())
    usage = pd.concat(parts, ignore_index=True)
    validate_usage(usage, teams)
    target = read_raw("position_audit", folder)
    check = target.merge(
        usage.assign(season=usage.season.astype(str)),
        on=["season", "pid", "player_id"],
        validate="one_to_one",
    )
    if (
        len(check) != len(target)
        or not (check.DH == check.DH_GS.astype(int)).all()
        or not (check[list(FIELD)].sum(axis=1) == check.outs.astype(int)).all()
    ):
        raise ValueError("기존 검증 원장과 불일치")
    return usage


if __name__ == "__main__":
    usage = build()
    print(f"{len(usage)}개 선수 시즌, DH 선발 {usage.DH.sum()}경기")
    usage.to_csv(RAW_DIR / "position_usage.csv", index=False, encoding="utf-8-sig")
