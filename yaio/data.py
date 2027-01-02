"""data/raw의 CSV를 읽는다. 파일 형식은 data/README.md를 따른다."""

import re
from pathlib import Path

import pandas as pd

RAW_DIR = Path("data/raw")

COLUMNS = {
    name: header.split(",")
    for name, header in {
        "players": "player_id,name,birth_date,note",
        "fa_contracts": "fa_year,player_id,fa_grade,fa_type,position,prev_team,new_team,result,signed_date,"
        "years,option_years,total,signing_bonus,salary,incentive,prev_salary,prev_salary_url,source_url,note",
        "batting_seasons": "season,player_id,team,pos,g,pa,ab,r,h,doubles,triples,hr,rbi,sb,cs,bb,ibb,hbp,so,gdp,sh,sf",
        "pitching_seasons": "season,player_id,team,g,gs,w,l,sv,hld,ip,tbf,h,hr,bb,ibb,hbp,so,r,er",
        "team_seasons": "season,team,g,w,l,d,rs,ra,pa,ab,h,doubles,triples,hr,sb,cs,bb,ibb,hbp,so,sh,sf,"
        "ip,p_h,p_hr,p_bb,p_hbp,p_so,er",
        "crowd_predictions": "fa_year,player_id,user,years,total,submitted_at",
        "fa_absences": "season,player_id,evidence",
        "fa_terms": "fa_year,player_id,effective_years,effective_total,evidence",
    }.items()
}

# 없어도 되는 파일. 없으면 빈 표로 읽는다.
OPTIONAL = {"crowd_predictions", "fa_absences", "fa_terms"}

# 숫자가 아닌 컬럼. ip는 "123 1/3" 같은 표기라서 따로 푼다.
TEXT_COLUMNS = {
    "player_id", "name", "birth_date", "note", "fa_grade", "fa_type", "position", "prev_team", "new_team",
    "result", "signed_date", "source_url", "prev_salary_url", "team", "pos", "ip", "user", "submitted_at", "evidence",
}

_IP = re.compile(r"(\d+)(?:\.([012])| ([12])/3)?|([12])/3")


def parse_ip(text: str) -> float:
    """'123 1/3'이나 '123.1'(.1은 ⅓, .2는 ⅔)을 이닝 수로 바꾼다."""
    match = _IP.fullmatch(text.strip())
    if not match:
        raise ValueError(f"이닝 표기가 아니다: {text!r}")
    whole, dot, fraction, bare = match.groups()
    return int(whole or 0) + int(dot or fraction or bare or 0) / 3


def read_raw(name: str, data_dir=RAW_DIR) -> pd.DataFrame:
    """입력한 글자 그대로 읽는다. 빈칸은 빈 문자열이다. 검산용."""
    return pd.read_csv(Path(data_dir) / f"{name}.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")


def load(name: str, data_dir=RAW_DIR) -> pd.DataFrame:
    """분석용으로 읽는다. 숫자 컬럼은 숫자, 빈칸은 NaN, ip는 이닝 수다."""
    if name in OPTIONAL and not (Path(data_dir) / f"{name}.csv").exists():
        return pd.DataFrame({column: pd.Series(dtype=object if column in TEXT_COLUMNS else float) for column in COLUMNS[name]})
    df = pd.read_csv(
        Path(data_dir) / f"{name}.csv",
        dtype={column: str for column in TEXT_COLUMNS},
        keep_default_na=False,
        na_values=[""],
        encoding="utf-8-sig",
    )
    for column in df.columns:
        if column == "ip":
            df[column] = df[column].map(parse_ip, na_action="ignore").astype(float)
        elif column not in TEXT_COLUMNS:
            df[column] = pd.to_numeric(df[column])
    if name in ("batting_seasons", "team_seasons"):
        from .plate import attach_interference
        df = attach_interference(df, name, data_dir)
    if name == "team_seasons":
        from .batting_center import attach_adjustments
        return attach_adjustments(df, data_dir)
    if name == "batting_seasons":
        from .positions import attach_positions
        return attach_positions(df, data_dir)
    return df
