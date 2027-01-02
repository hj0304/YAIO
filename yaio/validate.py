"""data/raw 입력값을 검산한다. 실행: python -m yaio.validate [폴더]"""

import math
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd

from .data import COLUMNS, OPTIONAL, RAW_DIR, TEXT_COLUMNS, parse_ip, read_raw
from .league import BATTING_TOTALS, PITCHING_TOTALS

ERROR = "오류"  # 고쳐야 하는 값
CHECK = "확인"  # 틀렸을 수 있으니 원본과 대조할 값

POSITIONS = {"C", "1B", "2B", "3B", "SS", "LF", "CF", "RF", "DH"}
ALLOWED = {
    ("fa_contracts", "fa_grade"): {"A", "B", "C"},
    ("fa_contracts", "fa_type"): {"신규", "재자격", "자격유지"},
    ("fa_contracts", "position"): POSITIONS | {"SP", "RP"},
    ("fa_contracts", "result"): {"잔류", "이적", "사인앤트레이드", "미계약"},
    ("batting_seasons", "pos"): POSITIONS,
}
REQUIRED = {
    "players": ["player_id", "name", "birth_date"],
    "fa_contracts": ["fa_year", "player_id", "prev_team", "result"],
    "batting_seasons": ["season", "player_id", "team"],
    "pitching_seasons": ["season", "player_id", "team"],
    "team_seasons": ["season", "team"],
    "crowd_predictions": ["fa_year", "player_id", "user", "years", "total"],
    "fa_absences": COLUMNS["fa_absences"],
    "fa_terms": COLUMNS["fa_terms"],
}
KEYS = {
    "players": ["player_id"],
    "fa_contracts": ["fa_year", "player_id"],
    "batting_seasons": ["season", "player_id"],
    "pitching_seasons": ["season", "player_id"],
    "team_seasons": ["season", "team"],
    "crowd_predictions": [],  # 한 사람이 같은 선수를 다시 예측할 수 있다
    "fa_absences": ["season", "player_id"],
    "fa_terms": ["fa_year", "player_id"],
}
DATE_COLUMNS = {"birth_date", "signed_date", "submitted_at"}


@dataclass(frozen=True)
class Issue:
    table: str
    line: int | None  # CSV 줄 번호. 헤더가 1행이다.
    level: str
    message: str

    def __str__(self):
        where = f"{self.table}.csv" + (f" {self.line}행" if self.line else "")
        return f"[{self.level}] {where}: {self.message}"


def _is_date(text: str) -> bool:
    try:
        date.fromisoformat(text)
    except ValueError:
        return False
    return len(text) == 10


def _is_ip(text: str) -> bool:
    try:
        parse_ip(text)
    except ValueError:
        return False
    return True


def _numbers(df: pd.DataFrame) -> pd.DataFrame:
    """숫자 컬럼만 숫자로 바꾼다. 빈칸과 숫자가 아닌 값은 NaN이다."""
    columns = [column for column in df.columns if column not in TEXT_COLUMNS]
    return df[columns].apply(pd.to_numeric, errors="coerce")


class _Checker:
    def __init__(self, table: str, df: pd.DataFrame, league_seasons: set):
        self.table = table
        self.df = df
        self.league_seasons = league_seasons
        self.issues: list[Issue] = []

    def flag(self, mask, level: str, message: str, column: str | None = None):
        """mask가 참인 줄마다 문제를 적는다. column을 주면 그 값을 메시지 끝에 붙인다."""
        for index in self.df.index[mask.to_numpy(dtype=bool)]:
            value = f" ({self.df.at[index, column]})" if column else ""
            self.issues.append(Issue(self.table, index + 2, level, message + value))

    def formats(self):
        df, table = self.df, self.table
        for column in df.columns:
            text = df[column]
            filled = text != ""
            if column in REQUIRED[table]:
                self.flag(~filled, ERROR, f"{column}: 값이 비어 있다")
            if (table, column) in ALLOWED:
                self.flag(filled & ~text.isin(ALLOWED[table, column]), ERROR, f"{column}: 허용되지 않는 값", column)
            elif column in DATE_COLUMNS:
                valid = text.map(_is_date).astype(bool)
                self.flag(filled & ~valid, ERROR, f"{column}: YYYY-MM-DD 날짜가 아니다", column)
            elif column == "ip":
                valid = text.map(_is_ip).astype(bool)
                self.flag(filled & ~valid, ERROR, "ip: 이닝 표기가 아니다", column)
            elif column not in TEXT_COLUMNS:
                number = pd.to_numeric(text.where(filled), errors="coerce")
                self.flag(filled & (~number.map(math.isfinite) | (number < 0)), ERROR, f"{column}: 0 이상의 숫자가 아니다", column)
                if column in {"season", "fa_year", "years", "option_years", "effective_years"}:
                    self.flag(number.notna() & (number % 1 != 0), ERROR, f"{column}: 정수가 아니다", column)
        keys = KEYS[table]
        if keys:
            duplicated = df.duplicated(keys, keep=False) & (df[keys] != "").all(axis=1)
            self.flag(duplicated, ERROR, f"{' + '.join(keys)}: 같은 값이 여러 줄에 있다")


def _check_players(check: _Checker):
    df = check.df
    expected = df["name"] + "_" + df.birth_date.str.replace("-", "")
    filled = (df[["player_id", "name", "birth_date"]] != "").all(axis=1)
    check.flag(filled & (df.player_id != expected), ERROR, "player_id가 이름_생년월일과 다르다", "player_id")


def _check_fa_contracts(check: _Checker):
    df, n = check.df, _numbers(check.df)
    parts = n[["signing_bonus", "salary", "incentive"]]
    mismatch = parts.notna().all(axis=1) & n.total.notna() & ((parts.sum(axis=1) - n.total).abs() > 0.005)
    check.flag(mismatch, ERROR, "계약금 + 연봉 + 옵션이 총액과 다르다")
    unsigned = df.result == "미계약"
    signed = df.result.isin(["잔류", "이적", "사인앤트레이드"])
    check.flag(unsigned & (df.new_team != ""), ERROR, "미계약인데 new_team이 있다")
    check.flag(signed & (df.new_team == ""), ERROR, "계약했는데 new_team이 비어 있다")
    check.flag(signed & (df.total == ""), CHECK, "계약했는데 total이 비어 있다")
    check.flag(signed & ((n.years <= 0) | (n.total <= 0)), ERROR, "계약 연수와 총액은 양수여야 한다")
    check.flag(signed & n.years.isna(), CHECK, "계약했는데 years가 비어 있다")
    check.flag((df.result == "이적") & (df.new_team == df.prev_team), ERROR, "이적인데 구단이 같다")
    moved = (df.result == "잔류") & (df.new_team != "") & (df.new_team != df.prev_team)
    check.flag(moved, CHECK, "잔류인데 구단이 다르다. 구단 이름이 바뀐 해가 아니면 고친다")


def _check_pa(check: _Checker):
    from .plate import plate_totals

    n = _numbers(check.df)
    gap = n.pa - plate_totals(n)
    if "interference" in n:
        check.flag(gap.notna() & gap.ne(0), ERROR, "pa가 ab + bb + hbp + sh + sf + interference와 다르다")
        check.flag(n.pa.notna() & gap.isna(), CHECK, "타석 검산에 필요한 기록이 비어 있다")
    else:
        check.flag(gap < 0, ERROR, "pa가 ab + bb + hbp + sh + sf보다 작다")
        check.flag(gap > 0, CHECK, "타석 차이 확인 필요 (방해 출루 대조표 없음)")


def _check_batting(check: _Checker):
    _check_pa(check)
    n = _numbers(check.df)
    parts = n[["ab", "bb", "hbp", "sh", "sf"]]
    check.flag(n.h < n.doubles + n.triples + n.hr, ERROR, "h가 doubles + triples + hr보다 작다")
    check.flag(n.h > n.ab, ERROR, "h가 ab보다 크다")
    check.flag(n.ibb > n.bb, ERROR, "ibb가 bb보다 크다")
    check.flag(n.so + n.h > n.ab, ERROR, "삼진과 안타 합이 타수보다 크다")
    check.flag(n.season.isin(check.league_seasons) & n.pa.isna() & parts.isna().any(axis=1) & (n.g > 0),
               CHECK, "타석을 복원할 수 없다")
    check.flag((n.pa > 0) & n[["ab", "h", "doubles", "triples", "hr", "bb"]].isna().any(axis=1),
               CHECK, "타석이 있으나 타자 WAR 필수 기록이 비었다")


def _check_pitching(check: _Checker):
    n = _numbers(check.df)
    check.flag(n.er > n.r, ERROR, "er이 r보다 크다")
    check.flag(n.gs > n.g, ERROR, "gs가 g보다 크다")
    check.flag(n.hr > n.h, ERROR, "피홈런이 피안타보다 많다")
    check.flag(n.ibb > n.bb, ERROR, "고의4구가 볼넷보다 많다")
    check.flag(n[["h", "bb", "hbp", "so"]].sum(axis=1) > n.tbf, ERROR, "피안타·볼넷·사구·삼진 합이 상대 타자보다 크다")
    # 병살, 주루사, 실책 등이 있어 차이 자체는 오류가 아니다. 표기 오류는 formats에서 따로 알린다.
    outs = check.df.ip.map(lambda s: round(3 * parse_ip(s)) if _is_ip(s) else float("nan"))
    gap = n.tbf - (outs + n.h + n.bb + n.hbp.fillna(0))
    # 상대 타자 수의 대략적인 검산용 허용 폭이다. 극소 표본은 10명까지 허용한다.
    check.flag(gap.abs() > (n.tbf * 0.08).clip(lower=10), CHECK, "상대 타자와 아웃·피안타·볼넷·사구 합의 차이가 크다")
    check.flag(n.season.isin(check.league_seasons) & (outs > 0) & n.hbp.isna(), CHECK, "투수 사구가 비어 FIP에서 0으로 처리된다")


def _check_teams(check: _Checker):
    _check_pa(check)
    n = _numbers(check.df)
    gap = n.g - (n.w + n.l + n.d)
    check.flag(gap.notna() & (gap != 0), ERROR, "g가 w + l + d와 다르다")
    for season, group in n.groupby("season"):
        if not math.isfinite(season):
            continue
        season = int(season)
        rows = check.df.loc[group.index]
        blank = [column for column in ["g", *BATTING_TOTALS, *PITCHING_TOTALS] if (rows[column] == "").any()]
        if blank:
            message = f"{season} 시즌: 리그 상수에 쓰는 컬럼이 비어 있어 이 시즌의 선수 가치를 구하지 못한다 ({', '.join(blank)})"
            check.issues.append(Issue(check.table, None, CHECK, message))
        teams = 8 if season <= 2012 else 9 if season <= 2014 else 10
        if len(group) != teams:
            message = f"{season} 시즌: {teams}개 구단 중 {len(group)}개만 입력되어 합계 검산을 건너뛴다"
            check.issues.append(Issue(check.table, None, CHECK, message))
            continue
        pairs = [("w", "l", "승과 패"), ("rs", "ra", "득점과 실점")]
        pairs.extend((c, "p_" + c, c + " 타격과 투구") for c in ("h", "hr", "bb", "hbp", "so"))
        for win, loss, label in pairs:
            if group[[win, loss]].notna().all(axis=None) and group[win].sum() != group[loss].sum():
                message = f"{season} 시즌: 전 구단 {label}의 합이 다르다"
                check.issues.append(Issue(check.table, None, ERROR, message))


def _check_crowd(check: _Checker):
    df, n = check.df, _numbers(check.df)
    check.flag(n.years < 1, ERROR, "years가 1보다 작다", "years")
    check.flag(n.total <= 0, ERROR, "total이 0 이하다", "total")
    again = df.duplicated(["fa_year", "player_id", "user"], keep=False) & (df.user != "")
    check.flag(again, CHECK, "같은 사람이 같은 선수를 여러 번 예측했다. submitted_at이 가장 늦은 것만 센다")


def _check_outcomes(check: _Checker, tables: dict[str, pd.DataFrame]):
    df = check.df
    if check.table == "fa_absences":
        keys = ["player_id", "season"]
        for name in ("batting_seasons", "pitching_seasons"):
            if name in tables:
                played = pd.MultiIndex.from_frame(tables[name][keys])
                conflict = pd.MultiIndex.from_frame(df[keys]).isin(played)
                check.flag(pd.Series(conflict, index=df.index), ERROR, f"무출전 확인과 {name} 기록이 겹친다")
    elif check.table == "fa_terms" and "fa_contracts" in tables:
        keys = ["player_id", "fa_year"]
        joined = df.join(tables["fa_contracts"].drop_duplicates(keys).set_index(keys), on=keys)
        n = _numbers(joined)
        check.flag(n.years.isna() | n.total.isna() | joined.result.eq("미계약"), ERROR, "사후평가 대상 계약이 없다")
        check.flag((n.effective_years <= 0) | (n.effective_years > n.years + n.option_years.fillna(0)) |
                   (n.effective_total <= 0) | (n.effective_total > n.total), ERROR, "사후평가 기간 또는 금액이 계약 범위를 벗어났다")


_TABLE_CHECKS = {
    "players": _check_players,
    "fa_contracts": _check_fa_contracts,
    "batting_seasons": _check_batting,
    "pitching_seasons": _check_pitching,
    "team_seasons": _check_teams,
    "crowd_predictions": _check_crowd,
}


def validate(data_dir=RAW_DIR) -> list[Issue]:
    issues: list[Issue] = []
    tables: dict[str, pd.DataFrame] = {}
    for table, columns in COLUMNS.items():
        if not (Path(data_dir) / f"{table}.csv").exists():
            if table in OPTIONAL:
                continue
            issues.append(Issue(table, None, ERROR, "파일이 없다"))
            continue
        df = read_raw(table, data_dir)
        if list(df.columns) != columns:
            issues.append(Issue(table, 1, ERROR, "헤더가 템플릿과 다르다"))
            continue
        tables[table] = df.apply(lambda column: column.str.strip())

    seasons = set(_numbers(tables["team_seasons"]).season) if "team_seasons" in tables else set()
    for table, df in tables.items():
        check = _Checker(table, df, seasons)
        check.formats()
        if table in ("batting_seasons", "team_seasons") and not check.issues:
            from .plate import attach_interference
            try:
                check.df = attach_interference(df.assign(season=df.season.astype(int)), table, data_dir)
            except (ValueError, KeyError, TypeError) as exc:
                check.issues.append(Issue("pa_interference", None, ERROR, str(exc)))
        if table in _TABLE_CHECKS:
            _TABLE_CHECKS[table](check)
        else:
            _check_outcomes(check, tables)
        if table != "players" and "player_id" in df.columns and "players" in tables:
            known = set(tables["players"].player_id)
            unknown = (df.player_id != "") & ~df.player_id.isin(known)
            check.flag(unknown, ERROR, "players.csv에 없는 player_id", "player_id")
        issues += check.issues
    if (Path(data_dir) / "position_usage.csv").is_file() and "batting_seasons" in tables and not any(i.level == ERROR for i in issues):
        from .positions import attach_positions
        try:
            batting = tables["batting_seasons"]
            attach_positions(batting.assign(season=batting.season.astype(int), g=batting.g.astype(float)), data_dir)
        except (KeyError, ValueError, TypeError) as exc:
            issues.append(Issue("position_usage", None, ERROR, f"출장량 검증 실패 {exc}"))
    if "team_seasons" in tables and (Path(data_dir) / "official_review" / "kbo").is_dir() and not any(i.level == ERROR for i in issues):
        from .data import load
        try:
            load("team_seasons", data_dir)
        except (OSError, KeyError, ValueError, TypeError) as exc:
            issues.append(Issue("batting_center", None, ERROR, f"타격 영점 검증 실패 {exc}"))
    return issues


def main(argv: list[str]) -> int:
    issues = validate(Path(argv[0]) if argv else RAW_DIR)
    for issue in issues:
        print(issue)
    errors = sum(issue.level == ERROR for issue in issues)
    print(f"오류 {errors}건, 확인 {len(issues) - errors}건")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
