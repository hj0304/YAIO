"""결과를 한 장짜리 HTML로 만든다. python -m yaio.pipeline 이 data/processed/report.html로 저장한다.

원본 기록은 싣지 않고 계약 정보와 모델이 계산한 값만 싣는다.
색은 파랑(적정가보다 쌈)과 빨강(비쌈) 두 가지만 쓰고, 그림의 값은 모두 옆의 표에도 숫자로 있다.
"""

import re
from html import escape

import numpy as np
import pandas as pd

from .crowd import MIN_VOTES
from .rumors import LABELS, METHODS, NAMES
from .tracker import PRIOR

_PAGE = """<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>YAIO FA 계약 판정</title>
<style>
:root {
  color-scheme: light;
  --surface: #ffffff; --ink: #191919; --ink-2: #666666; --grid: #e7e7e7; --axis: #c2c2c2;
  --blue: #257de0; --red: #ec4647;
  --q1: #cce3fd; --q2: #9dc8f7; --q3: #6aabf1; --q4: #338ced; --q5: #2370cd; --q6: #1757ac; --q7: #0e3d7e;
}
@media (prefers-color-scheme: dark) {
  :root {
    color-scheme: dark;
    --surface: #191919; --ink: #efefef; --ink-2: #9c9c9c; --grid: #303030; --axis: #474747;
    --blue: #338ced; --red: #eb6263;
    --q1: #0e3d7e; --q2: #1757ac; --q3: #2370cd; --q4: #338ced; --q5: #6aabf1; --q6: #9dc8f7; --q7: #cce3fd;
  }
}
body { font-family: system-ui, -apple-system, "Segoe UI", sans-serif; line-height: 1.5; max-width: 1240px;
  margin: 2rem auto; padding: 0 1rem; background: var(--surface); color: var(--ink); }
h2 { margin-top: 2.5rem; border-bottom: 1px solid var(--axis); }
nav { display: flex; flex-wrap: wrap; gap: 0.25rem 1rem; }
nav a { color: inherit; }
.wrap { overflow-x: auto; }
table { border-collapse: collapse; font-variant-numeric: tabular-nums; }
th, td { padding: 0.3rem 0.6rem; text-align: right; white-space: nowrap; }
th { border-bottom: 2px solid var(--axis); }
td { border-bottom: 1px solid var(--grid); }
th:first-child, td:first-child { text-align: left; }
.note { color: var(--ink-2); font-size: 0.9rem; }
.key { display: inline-flex; align-items: center; gap: 0.3rem; margin-right: 0.9rem; white-space: nowrap; }
.mark { vertical-align: middle; }
.band { fill: var(--grid); }
.band-inner { fill: var(--axis); }
.fair-line { stroke: var(--ink-2); stroke-width: 1; }
.dot { stroke: var(--surface); stroke-width: 2; }
.over { fill: var(--red); }
.under { fill: var(--blue); }
.lean-over { fill: var(--red); fill-opacity: 0.4; }
.lean-under { fill: var(--blue); fill-opacity: 0.4; }
.fair { fill: var(--ink-2); }
.charts { display: flex; flex-wrap: wrap; gap: 1rem 2rem; }
figure { margin: 0; flex: 1 1 360px; max-width: 480px; }
figcaption { font-weight: 600; }
figure svg { width: 100%; height: auto; }
.grid { stroke: var(--grid); stroke-width: 1; }
.axis { stroke: var(--axis); stroke-width: 1; }
.tick { fill: var(--ink-2); font-size: 12px; }
.value { fill: var(--ink); font-size: 12px; }
.line { fill: none; stroke: var(--blue); stroke-width: 2; stroke-linejoin: round; stroke-linecap: round; }
.point { fill: var(--blue); stroke: var(--surface); stroke-width: 2; }
.bar, .point, .line, .value { pointer-events: none; }
.hit { fill: transparent; }
.hit:hover + * { opacity: 0.7; }
.heat td { border: 2px solid var(--surface); text-align: center; min-width: 2.4rem; }
.heat td:first-child { text-align: left; }
.heat [class] { color: #0b0b0b; }
.heat .q5, .heat .q6, .heat .q7 { color: #ffffff; }
.q1 { background: var(--q1); } .q2 { background: var(--q2); } .q3 { background: var(--q3); }
.q4 { background: var(--q4); } .q5 { background: var(--q5); } .q6 { background: var(--q6); }
.q7 { background: var(--q7); }
@media (prefers-color-scheme: dark) {
  .heat .q1, .heat .q2, .heat .q3 { color: #ffffff; }
  .heat .q4, .heat .q5, .heat .q6, .heat .q7 { color: #0b0b0b; }
}
#tip { position: fixed; z-index: 1; padding: 0.3rem 0.6rem; border-radius: 6px; background: var(--ink);
  color: var(--surface); font-size: 0.85rem; pointer-events: none; white-space: nowrap; }
</style>
</head>
<body>
<h1>YAIO FA 계약 판정</h1>
<p class="note">비상업 개인 포트폴리오로 만든 분석이다. 구단이나 KBO의 공식 자료가 아니다. 데이터 출처는 <a href="#sources">맨 아래</a>에 적었다.</p>
<p class="note">금액 단위는 억 원이다. 적정 총액은 그 시장보다 앞선 시장의 계약만으로 학습한 모델의 값이다. 총액에는 옵션 기간의 금액이 들어 있어, 연평균은 보장 연수와 옵션 연수를 더한 기간으로 나눈다.</p>
<p class="note">
<span class="key"><svg width="28" height="12"><rect class="band" y="2" width="28" height="8" rx="4"/></svg>80% 구간</span>
<span class="key"><svg width="28" height="12"><rect class="band-inner" y="2" width="28" height="8" rx="4"/></svg>50% 구간</span>
<span class="key"><svg width="6" height="14"><line class="fair-line" x1="3" x2="3" y1="0" y2="14"/></svg>적정 총액</span>
<span class="key"><svg width="14" height="14"><circle class="dot over" cx="7" cy="7" r="5"/></svg>오버페이</span>
<span class="key"><svg width="14" height="14"><circle class="dot lean-over" cx="7" cy="7" r="5"/></svg>다소 비쌈</span>
<span class="key"><svg width="14" height="14"><circle class="dot fair" cx="7" cy="7" r="5"/></svg>적정</span>
<span class="key"><svg width="14" height="14"><circle class="dot lean-under" cx="7" cy="7" r="5"/></svg>다소 쌈</span>
<span class="key"><svg width="14" height="14"><circle class="dot under" cx="7" cy="7" r="5"/></svg>염가</span>
<br>50% 구간 안이면 적정, 80% 구간 안이면 다소 비쌈·다소 쌈, 그 밖이면 오버페이·염가다. 적정가 15억 미만 계약은 오차가 커서 구간을 따로 잡는다.
<br>점은 실제 총액이다. 가로축은 실제 총액 ÷ 적정 총액의 로그 눈금이고, 1/4배보다 작거나 4배보다 큰 값은 끝에 붙여 그린다.
</p>
{body}
<div id="tip" role="tooltip" hidden></div>
<script>
const tip = document.getElementById("tip");
document.addEventListener("pointermove", (event) => {
  const mark = event.target.closest("[data-tip]");
  tip.hidden = !mark;
  if (!mark) return;
  tip.textContent = mark.dataset.tip;
  tip.style.left = Math.min(event.clientX + 14, window.innerWidth - tip.offsetWidth - 8) + "px";
  tip.style.top = event.clientY + 18 + "px";
});
document.addEventListener("scroll", () => { tip.hidden = true; }, true);
</script>
</body>
</html>
"""

_SOURCES = """<section id="sources"><h2>데이터 출처</h2>
<p class="note">원본 기록은 이 페이지와 저장소에 올리지 않는다. 이 페이지에는 그 기록으로 계산한 예측과 판정만 있다.</p>
<ul class="note">
<li>FA 계약과 직전 연봉: 언론 기사와 구단 보도자료</li>
<li>선수 시즌 기록: 한국어 위키백과 선수 문서(CC BY-SA 4.0), 빈칸은 선수별 시즌 기록 파일로 채움. 2027 FA 시장 선수의 2026 시즌은 KBO 기록실 화면을 보고 옮겨 적음</li>
<li>구단 승패: 한국어 위키백과 시즌 문서(CC BY-SA 4.0)</li>
<li>구단 타격·투구 합계: Kaggle의 mattop KBO 구단 타격·투구 데이터셋(CC0), netsong KBO Player Stats 1982–2026(CC BY-NC-SA 4.0)</li>
<li>WAR, wOBA, Marcel 공식: FanGraphs, Tom Tango</li>
<li>규정·기록류 검색과 유니폼 시각 특징 학습: KBO 공식 규정집·가이드북·레코드북·연감 PDF(로컬에서만 읽으며 원문과 사진은 저장소·보고서에 싣지 않음)</li>
</ul>
<p class="note">각 출처의 라이선스 조건을 따르며 상업적으로 쓰지 않는다. 코드: <a href="https://github.com/hj0304/YAIO">github.com/hj0304/YAIO</a></p>
</section>"""

_VERDICT_CLASS = {"오버페이": "over", "다소 비쌈": "lean-over", "적정": "fair", "다소 쌈": "lean-under", "염가": "under"}
_RANK_BINS = [0.005, 0.05, 0.10, 0.15, 0.20, 0.30, 0.45]  # 순위 확률을 색 7단계로 나누는 경계
_W, _H, _LEFT, _RIGHT, _TOP, _BOTTOM = 460, 220, 44, 16, 22, 30  # 차트 크기와 여백


def _name(player_id: pd.Series) -> pd.Series:
    return player_id.str.split("_").str[0]


def _percent(values: pd.Series, signed: bool = False) -> pd.Series:
    return values.map(("{:+.0%}" if signed else "{:.0%}").format, na_action="ignore")


def _fixed(values: pd.Series, digits: int) -> pd.Series:
    return values.map(f"{{:.{digits}f}}".format, na_action="ignore")


def _range(low: pd.Series, high: pd.Series, pattern: str) -> pd.Series:
    return pd.Series([pattern.format(a, b) for a, b in zip(low, high)], index=low.index, dtype=object)


def _table(columns: dict, raw: str | None = None) -> str:
    """raw는 HTML 조각이 든 열의 이름이다. 나머지 열은 to_html이 이스케이프한다."""
    table = pd.DataFrame(columns)
    if table.empty:
        return '<p class="note">아직 결과가 없다.</p>'
    snippets = table[raw].tolist() if raw else []
    if raw:
        table[raw] = [f"[[{i}]]" for i in range(len(table))]
    page = table.to_html(index=False, border=0, na_rep="", float_format="{:,.1f}".format)
    page = re.sub(r"\[\[(\d+)\]\]", lambda found: snippets[int(found.group(1))], page)
    return f'<div class="wrap">{page}</div>'


def _mark(row) -> str:
    """80%·50% 구간(띠)과 적정 총액(세로선)에 견준 실제 총액(점). 가로축은 실제 ÷ 적정의 로그 눈금이다."""
    def x(amount):
        return 6 + 156 * (np.clip(np.log2(amount / row.fair_linear), -2, 2) + 2) / 4

    tip = f"실제 {row.total:,.1f}억 · 적정 {row.fair_linear:,.1f}억 (구간 {row.fair_low:,.1f}~{row.fair_high:,.1f}억)"
    return (
        f'<svg class="mark" width="168" height="20" role="img" aria-label="{tip}" data-tip="{tip}">'
        f'<rect class="band" x="{x(row.fair_low):.1f}" y="6" width="{x(row.fair_high) - x(row.fair_low):.1f}" '
        f'height="8" rx="4"/><rect class="band-inner" x="{x(row.fair_inner_low):.1f}" y="6" '
        f'width="{x(row.fair_inner_high) - x(row.fair_inner_low):.1f}" height="8" rx="4"/>'
        f'<line class="fair-line" x1="84" x2="84" y1="3" y2="17"/>'
        f'<circle class="dot {_VERDICT_CLASS[row.verdict]}" cx="{x(row.total):.1f}" cy="10" r="5"/></svg>'
    )


def _crowd_text(players: pd.Series, crowd: pd.DataFrame) -> pd.Series:
    """팬 예상(연수 중앙값, 총액 중앙값, 예측 수)을 "4년 80.0억 (12명)"처럼 적는다."""
    text = crowd.apply(lambda row: f"{row.crowd_years:g}년 {row.crowd_total:,.1f}억 ({row.votes:.0f}명)", axis=1)
    return players.map(text.astype(object)) if len(crowd) else pd.Series(index=players.index, dtype=object)


def _market(year: int, features: pd.DataFrame, verdicts: pd.DataFrame, unsigned: pd.DataFrame, crowd: pd.DataFrame,
            fa: pd.DataFrame) -> str:
    rows = features[features.fa_year == year]
    fans = crowd[crowd.fa_year == year].set_index("player_id")
    signed, waiting = rows[rows.total.notna()], rows[rows.total.isna()]
    judged = verdicts[verdicts.fa_year == year].set_index("player_id")
    fair = signed.player_id.map(judged.fair_linear)
    band = signed.player_id.map(_range(judged.fair_low, judged.fair_high, "{:,.1f} ~ {:,.1f}"))
    marks = [_mark(judged.loc[pid]) if pid in judged.index else "" for pid in signed.player_id]
    reason = pd.Series(np.where(signed.proj_war.isna(), "기록 없음", "학습 계약 부족"), index=signed.index)
    option = signed.option_years.fillna(0)
    columns = {
        "선수": _name(signed.player_id),
        "계약 구단": signed.new_team,
        "결과": signed.result,
        "연수": _fixed(signed.years, 0).where(option == 0, _range(signed.years, option, "{:.0f}+{:.0f}")),
        "총액": signed.total,
        "연평균": signed.total / signed.term,
        "예측 WAR": signed.proj_war,
        "적정 총액": fair,
        "적정 구간": band,
        "시장 예상": signed.player_id.map(judged.market_linear),
        "적정가 대비 실제": pd.Series(marks, index=signed.index, dtype=object),
        "적정 연평균": fair / signed.term,
        "거품도": _percent(signed.player_id.map(judged.overpay), signed=True),
        "판정": reason.where(~signed.player_id.isin(judged.index), signed.player_id.map(judged.verdict)),
        "비슷한 과거 계약": signed.player_id.map(judged.comparables),
    }
    if len(fans):
        columns["팬 예상"] = _crowd_text(signed.player_id, fans)
    html = f'<section id="market-{year}"><h2>{year} FA 시장</h2>'
    scored = fa[fa.fa_year == year]
    if len(scored) and not scored.band_calibrated.iloc[0]:
        html += ('<p class="note">이 시장은 앞서 예측해 본 시장이 적어, 적정 구간을 학습 계약의 잔차로 잡았다. '
                 '이렇게 잡은 구간은 실제 오차보다 좁아 오버페이·염가 판정이 많아질 수 있다.</p>')
    html += _table(columns, raw="적정가 대비 실제")
    if len(waiting):
        priced = unsigned[unsigned.fa_year == year].set_index("player_id")
        columns = {"선수": _name(waiting.player_id), "원소속": waiting.prev_team, "예측 WAR": waiting.proj_war}
        for column in priced.columns[priced.columns.str.startswith("fair_")]:
            columns[f"{column[5:-1]}년 계약"] = waiting.player_id.map(priced[column])
        columns["구간"] = waiting.player_id.map(_range(priced.band_low, priced.band_high, "×{:.2f} ~ ×{:.2f}"))
        columns["예상 연수"] = _fixed(waiting.player_id.map(priced.term_expected), 0)
        chances = priced[priced.columns[priced.columns.str.startswith("p_")]]
        labels = ["1년", "2년", "3년", "4년", "5년+"]
        text = chances.apply(lambda row: " · ".join(f"{label} {p:.0%}" for label, p in zip(labels, row) if p >= 0.1), axis=1)
        columns["연수 확률"] = waiting.player_id.map(text.astype(object))
        columns["예상 총액"] = waiting.player_id.map(priced.total_expected)
        columns["예상 총액 범위(80%)"] = waiting.player_id.map(_range(priced.total_low, priced.total_high, "{:,.1f} ~ {:,.1f}").where(priced.total_low.notna()))
        if len(fans):
            columns["팬 예상"] = _crowd_text(waiting.player_id, fans)
        columns["비슷한 과거 계약"] = waiting.player_id.map(priced.comparables)
        html += ('<h3>총액이 없는 선수의 계약 연수별 적정 총액</h3><p class="note">예상 연수와 예상 총액은 시장이 실제로 줄 법한 계약이다. 예상 연수는 연수 확률의 중앙값이다. 연수 확률은 10% 이상인 것만 적었고, 예상 총액은 연수별 시장 예상가를 그 확률로 가중한 값이다. '
                 "계약 전 예측은 오차가 커서 범위가 넓다. 범위는 앞선 시장들에서 계약 전 예상 총액이 실제로 빗나간 정도로 잡았다(모델 성적표 참고). 비슷한 과거 계약은 연수를 빼고 예측 WAR, 나이, 예상 출장량이 가까운 계약이다.</p>") + _table(columns)
    return html + "</section>"


def _ticks(low: float, high: float, count: int = 5) -> np.ndarray:
    """low부터 high까지를 덮는 눈금. 간격은 1, 2, 5에 10의 거듭제곱을 곱한 값이다."""
    span = (high - low) or 1.0
    step = 10.0 ** np.floor(np.log10(span / count))
    step *= next(m for m in (1, 2, 5, 10) if span / (step * m) <= count)
    return np.arange(np.floor(low / step), np.ceil(high / step) + 1) * step


def _frame(labels, low: float, high: float, tick_text):
    """눈금선과 축 글자를 그린다. 자리 번호와 값을 좌표로 바꾸는 함수 x, y와 한 칸의 너비를 함께 돌려준다."""
    ticks = _ticks(low, high)
    slot = (_W - _LEFT - _RIGHT) / len(labels)

    def x(i):
        return _LEFT + slot * (i + 0.5)

    def y(value):
        return _TOP + (_H - _TOP - _BOTTOM) * (ticks[-1] - value) / (ticks[-1] - ticks[0])

    parts = [
        f'<line class="grid" x1="{_LEFT}" x2="{_W - _RIGHT}" y1="{y(t):.1f}" y2="{y(t):.1f}"/>'
        f'<text class="tick" x="{_LEFT - 6}" y="{y(t) + 4:.1f}" text-anchor="end">{tick_text(t)}</text>'
        for t in ticks
    ]
    parts += [
        f'<text class="tick" x="{x(i):.1f}" y="{_H - 8}" text-anchor="middle">{label}</text>'
        for i, label in enumerate(labels)
    ]
    parts.append(f'<line class="axis" x1="{_LEFT}" x2="{_W - _RIGHT}" y1="{y(0):.1f}" y2="{y(0):.1f}"/>')
    return parts, x, y, slot


def _hit(x_center: float, slot: float, tip: str) -> str:
    """한 칸 전체를 덮는 투명한 사각형. 마우스를 올리면 tip을 보여 주고 바로 뒤의 도형을 흐리게 한다."""
    return (f'<rect class="hit" x="{x_center - slot / 2:.1f}" y="{_TOP}" width="{slot:.1f}" '
            f'height="{_H - _TOP - _BOTTOM}" data-tip="{tip}"/>')


def _figure(title: str, parts: list[str]) -> str:
    return (f'<figure><figcaption>{title}</figcaption>'
            f'<svg viewBox="0 0 {_W} {_H}" role="img" aria-label="{title}">{"".join(parts)}</svg></figure>')


def _bubble_chart(fa: pd.DataFrame) -> str:
    """시장별 거품 지수 막대. 0에서 위로 자라면 빨강, 아래로 자라면 파랑이다."""
    percent = fa.bubble_index * 100
    low, high = min(percent.min(), 0), max(percent.max(), 0)
    pad = 0.15 * (high - low)  # 막대 끝에 숫자가 들어갈 자리
    parts, x, y, slot = _frame(fa.fa_year, low - pad * (low < 0), high + pad * (high > 0),
                               lambda tick: "0%" if tick == 0 else f"{tick:+g}%")
    half = min(24, 0.6 * slot) / 2
    for i, (year, value, count) in enumerate(zip(fa.fa_year, percent, fa.contracts)):
        end, base, left, right = y(value), y(0), x(i) - half, x(i) + half
        grow = -1 if value >= 0 else 1  # 화면에서 막대가 자라는 방향
        r = min(4, abs(end - base))  # 값 쪽 끝만 둥글린다
        path = (f"M{left:.1f},{base:.1f}V{end - grow * r:.1f}Q{left:.1f},{end:.1f} {left + r:.1f},{end:.1f}"
                f"H{right - r:.1f}Q{right:.1f},{end:.1f} {right:.1f},{end - grow * r:.1f}V{base:.1f}Z")
        label = f"{value / 100:+.0%}"
        parts.append(
            _hit(x(i), slot, f"{year} 시장 · 거품 지수 {label} · 계약 {count}건")
            + f'<path class="bar {"over" if value >= 0 else "under"}" d="{path}"/>'
            + f'<text class="value" x="{x(i):.1f}" y="{end - 6 if value >= 0 else end + 16:.1f}" '
              f'text-anchor="middle">{label}</text>'
        )
    return _figure("시장 거품 지수", parts)


def _price_chart(fa: pd.DataFrame) -> str:
    """시장별 예측 WAR 1당 단가의 추이."""
    parts, x, y, slot = _frame(fa.fa_year, 0, fa.price_per_war.max(), "{:g}".format)
    points = " ".join(f"{x(i):.1f},{y(value):.1f}" for i, value in enumerate(fa.price_per_war))
    parts.append(f'<polyline class="line" points="{points}"/>')
    for i, (year, value) in enumerate(zip(fa.fa_year, fa.price_per_war)):
        parts.append(_hit(x(i), slot, f"{year} 시장 · 예측 WAR 1당 {value:,.1f}억")
                     + f'<circle class="point" cx="{x(i):.1f}" cy="{y(value):.1f}" r="5"/>')
    last = len(fa) - 1
    parts.append(f'<text class="value" x="{x(last):.1f}" y="{y(fa.price_per_war.iloc[last]) - 10:.1f}" '
                 f'text-anchor="middle">{fa.price_per_war.iloc[last]:,.1f}</text>')
    return _figure("예측 WAR 1당 단가 (억 원)", parts)


def _rank_table(forecast: pd.DataFrame) -> str:
    """구단별 순위 확률. 확률이 높을수록 칸이 진하다."""
    ranks = [column for column in forecast.columns if column.startswith("p_rank_")]
    rows = []
    for _, row in forecast.iterrows():
        team, cells = escape(row.team), []
        for column in ranks:
            p = row[column]
            level = int(np.digitize(p, _RANK_BINS))
            shade = f' class="q{level}"' if level else ""
            text = f"{p:.0%}" if level else ""
            cells.append(f'<td{shade} data-tip="{team} {column[7:]}위 {p:.1%}">{text}</td>')
        rows.append(f"<tr><td>{team}</td>{''.join(cells)}</tr>")
    head = "".join(f"<th>{column[7:]}위</th>" for column in ranks)
    return (f'<div class="wrap"><table class="heat"><thead><tr><th>구단</th>{head}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>')


def _compensation(results: dict[str, pd.DataFrame]) -> str:
    """보상선수 예측. 아직 고르지 않은 이적의 후보 확률, 최근 지명의 사후 확인, 교차 검증 적중률."""
    open_, backtest, report = results["compensation_open"], results["compensation_backtest"], results["compensation_report"]
    parts = ['<section id="compensation"><h2>보상선수 예측</h2>',
             '<p class="note">A·B 등급이나 두 번째 FA가 구단을 옮기면 원 소속구단은 영입 구단의 보호선수(20명 또는 25명) 밖에서 한 명을 데려갈 수 있다. '
             '영입 구단에서 직전 시즌 1군에 나온 선수마다 뽑힐 확률을 조건부 로짓으로 매긴다. 특성은 다음 시즌 예측 WAR, 나이, 투수 여부, 상위 지명 여부, 직전 시즌 경기 수다. '
             '1군 기록이 없는 유망주와 군 보류 선수는 후보에 없고, 보호 명단은 공개되지 않아 모델이 모른다.</p>']
    for (player, team), group in open_.groupby(["player_id", "new_team"], sort=False):
        prev = group.prev_team.iloc[0]
        parts.append(f"<h3>{escape(player.split('_')[0])} 이적: {escape(prev)}가 {escape(team)}에서 데려갈 후보 "
                     f"(보호 {int(group.protected.iloc[0])}명)</h3>")
        parts.append(_table({
            "순위": group.order, "선수": _name(group.candidate), "나이": _fixed(group.age, 0),
            "구분": np.where(group.pitcher > 0, "투수", "야수"), "예측 WAR": _fixed(group.proj_war, 2), "뽑힐 확률": _percent(group.prob),
        }))
    if len(backtest):
        latest = backtest[backtest.fa_year == backtest.fa_year.max()]
        parts.append(f'<h3>{latest.fa_year.iloc[0]} 시장 지명 확인</h3><p class="note">이 시장을 빼고 학습한 모델이 실제 지명 선수를 후보 가운데 몇 번째로 꼽았는지다.</p>')
        parts.append(_table({
            "FA": _name(latest.player_id), "영입 구단": latest.from_team, "지명 선수": latest.pick,
            "모델 순위": latest.model_rank.map("{:.0f}".format) + " / " + latest.candidates.astype(str), "모델 확률": _percent(latest.model_prob),
        }))
    parts.append(f'<h3>교차 검증</h3><p class="note">시장 하나를 빼고 학습해 그 시장의 지명 {len(backtest)}건을 예측했다. '
                 '기준선은 예측 WAR 순위가 보호선수 수 바로 뒤인 선수부터 뽑는다는 규칙이다.</p>')
    parts.append(_table({
        "방법": report.method, "1순위 적중": _percent(report.top1), "상위 5명 적중": _percent(report.top5),
        "상위 10명 적중": _percent(report.top10), "평균 순위": _fixed(report.mean_rank, 1),
    }))
    parts.append("</section>")
    return "\n".join(parts)


def _destination(results: dict[str, pd.DataFrame]) -> str:
    """행선지 예측. 미계약 FA가 남을 확률과 옮긴다면 갈 구단, 최근 시장의 사후 확인, 교차 검증 성적."""
    open_, backtest, report = results["destination_open"], results["destination_backtest"], results["destination_report"]
    parts = ['<section id="destination"><h2>행선지 예측</h2>',
             '<p class="note">FA 한 명이 구단 하나를 고른다고 보고 구단마다 확률을 매긴다(조건부 로짓). 원 소속구단인지, 선수의 나이와 예측 WAR, '
             '그 구단의 같은 포지션 주전 전력, 직전 시즌 승률, 경쟁균형세 상한까지 남은 여유를 쓴다. 선수 본인의 뜻은 모델이 모른다. '
             '과거 이적에서 실제 행선지가 상위 3구단에 든 비율이 절반쯤이라, 후보를 좁히는 참고로만 본다.</p>']
    if len(open_):
        first = open_[open_.order == 1].set_index("player_id")
        teams = open_.assign(text=open_.team + " " + _percent(open_.prob)).groupby("player_id", sort=False).text.agg(", ".join)
        parts.append(f"<h3>{int(open_.fa_year.iloc[0])} 시장 미계약 선수</h3>")
        parts.append('<p class="note">이적 후보 구단의 확률은 구단을 옮긴다고 할 때의 값이다.</p>')
        parts.append(_table({
            "선수": _name(first.index.to_series()), "원 소속": first.prev_team, "남을 확률": _percent(first.p_stay), "옮긴다면 갈 구단": teams.reindex(first.index),
        }))
    moved = backtest[backtest.moved.astype(bool)]
    if len(moved):
        latest = moved[moved.fa_year == moved.fa_year.max()]
        parts.append(f'<h3>{latest.fa_year.iloc[0]} 시장 이적 확인</h3><p class="note">이 시장을 빼고 학습한 모델이 실제 행선지를 다른 구단들 가운데 몇 번째로 꼽았는지다.</p>')
        parts.append(_table({
            "FA": _name(latest.player_id), "이적": latest.prev_team + " → " + latest.new_team, "남을 확률": _percent(latest.p_stay),
            "모델 순위": latest["rank"].map("{:.0f}".format) + " / " + latest.teams.astype(str), "모델 확률": _percent(latest.prob),
        }))
    if len(report):
        parts.append(f'<h3>교차 검증</h3><p class="note">시장 하나를 빼고 학습해 그 시장의 계약 {report.contracts.iloc[0]}건(이적 {report.moved.iloc[0]}건)을 예측했다. '
                     '남을 확률은 Brier 점수(작을수록 좋다)로 보고, 기준선은 모든 선수에게 전체 잔류율을 주는 것이다. 행선지의 기준선은 무작위다.</p>')
        parts.append(_table({
            "방법": report.method, "남을 확률 Brier": _fixed(report.stay_brier, 3), "행선지 1순위 적중": _percent(report.top1),
            "상위 3구단 적중": _percent(report.top3), "평균 순위": _fixed(report.mean_rank, 1),
        }))
    parts.append("</section>")
    return "\n".join(parts)


_RUMOR_SPLITS = {"5겹": "5겹 교차", "앞→뒤": "앞 → 뒤", "뒤→앞": "뒤 → 앞"}


def _rumors(report: pd.DataFrame) -> str:
    """FA 기사 제목 신뢰 등급 분류기 비교. 방법마다 검증 방식별 macro-F1."""
    scores = report.pivot(index="method", columns="split", values="macro_f1").reindex([method for method in METHODS if method in set(report.method)])
    trained = report.drop_duplicates("method").set_index("method").parameters.reindex(scores.index)
    count = f" {report.test.max():.0f}건" if "test" in report and report.test.notna().any() else ""
    return "\n".join([
        '<section id="rumors"><h2>루머 신뢰 등급 분류</h2>',
        f'<p class="note">스토브리그 기사 제목{count}을 공식 발표, 당사자발 구체 보도, 기자 관측, 단순 언급 네 등급으로 나눈다. 제목만 보고 본문은 읽지 않는다. '
        '점수는 네 등급의 F1 평균(macro-F1)이다. 5겹 교차는 같은 계약을 다룬 기사가 학습과 평가에 함께 들어갈 수 있어 후하고, '
        '시장 기간을 나눠 한쪽으로 학습하고 다른 쪽을 평가한 값이 처음 보는 선수와 계약에 대한 성적이다. '
        '"앞 → 뒤"는 2020~2023 시장의 기사로 학습해 2024~2027 시장의 기사를 평가한 것이고 "뒤 → 앞"은 그 반대다. 기사 제목은 싣지 않는다.</p>',
        _table({"방법": scores.index.map(METHODS), "학습한 가중치 수": trained.map("{:,.0f}".format).replace("0", "없음"),
                **{name: _fixed(scores[split], 3) for split, name in _RUMOR_SPLITS.items() if split in scores}}),
        "</section>",
    ])


def _tracker(results: dict[str, pd.DataFrame]) -> str:
    """루머 트래커. 미계약 FA마다 모은 기사 수와 구단별 계약 가능성 지수, 과거 기사로 본 적중률. 기사 제목은 싣지 않는다."""
    parts = ['<section id="tracker"><h2>루머 트래커</h2>',
             '<p class="note">모아 둔 기사 제목에 신뢰 등급을 매기고, 제목에 선수와 함께 나온 구단을 찾아 구단별 루머 점수를 낸다. '
             '점수는 기사마다 등급 가중치(당사자발 1, 기자 관측 0.5, 단순 언급 0)에 최신성(14일마다 절반)을 곱해 더한 값이다. '
             '미계약 선수의 이름이 나온 공식 발표는 FA 공시나 다른 선수의 계약이라 세지 않는다. '
             f'계약 가능성 지수는 팀 핏(행선지 예측의 구단별 확률)을 당사자발 기사 {PRIOR:g}건만큼 믿고 루머 점수와 합친 것이다. '
             '기사가 없으면 지수는 팀 핏과 같다. 제목만 보므로 함께 나왔다고 협상 중이라는 뜻은 아니다. 기사 제목과 본문은 싣지 않는다.</p>']
    if "rumor_tracker" in results:
        board, articles = results["rumor_tracker"], results["rumor_articles"]
        counts = articles.groupby(["player", "label"]).size().unstack(fill_value=0).reindex(columns=LABELS, fill_value=0)
        top = board.sort_values("index", ascending=False).groupby("player_id", sort=False)
        teams = top.head(3).assign(text=lambda rows: rows.team + " " + _percent(rows["index"])).groupby("player_id", sort=False).text.agg(", ".join)
        first = top.head(1).set_index("player_id")
        fit = board.loc[board.groupby("player_id").fit.idxmax()].set_index("player_id").reindex(first.index)
        by_name = counts.reindex(_name(first.index.to_series()), fill_value=0)
        parts.append(f'<h3>{int(board.fa_year.iloc[0])} 시장 미계약 선수 ({board.as_of.iloc[0]} 기준)</h3>')
        parts.append(_table({
            "선수": by_name.index, "원 소속": first.prev_team.to_numpy(),
            **{f"{NAMES[label]} 기사": by_name[label].to_numpy() for label in LABELS},
            "지수가 높은 구단": teams.reindex(first.index).to_numpy(), "팀 핏만 보면": (fit.team + " " + _percent(fit.fit)).to_numpy(),
        }))
    if "rumor_index_report" in results:
        report = results["rumor_index_report"]
        parts.append('<h3>과거 기사로 본 적중률</h3><p class="note">라벨을 붙인 과거 기사 가운데 날짜를 정할 수 있고 계약 전에 나온 것만 써서, '
                     '계약 전날 기준으로 지수가 가장 높은 구단이 실제 계약한 구단인지 본 것이다. 계약 전 기사가 달린 선수가 '
                     f'{int(report.players.iloc[0])}명뿐이라 한두 명 차이는 우연일 수 있다. 로그 가능도는 실제 구단에 준 확률의 로그 평균이고 클수록 좋다.</p>')
        parts.append(_table({
            "대상": report.group, "선수": report.players, "옮긴 선수": report.moved, "원 소속 잔류(기준선)": _percent(report.stay_baseline),
            "팀 핏만": _percent(report.fit), "지수": _percent(report[f"index_{PRIOR:g}"]),
            "로그 가능도(팀 핏)": _fixed(report.fit_log, 2), "로그 가능도(지수)": _fixed(report[f"index_{PRIOR:g}_log"], 2),
        }))
    if "press_grade_report" in results and len(results["press_grade_report"]):
        grades = results["press_grade_report"]
        parts.append('<h3>신뢰 등급·언론사별 보도 성향과 계약 전 구단 언급 적중률</h3>'
                     '<p class="note">계약 발표 전 120일 안에 선수와 구단이 한 제목에 함께 나온 당사자발·기자 관측 기사에서 언급 구단이 실제 계약 구단과 맞았는지 셌다. '
                     '표본이 작아 개별 언론사의 우열보다는 등급별 적중률 차이를 보는 참고치이며, 기사 제목과 링크 원본은 싣지 않는다.</p>')
        parts.append(_table({
            "신뢰 등급": grades.label.map(lambda code: NAMES.get(code, code)),
            "구단 언급 수": grades.claims, "적중 수": grades.hits, "적중률": _percent(grades.hit_rate),
            "이적 선수 언급": grades.moved_claims, "이적 적중률": _percent(grades.moved_hit_rate),
        }))
    if "press_report" in results and len(results["press_report"]):
        pr = results["press_report"]
        parts.append(_table({
            "언론사": pr["press"], "전체 기사": pr.articles,
            "공식 발표": pr.official, "당사자발": pr.sourced, "기자 관측": pr.speculation, "단순 언급": pr.mention,
            "루머 중 당사자발 비중": _percent(pr.sourced_share),
            "계약 전 구단 언급": _fixed(pr.claims, 0), "언급 적중률": _percent(pr.hit_rate),
        }))
    parts.append("</section>")
    return "\n".join(parts)


def _agent(evals: pd.DataFrame) -> str:
    """질의응답 Agent 평가. 실행(모델, 도구 유무)마다 정답 수와 지어낸 숫자가 든 답의 수."""
    rows = []
    for run, group in evals.groupby("run", sort=False):
        grounded = group[group["종류"] != "none"]
        rows.append({
            "답변 모델": run.removesuffix("_baseline"), "도구": "없음(기준선)" if run.endswith("_baseline") else "있음", "질문 수": len(group),
            "정답(낱말 채점)": int(group["정답"].sum()), "지어낸 숫자가 든 답": int(group["지어낸 숫자"].fillna("").astype(str).str.strip().ne("").sum()),
            "근거를 적은 답": f"{int(grounded['근거 표기'].sum())} / {len(grounded)}", "질문당 초(중앙값)": group["초"].median(),
        })
    return "\n".join([
        '<section id="agent"><h2>질의응답 Agent 평가</h2>',
        '<p class="note">직접 만든 질문에 Agent가 답하게 하고 정답 수를 센다. Agent는 이 페이지의 계산 결과와 KBO 규정 조문을 도구로 불러 답하고, '
        '기준선은 같은 모델에게 도구 없이 묻는 것이다. 지어낸 숫자는 답에 나온 숫자 가운데 질문에도 도구 결과에도 없는 것이다. '
        '정답은 정답 낱말이 답에 들어 있는지로 채점해 어림값이고, 도구 결과에 있는 숫자를 엉뚱한 자리에 쓴 답은 지어낸 숫자로 잡히지 않는다.</p>',
        _table(pd.DataFrame(rows).to_dict("list")),
        "</section>",
    ])


def render(results: dict[str, pd.DataFrame]) -> str:
    """pipeline.run()의 결과를 HTML 문서로 만든다."""
    features, verdicts, unsigned = results["fa_features"], results["fa_verdicts"], results["fa_unsigned"]
    fa, projection, standings = results["fa_report"], results["projection_report"], results["standings_report"]
    years = sorted(features.fa_year.unique(), reverse=True)
    links = [f'<a href="#market-{year}">{year} 시장</a>' for year in years]
    links += ['<a href="#bubble">시장 거품 지수</a>', '<a href="#standings">순위 예측</a>']
    if "compensation_report" in results:
        links.append('<a href="#compensation">보상선수 예측</a>')
    if "destination_report" in results:
        links.append('<a href="#destination">행선지 예측</a>')
    if "rumor_report" in results:
        links.append('<a href="#rumors">루머 등급 분류</a>')
    if "rumor_tracker" in results or "rumor_index_report" in results:
        links.append('<a href="#tracker">루머 트래커</a>')
    if "agent_eval" in results:
        links.append('<a href="#agent">Agent 평가</a>')
    links += ['<a href="#scorecard">모델 성적표</a>', '<a href="#sources">데이터 출처</a>']
    parts = [f"<nav>{''.join(links)}</nav>"]
    parts += [_market(year, features, verdicts, unsigned, results["fa_crowd"], fa) for year in years]

    parts.append('<section id="bubble"><h2>시장 거품 지수</h2>')
    parts.append('<p class="note">거품 지수는 그 시장 계약들의 거품도(실제 총액 ÷ 적정 총액 − 1) 중앙값이다. 0보다 크면 그 시장이 앞선 시장들의 시세보다 비쌌다는 뜻이다.</p>')
    if len(fa):
        parts.append(f'<div class="charts">{_bubble_chart(fa)}{_price_chart(fa)}</div>')
    parts.append(_table({
        "시장": fa.fa_year, "계약 수": fa.contracts, "예측 WAR 1당 단가": fa.price_per_war,
        "거품 지수": _percent(fa.bubble_index, signed=True),
    }))
    parts.append("</section>")

    parts.append('<section id="standings">')
    if "standings_forecast" in results:
        forecast = results["standings_forecast"].sort_values("mean_wins", ascending=False)
        parts.append(f"<h2>{forecast.season.iloc[0]} 순위 예측</h2>")
        note = "직전 시즌 득실점으로 구한 기대 승률을 5할 쪽으로 절반 당긴 기준선이다."
        if forecast.from_record.any():
            note += f" 득점과 실점이 입력되지 않은 {forecast.from_record.sum()}개 구단은 실제 승률에서 출발했다."
        note += " FA 반영 열은 구단을 옮긴 FA의 예측 WAR을 승수에 더하고 뺀 값이다. 예측 WAR을 구하지 못한 FA와 그 밖의 선수 이동은 반영하지 않는다."
        parts.append(f'<p class="note">{note}</p>')
        parts.append(_table({
            "구단": forecast.team, "예상 승수": forecast.mean_wins, "평균 순위": forecast.mean_rank,
            "1위 확률": _percent(forecast.p_first), "포스트시즌 확률": _percent(forecast.p_postseason),
            "FA 순증 WAR": forecast.fa_net_war.map("{:+.1f}".format), "FA 반영 승수": forecast.mean_wins_fa,
            "FA 반영 포스트시즌 확률": _percent(forecast.p_postseason_fa),
        }))
        parts.append('<h3>순위 분포</h3><p class="note">시즌을 1만 번 돌렸을 때 각 순위로 마친 비율이다. FA 이동을 반영하기 전의 값이고, 0.5%보다 작은 칸은 비웠다.</p>')
        parts.append(_rank_table(forecast))
    parts.append("</section>")

    if "compensation_report" in results:
        parts.append(_compensation(results))
    if "destination_report" in results:
        parts.append(_destination(results))
    if "rumor_report" in results:
        parts.append(_rumors(results["rumor_report"]))
    if "rumor_tracker" in results or "rumor_index_report" in results:
        parts.append(_tracker(results))
    if "agent_eval" in results:
        parts.append(_agent(results["agent_eval"]))

    parts.append('<section id="scorecard"><h2>모델 성적표</h2>')
    parts.append('<h3>FA 적정가</h3><p class="note">총액 오차(MAPE)를 "예측 WAR × 고정 단가" 기준선과 비교한다. 두 구간 적중률의 목표는 각각 80%와 50%다. 구간은 앞선 시장들을 예측했을 때 실제로 난 오차로 잡는다. 시장 예상가는 적정가 모델에 최근 다섯 시즌의 실적을 더한 것이다. 적정가와 시장 예상가는 계약 연수를 알고 매긴 값이고, 계약 전 예상 총액은 연수까지 예측한 값이다.</p>')
    parts.append(_table({
        "시장": fa.fa_year, "계약 수": fa.contracts, "기준선 MAPE": _percent(fa.mape_baseline),
        "적정가 MAPE": _percent(fa.mape_linear), "시장 예상가 MAPE": _percent(fa.mape_market),
        "80% 구간 적중률": _percent(fa.in_band), "50% 구간 적중률": _percent(fa.in_inner),
        "예상 연수 적중률": _percent(fa.hit_term), "계약 전 예상 총액 MAPE": _percent(fa.mape_presign),
        "계약 전 범위 적중률": _percent(fa.in_presign_band),
    }))
    if "bat_adjust_per_pa" in results.get("league", {}):
        parts.append('<h3>타격 득점의 리그 영점 조정</h3><p class="note">공식 리그 전체 선수의 평균 대비 타격 득점을 더한 뒤, '
                     '합계가 0이 되도록 선수별 타석 비율에 따라 잔차를 뺀다. wOBA는 그대로 유지한다. '
                     '예측은 직전 시즌의 타석당 조정값을 사용한다.</p>')
    if "role_runs" in results.get("batter_values", {}):
        parts.append('<h3>타자 포지션 보정</h3><p class="note">수비 위치별 실제 이닝과 지명타자 선발을 각각 1,458이닝과 162경기 기준으로 환산한다. '
                     '리그 전체의 시즌별 출장량 가중평균을 빼고 선수별로 합산한다. 경기 중 지명타자 교체 시점은 반영하지 않는다. '
                     '미래 시즌은 직전 최대 4년의 역할 구성과 예측 타석으로 추정한다.</p>')
    realized = results["fa_realized"]
    parts.append('<h3>판정 사후 검증</h3><p class="note">평가에 포함된 계약과 선수·시즌을 센다. '
                 '확인된 무출전은 WAR 0으로 포함하고, 미수집·계산 불가 시즌은 비용과 WAR 모두 보류한다. '
                 '다음 FA 계약이 시작되면 이전 계약 집계를 종료한다. 비용은 확인된 기간과 금액을 균등 배분하고, '
                 '별도 확인이 없으면 옵션 포함 발표 총액을 발표 연수로 나눈 추정치다. 실제 지급액은 확인되지 않았다. '
                 '합산 WAR이 0 이하면 단가를 표시하지 않는다.</p>')
    parts.append(_table({
        "판정": realized.verdict, "계약 수": realized.contracts, "평가 시즌": realized.seasons,
        "그중 무출전": realized.absent, "보류 시즌": realized.pending, "비용 추정(억)": _fixed(realized.cost, 1),
        "합산 WAR": _fixed(realized.war, 1), "WAR 1당 추정액(억)": _fixed(realized.cost_per_war, 2), "시즌당 WAR": _fixed(realized.war_per_season, 2),
    }))
    crowd = results["crowd_report"]
    parts.append(f'<h3>팬 예측과 모델</h3><p class="note">팬 {MIN_VOTES}명 이상이 계약 전에 예측한 계약만 센다. 팬 예상은 예측의 중앙값이고, 모델 값은 연수까지 예측한 계약 전 예상 총액이다. 팬은 경쟁 구단이나 구단 사정 같은 기록 밖의 소식을 보고 예측한다.</p>')
    parts.append(_table({
        "시장": crowd.fa_year, "계약 수": crowd.contracts, "팬 예상 MAPE": _percent(crowd.mape_crowd),
        "모델 MAPE": _percent(crowd.mape_model), "팬 예상 연수 적중률": _percent(crowd.hit_term_crowd),
    }))
    if "war_reference_report" in results:
        war = results["war_reference_report"]
        parts.append('<h3>가치 지표</h3><p class="note">별도로 저장한 실험 결과다. 이 표를 현재 포지션 보정의 검증 결과로 해석할 때는 실행 시점을 확인해야 한다. 타자는 포지션 보정을 포함한 공격 WAR(oWAR), '
                     '투수는 선발(70:30)·구원(80:20) 차등 FIP·실점 혼합과 세이브·홀드 레버리지를 반영한 자체 WAR을 공개된 WAR(선수별 시즌 기록 파일)과 견준 것이다. '
                     '순위 상관(스피어먼)이 1에 가까울수록 선수를 같은 순서로 세운다. 공개 WAR은 모델에 쓰지 않는다.</p>')
        parts.append(_table({
            "구분": war.kind, "대상": war["sample"], "시즌": war.seasons, "선수 시즌 수": war.rows, "순위 상관": _fixed(war.spearman, 2),
            "시즌별 순위 상관": _fixed(war.spearman_min, 2) + "~" + _fixed(war.spearman_max, 2), "평균 차이(WAR)": _fixed(war.mean_diff, 2),
        }))
    if "records_report" in results:
        rec = results["records_report"]
        parts.append(f'<h3>기록류 문서 검색</h3><p class="note">KBO 가이드북·레코드북·연감 3권을 표·쪽 단위로 나눈 뒤 질문 {int(rec.questions.iloc[0])}개에서 정답 조각이 상위 후보에 드는지 비교한 것이다. '
                     '은어가 많았던 규정집과 달리 선수 이름·연도·배번이 중심인 기록류 문서에서는 형태소 키워드 검색(BM25)과 문장 임베딩의 순위 역수 합(하이브리드)이 상호 보완한다.</p>')
        parts.append(_table({
            "검색 방법": rec.method, "1위 적중": _percent(rec.top1), "상위 3개": _percent(rec.top3),
            "상위 5개": _percent(rec.top5), "상위 10개": _percent(rec.top10), "MRR": _fixed(rec.mrr, 3), "질문당(ms)": _fixed(rec.query_ms, 1),
        }))
    if "vision_report" in results and len(results["vision_report"]):
        vis = results["vision_report"]
        parts.append(f'<h3>선수·유니폼 시각 인식</h3><p class="note">2026 가이드북의 10개 구단 선수단 상반신 사진 {int(vis.samples.iloc[0]):,d}장으로 '
                     '구단 유니폼 10분류를 5겹 층화 교차 검증한 성적이다. 변형 평가는 촬영 각도·조명 차이를 흉내 내 무작위 크롭·좌우 반전·밝기 변화를 준 사진에서 잰 값이다. '
                     '원본 사진은 저장하거나 배포하지 않는다.</p>')
        parts.append(_table({
            "방법": vis.label, "학습한 가중치 수": vis.parameters.map("{:,.0f}".format),
            "원본 정확도": _percent(vis.cv_acc), "원본 macro-F1": _fixed(vis.cv_f1, 3),
            "변형 정확도": _percent(vis.perturbed_acc), "변형 macro-F1": _fixed(vis.perturbed_f1, 3),
        }))
    parts.append('<h3>성적 예측</h3><p class="note">다음 시즌 WAR의 평균절대오차를 "직전 시즌 그대로" 기준선과 비교한다.</p>')
    parts.append(_table({
        "시즌": projection.season, "구분": projection.role, "선수 수": projection.players,
        "기준선 오차": _fixed(projection.mae_naive, 2), "모델 오차": _fixed(projection.mae_marcel, 2),
    }))
    parts.append('<h3>순위 예측</h3><p class="note">승률의 평균절대오차를 144경기 기준 승수로 바꾼 값을 "직전 시즌 승률 그대로" 기준선과 비교한다.</p>')
    parts.append(_table({
        "시즌": standings.season, "기준선 오차(승)": _fixed(standings.mae_naive * 144, 1),
        "모델 오차(승)": _fixed(standings.mae_win_pct * 144, 1), "순위 상관": _fixed(standings.rank_corr, 2),
    }))
    parts.append("</section>")
    parts.append(_SOURCES)
    return _PAGE.replace("{body}", "\n".join(parts))
