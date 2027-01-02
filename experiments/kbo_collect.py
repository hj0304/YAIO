"""정규시즌 KBO 표를 시즌별로 저장한다. 기존 캐시와 분석용 CSV는 덮어쓰지 않는다."""

import argparse
import json
import re
import time
from pathlib import Path

import requests
from lxml import html

cache = Path("data/raw/official_review/kbo")
session = requests.Session()


def form(doc):
    d = {
        e.get("name"): e.get("value", "")
        for e in doc.xpath('//input[@type="hidden"][@name]')
    }
    for e in doc.xpath("//select[@name]"):
        opt = e.xpath("option[@selected]") or e.xpath("option")
        if opt:
            d[e.get("name")] = opt[0].get("value", opt[0].text)
    return d


def fetch(url, d=None):
    time.sleep(0.4)
    r = session.post(url, data=d, timeout=20) if d else session.get(url, timeout=20)
    r.raise_for_status()
    return html.fromstring(r.content.decode("utf-8-sig"))


def collect(path, year, col, *, output=cache):
    url = "https://www.koreabaseball.com/Record/Player/" + path + ".aspx"
    file = output / f"{year}_{path.replace('/', '_')}.json"
    if file.exists():
        return
    a = fetch(url)
    d = form(a)
    prefix = next(k for k in d if k.endswith("$hfPage"))[:-6]
    d[prefix + "ddlSeason$ddlSeason"] = str(year)
    d[prefix + "hfOrderByCol"] = col
    d[prefix + "hfOrderBy"] = "DESC"
    d["__EVENTTARGET"] = prefix + "lbtnOrderBy"
    rows = []
    for n in range(1, 40):
        doc = fetch(url, d)
        d = form(doc)
        if not (
            d[prefix + "ddlSeason$ddlSeason"] == str(year)
            and d[prefix + "ddlSeries$ddlSeries"] == "0"
        ):
            raise ValueError("정규시즌 선택 오류")
        if int(d[prefix + "hfPage"]) != n:
            raise ValueError((year, path, n))
        tb = doc.xpath('//table[.//th[normalize-space()="순위"]]')[0]
        cols = [x.text_content().strip() for x in tb.xpath(".//th")]
        block = []
        for tr in tb.xpath(".//tbody/tr"):
            ids = tr.xpath(".//a/@href")
            if not ids:
                continue
            pid = re.search("playerId=(\\d+)", ids[0])[1]
            block.append(
                dict(
                    zip(
                        cols,
                        [x.text_content().strip() for x in tr.xpath("td")],
                        strict=True,
                    ),
                    pid=pid,
                    page=n,
                )
            )
        if not block:
            raise ValueError((year, path, n))
        rows.extend(block)
        if len(block) < 30:
            break
        links = doc.xpath('//a[contains(@id,"ucPager_btnNo")]')
        nxt = [a for a in links if a.text == str(n + 1)]
        if not nxt:
            nxt = doc.xpath(
                '//a[contains(@id,"ucPager_btnNext") and contains(@href,"doPostBack")]'
            )
            if not nxt or n % 5:
                break
        d["__EVENTTARGET"] = nxt[0].get("href").split("'")[1]
    else:
        raise ValueError("pagination")
    if len({(x["pid"], x.get("POS")) for x in rows}) != len(rows):
        if path != "Defense/Basic":
            raise ValueError("선수 중복")
        if output == cache:
            second = cache.parent / "position" / "second"
            second.mkdir(parents=True, exist_ok=True)
            collect(path, year, "DEFEN_INN2_CN", output=second)
            # 별도 정렬로도 중복이 생기므로 두 결과를 합쳐 검증한다.
            import pandas as pd

            from experiments.kbo_positions import reconcile

            other = json.loads((second / file.name).read_text(encoding="utf8"))
            reconcile(
                *(pd.DataFrame(data).assign(season=str(year)) for data in (rows, other))
            )
    file.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf8")
    print(file.name, len(rows), flush=True)


def team_collect(path, year, *, output=cache):
    file = output / f"{year}_team_{path.replace('/', '_')}.json"
    if file.exists():
        return
    url = "https://www.koreabaseball.com/Record/Team/" + path + ".aspx"
    d = form(fetch(url))
    key = next(k for k in d if k.endswith("$ddlSeason$ddlSeason"))
    d[key] = str(year)
    d["__EVENTTARGET"] = key
    doc = fetch(url, d)
    check = form(doc)
    if check[key] != str(year) or check[key.replace("ddlSeason", "ddlSeries")] != "0":
        raise ValueError((year, path))
    tb = doc.xpath('//table[.//th[normalize-space()="순위"]]')[0]
    cols = [x.text_content().strip() for x in tb.xpath(".//thead//th")]
    rows = [
        dict(zip(cols, [x.text_content().strip() for x in tr.xpath("td")], strict=True))
        for tr in tb.xpath(".//tbody/tr")
    ]
    if len({x["팀명"] for x in rows}) != len(rows) or len(rows) < 8:
        raise ValueError(rows)
    file.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("start", type=int)
    parser.add_argument("end", type=int)
    args = parser.parse_args()
    if not 1994 <= args.start <= args.end:
        parser.error("시작 연도와 종료 연도를 확인하세요")
    cache.mkdir(parents=True, exist_ok=True)
    for year in range(args.start, args.end + 1):
        for path, col in [
            ("PitcherBasic/Detail1", "START_CN"),
            ("PitcherBasic/Basic2", "IB_CN"),
            ("HitterBasic/Basic2", "IB_CN"),
            ("PitcherBasic/Basic1", "GAME_CN"),
            ("HitterBasic/Basic1", "PA_CN"),
            ("Runner/Basic", "GAME_CN"),
            ("Defense/Basic", "GAME_CN"),
        ]:
            if (path in {"PitcherBasic/Detail1", "Runner/Basic"} and year < 2001) or (
                "Defense" in path and year < 2008
            ):
                continue
            collect(path, year, col)
        if year >= 2008:
            second = cache.parent / "position" / "second"
            second.mkdir(parents=True, exist_ok=True)
            team_collect("Defense/Basic", year, output=second)
            for path in [
                "Hitter/Basic1",
                "Hitter/Basic2",
                "Pitcher/Basic1",
                "Pitcher/Basic2",
                "Runner/Basic",
            ]:
                team_collect(path, year)


if __name__ == "__main__":
    main()
