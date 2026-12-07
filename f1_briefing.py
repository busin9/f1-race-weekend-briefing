#!/usr/bin/env python3
"""
F1 Real-Time Fact Briefing & Race-Weekend Intelligence
Author: Daon Bang (@mmina1391)

Collects structured F1 data (schedule, standings, latest results, weather),
renders a deterministic Markdown report, and optionally asks the xAI Grok API
for a Korean briefing and an X-ready summary.

Core rule: when data cannot be collected, the report says so ("확인된 정보 없음")
and the AI is told NOT to fill the gap.

Not collected in this version: FIA Stewards' decisions, penalties, team/driver
news, rumors. These are listed as "not collected" in the report.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

JOLPICA_BASE = "https://api.jolpi.ca/ergast/f1"
OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
XAI_RESPONSES_URL = "https://api.x.ai/v1/responses"
DEFAULT_MODEL = os.getenv("XAI_MODEL", "grok-4.7")  # check xAI docs for currently available models
USER_AGENT = "F1-Fact-Briefing/3.0"
KST = ZoneInfo("Asia/Seoul")
NO_INFO = "확인된 정보 없음"
X_LIMIT = 280  # X weighted character limit

SRC_JOLPICA = "Jolpica F1 API (Ergast-compatible)"
SRC_METEO = "Open-Meteo"

NOT_COLLECTED = [
    "FIA 스튜어드 판정 및 페널티",
    "팀·드라이버 공식 발표 및 언론 보도",
    "패독 루머 / 미확인 주장",
]

GROK_SYSTEM_PROMPT = """너는 F1 레이스 위크엔드 브리핑 작성 보조자야.
반드시 지켜야 할 규칙:
1. 사용자가 준 JSON 데이터에 있는 내용만 사용한다. 데이터에 없는 사실은 절대 추가하거나 추측하지 않는다.
2. status가 "error" 또는 "empty"인 섹션은 "확인된 정보 없음"이라고만 쓴다. 이유를 지어내지 않는다.
3. 날짜, 시간, 순위, 포인트, 드라이버명, 팀명, 기온 등 수치와 고유명사는 데이터 그대로 쓴다.
4. FIA 판정, 페널티, 팀/드라이버 뉴스, 루머는 이번에 수집하지 않았다. 언급하거나 추정하지 않는다.
5. 각 섹션에 데이터의 source 이름을 표기한다.
6. 한국어로, 모바일에서 읽기 쉽게 간결하게 쓴다.
7. 브리핑 끝에 "일정·순위·결과는 Jolpica, 날씨는 Open-Meteo 데이터이며 FIA/F1 공식 자료와 교차검증하지 않았음"을 한 줄로 밝힌다. 이 출력을 팩트체크 완료된 것처럼 표현하지 않는다."""


# --------------------------------------------------------------------------
# HTTP helpers
# --------------------------------------------------------------------------
class BriefingError(Exception):
    """Raised when upstream data or API responses are invalid."""


def fetch_json(url: str, headers: dict[str, str] | None = None, timeout: int = 20) -> dict[str, Any]:
    request_headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    if headers:
        request_headers.update(headers)
    req = urllib.request.Request(url, headers=request_headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise BriefingError(f"HTTP {exc.code} from {url}: {detail or exc.reason}") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise BriefingError(f"Could not reach {url}: {exc}") from exc
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise BriefingError(f"Invalid JSON returned by {url}") from exc
    if not isinstance(payload, dict):
        raise BriefingError(f"Unexpected JSON structure returned by {url}")
    return payload


def jolpica(path: str) -> dict[str, Any]:
    return fetch_json(f"{JOLPICA_BASE}/{path}")


# --------------------------------------------------------------------------
# Collection framework: every section is isolated and never invents data
# --------------------------------------------------------------------------
class NoData(Exception):
    """The source answered, but there is no data (e.g. no sprint held)."""


def collect(fn: Callable[[], Any], source: str) -> dict[str, Any]:
    """Run a collector. status: ok | empty | error."""
    try:
        data = fn()
        if not data:
            return {"status": "empty", "source": source, "data": None, "note": NO_INFO}
        return {"status": "ok", "source": source, "data": data}
    except NoData as exc:
        return {"status": "empty", "source": source, "data": None, "note": str(exc)}
    except (KeyError, TypeError, IndexError, AttributeError) as exc:
        return {"status": "error", "source": source, "data": None,
                "note": f"{NO_INFO} (응답 구조 이상: {type(exc).__name__}: {exc})"}
    except Exception as exc:  # isolate each section so one failure doesn't stop the rest
        return {"status": "error", "source": source, "data": None,
                "note": f"{NO_INFO} (수집 실패: {type(exc).__name__}: {exc})"}


# --------------------------------------------------------------------------
# Time helpers
# --------------------------------------------------------------------------
def parse_utc(date_str: str | None, time_str: str | None) -> datetime | None:
    """Aware datetime for an API date + optional time; None if missing or malformed.

    Jolpica documents times as UTC. A value without offset is treated as UTC;
    a value with an explicit offset is respected.
    """
    if not date_str or not time_str:
        return None
    try:
        d = date.fromisoformat(date_str)
        t = time_str.strip()
        if t.endswith("Z"):
            t = t[:-1] + "+00:00"
        parsed = datetime.fromisoformat(f"{d.isoformat()}T{t}")
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def to_kst(date_str: str | None, time_str: str | None) -> str:
    if not date_str:
        return "TBD"
    try:
        date.fromisoformat(date_str)
    except ValueError:
        return f"{date_str} (invalid date)"
    if not time_str:
        return f"{date_str} (시간 미정)"
    parsed = parse_utc(date_str, time_str)
    if parsed is None:
        return f"{date_str} {time_str} (시간 형식 확인 필요)"
    return parsed.astimezone(KST).strftime("%Y-%m-%d %H:%M KST")


# --------------------------------------------------------------------------
# Collectors
# --------------------------------------------------------------------------
def get_next_race_summary() -> dict[str, Any] | None:
    data = jolpica("current/next.json")
    races = data["MRData"]["RaceTable"]["Races"]  # KeyError on unexpected structure -> reported as error
    if not races:
        return None

    race = races[0]
    circuit = race.get("Circuit", {})
    location = circuit.get("Location", {})

    entries = [("Race", race)]
    for key, label in [
        ("FirstPractice", "FP1"),
        ("SecondPractice", "FP2"),
        ("ThirdPractice", "FP3"),
        ("SprintQualifying", "Sprint Qualifying"),
        ("SprintShootout", "Sprint Shootout"),
        ("Sprint", "Sprint"),
        ("Qualifying", "Qualifying"),
    ]:
        if key in race:
            entries.append((label, race[key]))

    far_future = datetime.max.replace(tzinfo=timezone.utc)
    entries.sort(key=lambda e: parse_utc(e[1].get("date"), e[1].get("time")) or far_future)
    sessions = {label: to_kst(item.get("date"), item.get("time")) for label, item in entries}
    dates = []
    for _, item in entries:
        try:
            dates.append(date.fromisoformat(item["date"]).isoformat())
        except (KeyError, TypeError, ValueError):
            pass
    dates.sort()

    return {
        "season": race.get("season"),
        "round": race.get("round"),
        "race_name": race.get("raceName"),
        "circuit": circuit.get("circuitName"),
        "location": f"{location.get('locality', '')}, {location.get('country', '')}".strip(", "),
        "lat": location.get("lat"),
        "long": location.get("long"),
        "session_dates_utc": dates,
        "sessions_kst": sessions,
        "reference_url": race.get("url"),  # Wikipedia reference, not an official F1 page
        "schedule_note": "Jolpica 일정이며 FIA/F1 공식 발표와 교차검증하지 않음",
    }


def get_driver_standings() -> dict[str, Any]:
    data = jolpica("current/driverStandings.json")
    lists = data["MRData"]["StandingsTable"]["StandingsLists"]
    if not lists:
        raise NoData("시즌 순위 데이터가 아직 없음")
    sl = lists[0]
    rows = []
    for s in sl["DriverStandings"]:
        d = s["Driver"]
        teams = s.get("Constructors") or [{}]
        rows.append({
            "pos": s.get("position"),
            "driver": f"{d.get('givenName', '')} {d.get('familyName', '')}".strip(),
            "team": teams[-1].get("name"),
            "points": s.get("points"),
            "wins": s.get("wins"),
        })
    return {"season": sl.get("season"), "after_round": sl.get("round"), "rows": rows}


def get_constructor_standings() -> dict[str, Any]:
    data = jolpica("current/constructorStandings.json")
    lists = data["MRData"]["StandingsTable"]["StandingsLists"]
    if not lists:
        raise NoData("시즌 순위 데이터가 아직 없음")
    sl = lists[0]
    rows = [{
        "pos": s.get("position"),
        "team": s["Constructor"].get("name"),
        "points": s.get("points"),
        "wins": s.get("wins"),
    } for s in sl["ConstructorStandings"]]
    return {"season": sl.get("season"), "after_round": sl.get("round"), "rows": rows}


def _race_header(race: dict[str, Any]) -> dict[str, Any]:
    return {"season": race.get("season"), "round": race.get("round"),
            "race_name": race.get("raceName"), "date": race.get("date")}


def _result_rows(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for r in items:
        d = r["Driver"]
        rows.append({
            "pos": r.get("position"),
            "driver": f"{d.get('givenName', '')} {d.get('familyName', '')}".strip(),
            "team": r.get("Constructor", {}).get("name"),
            "grid": r.get("grid"),
            "result": (r.get("Time") or {}).get("time") or r.get("status"),
            "status": r.get("status"),
            "points": r.get("points"),
        })
    return rows


def get_last_race_results() -> dict[str, Any]:
    races = jolpica("current/last/results.json")["MRData"]["RaceTable"]["Races"]
    if not races:
        raise NoData("직전 레이스 결과 데이터 없음")
    return {**_race_header(races[0]), "rows": _result_rows(races[0]["Results"])}


def get_last_sprint_results() -> dict[str, Any]:
    races = jolpica("current/last/sprint.json")["MRData"]["RaceTable"]["Races"]
    if not races:
        raise NoData("직전 레이스에 스프린트 데이터 없음 (스프린트가 열리지 않았을 수 있음)")
    return {**_race_header(races[0]), "rows": _result_rows(races[0]["SprintResults"])}


def get_last_qualifying() -> dict[str, Any]:
    races = jolpica("current/last/qualifying.json")["MRData"]["RaceTable"]["Races"]
    if not races:
        raise NoData("직전 레이스 퀄리파잉 데이터 없음")
    rows = []
    for q in races[0]["QualifyingResults"]:
        d = q["Driver"]
        rows.append({
            "pos": q.get("position"),
            "driver": f"{d.get('givenName', '')} {d.get('familyName', '')}".strip(),
            "team": q.get("Constructor", {}).get("name"),
            "q1": q.get("Q1"), "q2": q.get("Q2"), "q3": q.get("Q3"),
        })
    return {**_race_header(races[0]), "rows": rows}


WEATHER_FIELDS = "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max,wind_speed_10m_max"


def describe_weather_code(code: int | None) -> str:
    if code is None:
        return NO_INFO
    if code == 0:
        return "맑음"
    if code == 1:
        return "대체로 맑음"
    if code == 2:
        return "구름 조금"
    if code == 3:
        return "흐림"
    if code in (45, 48):
        return "안개"
    if 51 <= code <= 57:
        return "이슬비"
    if 61 <= code <= 67:
        return "비"
    if 71 <= code <= 77:
        return "눈"
    if 80 <= code <= 82:
        return "소나기"
    if code in (85, 86):
        return "눈 소나기"
    if 95 <= code <= 99:
        return "뇌우"
    return f"기상 코드 {code}"


def get_weather(summary: dict[str, Any] | None, today: datetime | None = None) -> dict[str, Any]:
    if not summary:
        raise NoData("경기 일정 정보가 없어 날씨를 조회할 수 없음")
    if not summary.get("lat") or not summary.get("long") or not summary.get("session_dates_utc"):
        raise NoData("서킷 좌표 또는 세션 날짜가 없음")

    today_d = (today or datetime.now(timezone.utc)).date()
    max_d = today_d + timedelta(days=15)  # Open-Meteo forecast horizon: 16 days
    first = datetime.strptime(summary["session_dates_utc"][0], "%Y-%m-%d").date()
    last = datetime.strptime(summary["session_dates_utc"][-1], "%Y-%m-%d").date()
    if last < today_d:
        raise NoData("이미 지난 일정이라 예보를 제공하지 않음")
    if first > max_d:
        raise NoData("예보 제공 범위(약 16일) 밖이라 아직 조회할 수 없음")
    start = max(first, today_d)
    end = min(last, max_d)

    qs = urllib.parse.urlencode({
        "latitude": summary["lat"], "longitude": summary["long"],
        "daily": WEATHER_FIELDS, "timezone": "auto",
        "start_date": start.isoformat(), "end_date": end.isoformat(),
    })
    daily = fetch_json(f"{OPEN_METEO_URL}?{qs}")["daily"]
    days = []
    for i, date in enumerate(daily["time"]):
        days.append({
            "date_local": date,
            "summary": describe_weather_code(daily["weather_code"][i]),
            "temp_max_c": daily["temperature_2m_max"][i],
            "temp_min_c": daily["temperature_2m_min"][i],
            "rain_probability_pct": daily["precipitation_probability_max"][i],
            "wind_max_kmh": daily["wind_speed_10m_max"][i],
        })
    return {"location": summary.get("location"), "note": "날짜는 세션 UTC 날짜 기준 범위, 예보는 서킷 현지 날짜", "days": days}


def collect_all() -> dict[str, dict[str, Any]]:
    schedule = collect(get_next_race_summary, SRC_JOLPICA)
    return {
        "schedule": schedule,
        "weather": collect(lambda: get_weather(schedule["data"]), SRC_METEO),
        "driver_standings": collect(get_driver_standings, SRC_JOLPICA),
        "constructor_standings": collect(get_constructor_standings, SRC_JOLPICA),
        "last_race": collect(get_last_race_results, SRC_JOLPICA),
        "last_sprint": collect(get_last_sprint_results, SRC_JOLPICA),
        "last_qualifying": collect(get_last_qualifying, SRC_JOLPICA),
    }


# --------------------------------------------------------------------------
# Deterministic Markdown report (no AI involved)
# --------------------------------------------------------------------------
def _unavailable(section: dict[str, Any]) -> str:
    return f"{section.get('note') or NO_INFO}\n"


def _table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join("-" if v in (None, "") else str(v) for v in r) + " |")
    return out


def render_report(c: dict[str, dict[str, Any]], generated_at: datetime | None = None) -> str:
    now = (generated_at or datetime.now(timezone.utc)).astimezone(KST)
    L: list[str] = []

    sch = c["schedule"]
    if sch["status"] == "ok":
        s = sch["data"]
        L += [f"# {s['season']} Round {s['round']}: {s['race_name']}",
              f"- **서킷**: {s['circuit']} ({s['location']})",
              f"- **참고 링크**: {s['reference_url']}",
              f"- **생성 시각**: {now:%Y-%m-%d %H:%M} KST", "",
              "## 세션 일정 (KST)", f"_출처: {sch['source']}_", ""]
        L += [f"- **{name}**: {t}" for name, t in s["sessions_kst"].items()]
        L += ["", f"> 참고: {s['schedule_note']}"]
    else:
        L += ["# F1 브리핑", f"- **생성 시각**: {now:%Y-%m-%d %H:%M} KST", "",
              "## 세션 일정 (KST)", _unavailable(sch).rstrip()]
    L.append("")

    L += ["## 날씨", f"_출처: {c['weather']['source']}_", ""]
    w = c["weather"]
    if w["status"] == "ok":
        L += [f"서킷 위치: {w['data']['location']} ({w['data']['note']})", ""]
        L += _table(["현지 날짜", "날씨", "최고(°C)", "최저(°C)", "강수확률(%)", "최대풍속(km/h)"],
                    [[d["date_local"], d["summary"], d["temp_max_c"], d["temp_min_c"],
                      d["rain_probability_pct"], d["wind_max_kmh"]] for d in w["data"]["days"]])
    else:
        L.append(_unavailable(w).rstrip())
    L.append("")

    for key, title, cols in [
        ("driver_standings", "드라이버 챔피언십", None),
        ("constructor_standings", "컨스트럭터 챔피언십", None),
    ]:
        sec = c[key]
        L += [f"## {title}", f"_출처: {sec['source']}_", ""]
        if sec["status"] == "ok":
            d = sec["data"]
            L += [f"{d['season']} 시즌, Round {d['after_round']} 종료 기준", ""]
            if key == "driver_standings":
                L += _table(["순위", "드라이버", "팀", "포인트", "승"],
                            [[r["pos"], r["driver"], r["team"], r["points"], r["wins"]] for r in d["rows"]])
            else:
                L += _table(["순위", "팀", "포인트", "승"],
                            [[r["pos"], r["team"], r["points"], r["wins"]] for r in d["rows"]])
        else:
            L.append(_unavailable(sec).rstrip())
        L.append("")

    for key, title in [("last_qualifying", "직전 레이스 퀄리파잉"),
                       ("last_sprint", "직전 레이스 스프린트 결과"),
                       ("last_race", "직전 레이스 결과")]:
        sec = c[key]
        L += [f"## {title}", f"_출처: {sec['source']}_", ""]
        if sec["status"] == "ok":
            d = sec["data"]
            L += [f"{d['season']} Round {d['round']} {d['race_name']} ({d['date']})", ""]
            if key == "last_qualifying":
                L += _table(["순위", "드라이버", "팀", "Q1", "Q2", "Q3"],
                            [[r["pos"], r["driver"], r["team"], r["q1"], r["q2"], r["q3"]] for r in d["rows"]])
            else:
                L += _table(["순위", "드라이버", "팀", "그리드", "기록/상태", "포인트"],
                            [[r["pos"], r["driver"], r["team"], r["grid"], r["result"], r["points"]]
                             for r in d["rows"]])
        else:
            L.append(_unavailable(sec).rstrip())
        L.append("")

    L += ["## 이번 버전에서 수집하지 않은 항목", ""]
    L += [f"- {item}: {NO_INFO} (수집 대상 아님)" for item in NOT_COLLECTED]
    return "\n".join(L).rstrip() + "\n"


# --------------------------------------------------------------------------
# Grok (Korean briefing + X summary)
# --------------------------------------------------------------------------
def weighted_len(text: str) -> int:
    """X weighted length: most CJK/Hangul characters count as 2, Latin as 1."""
    total = 0
    for ch in text:
        o = ord(ch)
        light = (o <= 0x10FF) or (0x2000 <= o <= 0x200D) or (0x2010 <= o <= 0x201F) or (0x2032 <= o <= 0x2037)
        total += 1 if light else 2
    return total


def grok_chat(messages: list[dict[str, str]], api_key: str, model: str) -> str:
    """Call the xAI Responses API and return the output text."""
    body = {"model": model, "input": messages}
    req = urllib.request.Request(
        XAI_RESPONSES_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}",
                 "User-Agent": USER_AGENT},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:1000]
        raise BriefingError(f"xAI API returned HTTP {exc.code}: {detail or exc.reason}") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise BriefingError(f"Could not reach xAI API: {exc}") from exc
    try:
        result = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise BriefingError("xAI returned invalid JSON") from exc

    if result.get("status") != "completed":
        err = result.get("error") or result.get("incomplete_details")
        raise BriefingError(f"xAI response did not complete: {err or result.get('status')}")
    parts = []
    for item in result.get("output", []):
        if item.get("type") != "message":
            continue
        for content in item.get("content", []):
            if content.get("type") == "output_text" and content.get("text"):
                parts.append(content["text"])
    if not parts:
        raise BriefingError("xAI response contained no output text")
    return "\n".join(parts).strip()


def generate_korean_briefing(c: dict[str, dict[str, Any]], api_key: str, model: str) -> str:
    data = json.dumps(c, ensure_ascii=False, indent=1)
    return grok_chat([
        {"role": "system", "content": GROK_SYSTEM_PROMPT},
        {"role": "user", "content": "아래 수집 데이터만 사용해 한국어 레이스 위크엔드 브리핑을 작성해줘. "
                                     "섹션: 일정(KST), 날씨, 챔피언십 순위 요약, 직전 레이스 결과 요약.\n\n" + data},
    ], api_key, model)


def generate_x_summary(c: dict[str, dict[str, Any]], api_key: str, model: str) -> tuple[str, bool]:
    """Returns (text, within_limit)."""
    data = json.dumps(c, ensure_ascii=False)
    prompt = ("아래 수집 데이터만 사용해 X(트위터) 게시용 한국어 요약 1개를 써줘. "
              "한글은 글자당 2로 계산해 가중 길이 280 이하(대략 한글 120자 이내)로, 해시태그는 #F1만 쓰고, "
              "데이터에 없는 내용은 쓰지 마. 본문만 출력해.\n\n" + data)
    msgs = [{"role": "system", "content": GROK_SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
    text = grok_chat(msgs, api_key, model)
    if weighted_len(text) <= X_LIMIT:
        return text, True
    msgs += [{"role": "assistant", "content": text},
             {"role": "user", "content": f"가중 길이가 {weighted_len(text)}로 {X_LIMIT}을 넘었어. 더 짧게 다시 써줘. 본문만 출력해."}]
    text = grok_chat(msgs, api_key, model)
    return text, weighted_len(text) <= X_LIMIT


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def format_schedule_markdown(c: dict[str, dict[str, Any]]) -> str:
    sch = c["schedule"]
    if sch["status"] != "ok":
        return f"# F1 Schedule\n\n{sch.get('note') or NO_INFO}"
    s = sch["data"]
    lines = [f"# {s['season']} Round {s['round']}: {s['race_name']}",
             f"- **Circuit**: {s['circuit']} ({s['location']})",
             f"- **Reference** ({sch['source']}): {s['reference_url']}", "", "## Session Schedule (KST)"]
    lines += [f"- **{n}**: {t}" for n, t in s["sessions_kst"].items()]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="F1 Real-Time Fact Briefing generator")
    parser.add_argument("--schedule-only", action="store_true", help="Print only the KST schedule")
    parser.add_argument("--no-grok", action="store_true", help="Print the data report only; skip Grok")
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help=f"xAI Grok model name (default: {DEFAULT_MODEL}; env XAI_MODEL)")
    parser.add_argument("--output-dir", help="Also save report/briefing/X summary files here")
    args = parser.parse_args()

    if args.schedule_only:
        sched = {"schedule": collect(get_next_race_summary, SRC_JOLPICA)}
        print(format_schedule_markdown(sched))
        return 0 if sched["schedule"]["status"] != "error" else 1

    collected = collect_all()
    if all(sec["status"] == "error" for sec in collected.values()):
        print("Error: could not collect any data (check network).", file=sys.stderr)
        for k, sec in collected.items():
            print(f"  - {k}: {sec['note']}", file=sys.stderr)
        return 1

    report = render_report(collected)
    print(report)
    outputs: dict[str, str] = {"f1_report.md": report}
    exit_code = 0

    api_key = os.getenv("XAI_API_KEY")
    if args.no_grok:
        pass
    elif not api_key:
        print("[Info] XAI_API_KEY is not set. Skipping Grok briefing.", file=sys.stderr)
    else:
        try:
            briefing = generate_korean_briefing(collected, api_key, args.model)
            print("\n---\n\n## 한국어 브리핑 (Grok)\n\n" + briefing)
            outputs["f1_briefing_ko.md"] = briefing + "\n"
            x_text, ok = generate_x_summary(collected, api_key, args.model)
            print(f"\n---\n\n## X 게시용 요약 (가중 길이 {weighted_len(x_text)}/{X_LIMIT})\n\n{x_text}")
            if not ok:
                print(f"[Warning] X summary exceeds {X_LIMIT}. Shorten it before posting.", file=sys.stderr)
            outputs["x_summary.txt"] = x_text + "\n"
        except BriefingError as exc:
            print(f"Error calling Grok API: {exc}", file=sys.stderr)
            exit_code = 1

    if args.output_dir:
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        for name, text in outputs.items():
            (out / name).write_text(text, encoding="utf-8")
        print(f"[Info] Saved: {', '.join(outputs)} -> {out}", file=sys.stderr)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
