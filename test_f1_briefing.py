"""Offline tests (no network): python3 -m unittest -v test_f1_briefing"""
import json
import unittest
import urllib.error
from datetime import datetime, timezone
from unittest import mock

import f1_briefing as f


def D(g, fam):
    return {"givenName": g, "familyName": fam}


NEXT = {"MRData": {"RaceTable": {"Races": [{
    "season": "2027", "round": "2", "raceName": "Test GP", "url": "https://example/w",
    "date": "2027-03-22", "time": "05:00:00Z",
    "Circuit": {"circuitName": "Test Circuit",
                "Location": {"lat": "-37.8", "long": "144.9", "locality": "Melbourne", "country": "Australia"}},
    "FirstPractice": {"date": "2027-03-20", "time": "01:30:00Z"},
    "Qualifying": {"date": "2027-03-21", "time": "05:00:00Z"},
    "Sprint": {"date": "2027-03-21", "time": "01:00:00Z"},
    "SprintQualifying": {"date": "2027-03-20", "time": "05:30:00Z"}}]}}}
DS = {"MRData": {"StandingsTable": {"StandingsLists": [{"season": "2027", "round": "1", "DriverStandings": [
    {"position": "1", "points": "25", "wins": "1", "Driver": D("A", "One"), "Constructors": [{"name": "Alpha"}]}]}]}}}
CS = {"MRData": {"StandingsTable": {"StandingsLists": [{"season": "2027", "round": "1", "ConstructorStandings": [
    {"position": "1", "points": "25", "wins": "1", "Constructor": {"name": "Alpha"}}]}]}}}
RES = {"MRData": {"RaceTable": {"Races": [{"season": "2027", "round": "1", "raceName": "Opener GP", "date": "2027-03-08",
    "Results": [{"position": "1", "grid": "2", "status": "Finished", "points": "25",
                 "Time": {"time": "1:30:00.000"}, "Driver": D("A", "One"), "Constructor": {"name": "Alpha"}}]}]}}}
QUAL = {"MRData": {"RaceTable": {"Races": [{"season": "2027", "round": "1", "raceName": "Opener GP", "date": "2027-03-08",
    "QualifyingResults": [{"position": "1", "Driver": D("B", "Two"), "Constructor": {"name": "Beta"},
                           "Q1": "1:20.1", "Q2": "1:19.5", "Q3": "1:18.9"}]}]}}}
EMPTY = {"MRData": {"RaceTable": {"Races": []}}}
WX = {"daily": {"time": ["2027-03-20", "2027-03-21"], "weather_code": [0, 61],
                "temperature_2m_max": [24, 19], "temperature_2m_min": [14, 12],
                "precipitation_probability_max": [5, 70], "wind_speed_10m_max": [15, 30]}}
NOW = datetime(2027, 3, 18, tzinfo=timezone.utc)


def router(url, **kw):
    for key, val in [("next.json", NEXT), ("driverStandings", DS), ("constructorStandings", CS),
                     ("last/results", RES), ("last/sprint", EMPTY), ("last/qualifying", QUAL), ("open-meteo", WX)]:
        if key in url:
            return val
    raise AssertionError(url)


class TimeTests(unittest.TestCase):
    def test_kst(self):
        self.assertEqual(f.to_kst("2027-03-22", "05:00:00Z"), "2027-03-22 14:00 KST")
        self.assertEqual(f.to_kst("2027-03-22", "05:00:00"), "2027-03-22 14:00 KST")
        self.assertEqual(f.to_kst("2027-03-22", "05:00:00+01:00"), "2027-03-22 13:00 KST")

    def test_missing_or_bad(self):
        self.assertEqual(f.to_kst(None, None), "TBD")
        self.assertIn("시간 미정", f.to_kst("2027-03-22", None))
        self.assertIn("invalid date", f.to_kst("2027-13-40", "05:00:00Z"))
        self.assertIn("확인 필요", f.to_kst("2027-03-22", "garbage"))


class CollectTests(unittest.TestCase):
    def setUp(self):
        with mock.patch.object(f, "fetch_json", side_effect=router):
            self.c = f.collect_all()
            self.c["weather"] = f.collect(lambda: f.get_weather(self.c["schedule"]["data"], today=NOW), f.SRC_METEO)

    def test_statuses_and_order(self):
        self.assertEqual({k: v["status"] for k, v in self.c.items()},
                         {"schedule": "ok", "weather": "ok", "driver_standings": "ok", "constructor_standings": "ok",
                          "last_race": "ok", "last_sprint": "empty", "last_qualifying": "ok"})
        self.assertEqual(list(self.c["schedule"]["data"]["sessions_kst"]),
                         ["FP1", "Sprint Qualifying", "Sprint", "Qualifying", "Race"])

    def test_report_marks_missing_and_not_collected(self):
        r = f.render_report(self.c, NOW)
        self.assertIn("스프린트가 열리지 않았을 수 있음", r)
        self.assertIn("FIA 스튜어드 판정 및 페널티: 확인된 정보 없음", r)
        self.assertIn("교차검증하지 않음", r)

    def test_weather_window(self):
        s = self.c["schedule"]["data"]
        far = f.collect(lambda: f.get_weather(s, today=datetime(2027, 1, 1, tzinfo=timezone.utc)), "x")
        past = f.collect(lambda: f.get_weather(s, today=datetime(2027, 4, 1, tzinfo=timezone.utc)), "x")
        self.assertEqual((far["status"], past["status"]), ("empty", "empty"))

    def test_failure_isolation(self):
        def r2(url, **kw):
            if "driverStandings" in url:
                raise f.BriefingError("boom")
            return router(url)
        with mock.patch.object(f, "fetch_json", side_effect=r2):
            c = f.collect_all()
        self.assertEqual((c["driver_standings"]["status"], c["last_race"]["status"]), ("error", "ok"))
        self.assertIn("수집 실패", f.render_report(c, NOW))

    def test_malformed_structure(self):
        with mock.patch.object(f, "fetch_json", return_value={"unexpected": 1}):
            c = f.collect_all()
        self.assertEqual(c["schedule"]["status"], "error")
        self.assertIn("응답 구조 이상", c["schedule"]["note"])
        f.render_report(c, NOW)  # must not crash


class GrokTests(unittest.TestCase):
    def _resp(self, payload):
        m = mock.MagicMock()
        m.__enter__.return_value.read.return_value = json.dumps(payload).encode()
        return m

    def test_responses_parsing(self):
        ok = {"status": "completed", "output": [{"type": "reasoning"},
              {"type": "message", "content": [{"type": "output_text", "text": "안녕"}]}]}
        with mock.patch("urllib.request.urlopen", return_value=self._resp(ok)):
            self.assertEqual(f.grok_chat([{"role": "user", "content": "x"}], "k", "m"), "안녕")

    def test_incomplete_and_empty(self):
        for payload in ({"status": "incomplete"}, {"status": "completed", "output": []}):
            with mock.patch("urllib.request.urlopen", return_value=self._resp(payload)):
                with self.assertRaises(f.BriefingError):
                    f.grok_chat([], "k", "m")

    def test_http_error_detail(self):
        err = urllib.error.HTTPError("u", 401, "Unauthorized", {}, mock.MagicMock(read=lambda: b"bad key"))
        with mock.patch("urllib.request.urlopen", side_effect=err):
            with self.assertRaisesRegex(f.BriefingError, "401.*bad key"):
                f.grok_chat([], "k", "m")

    def test_x_summary_retry(self):
        self.assertEqual((f.weighted_len("abc"), f.weighted_len("한글")), (3, 4))
        calls = []
        def chat(msgs, key, model):
            calls.append(len(msgs))
            return "한" * 200 if len(calls) == 1 else "짧은 요약 #F1"
        with mock.patch.object(f, "grok_chat", side_effect=chat):
            text, ok = f.generate_x_summary({}, "k", "m")
        self.assertTrue(ok)
        self.assertEqual(calls, [2, 4])
        with mock.patch.object(f, "grok_chat", return_value="한" * 200):
            self.assertFalse(f.generate_x_summary({}, "k", "m")[1])


if __name__ == "__main__":
    unittest.main()
