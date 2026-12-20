import numpy as np
import pandas as pd

from firespread import job

NOW = pd.Timestamp("2027-02-10 12:00", tz="UTC")


def det(n, hours_ago, clean=True, lat=13.0, event="live-0"):
    return pd.DataFrame({"latitude": np.full(n, lat), "longitude": np.full(n, 76.0), "t": [NOW - pd.Timedelta(hours=hours_ago)] * n, "frp": 1.0, "clean": clean, "event": event})


def picked(*frames, where=lambda lat, lon: "Karnataka", max_fires=10):
    return [e for e, _, _ in job.pick_fires(pd.concat(frames, ignore_index=True), NOW, where, max_fires)]


def test_a_fire_needs_three_passing_recent_detections_in_the_two_states():
    assert picked(det(3, 35)) == ["live-0"]
    assert picked(det(3, 37)) == []                                                        # nothing for more than 36 h
    assert picked(det(2, 1)) == []
    assert picked(det(7, 1), det(3, 1, clean=False)) == ["live-0"]                          # 30 % flagged is still admitted
    assert picked(det(6, 1), det(4, 1, clean=False)) == []
    assert picked(det(3, 1), where=lambda lat, lon: None) == []
    assert picked(det(3, 1), det(5, 1, event="live-1"), max_fires=1) == ["live-1"]          # biggest first


def test_a_detection_in_the_store_and_in_near_real_time_is_one_row_with_the_store_score(monkeypatch):
    monkeypatch.setattr(job, "ForestMask", lambda: type("M", (), {"share": lambda self, a, b: np.ones(len(a))})())
    store = pd.DataFrame({"latitude": [13.0, 13.001, 13.002], "longitude": [76.0] * 3, "frp": 1.0, "bnd333": [1.0, 1.0, 0.2], "p_scar": [0.01, 0.9, 0.9],
                          "date": pd.to_datetime(["2027-02-10"] * 3), "acq_time": [830] * 3})
    nrt = pd.DataFrame({"latitude": [13.0, 13.003], "longitude": [76.0] * 2, "frp": 1.0, "t": [pd.Timestamp("2027-02-10 08:30", tz="UTC")] * 2})
    out = job.merge_detections(store, nrt, 0.035, NOW)
    assert len(out) == 3                                                                   # the duplicate is dropped, the non-forest row too
    assert list(out.clean) == [False, True, True]                                          # flagged by the store; passing; not scored yet
    assert out.event.nunique() == 1
    later = pd.concat([nrt, nrt.assign(latitude=13.004, t=pd.Timestamp("2027-02-10 09:30", tz="UTC"))], ignore_index=True)
    assert set(job.merge_detections(store, later, 0.035, NOW).event) == set(out.event)     # the fire keeps its name in the next run


def test_a_fire_that_cannot_be_posted_is_counted_and_the_others_go():
    sent = []

    class Client:
        def post(self, url, json, headers):
            def check():
                if "b.geojson" in json:
                    raise OSError("refused")
            sent.append(json)
            return type("R", (), {"raise_for_status": staticmethod(check)})()

    body = {"run": "r", "fires": [{"event": e, "lat": 13.0, "lon": 76.0} for e in "ab"], "skipped": [], "unranked": []}
    job.post(body, {e: {f"{e}.geojson": {}} for e in "ab"}, "u", "t", Client())
    assert [f["event"] for f in sent[-1]["fires"]] == ["a"] and sent[-1]["not_ranked"] == 1
    assert not issubclass(job.TooSlow, Exception)                                          # retry loops must not swallow the time limit
