"""Weekly retraining: what it replaces, what it keeps, and that nothing it does can break the version in use."""
import json

import numpy as np
import pandas as pd
import pytest

from thameen_engine import weekly
from thameen_engine.engine import Engine
from thameen_engine.train import data_hash, load_current, save, use

N = 300


def rows(n=N, start=0):
    rng = np.random.default_rng(start)
    return pd.DataFrame({"id": [f"a{i}" for i in range(start, start + n)], "price": rng.random(n)})


@pytest.fixture(scope="module")
def eng():
    return Engine()


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Two models saved on 300 rows each; the data and the results of the comparison are set by each test."""
    w = {"land_sale": rows(), "office_sale": rows(start=1000), "old": 30.0, "new": 25.0, "fitted": []}
    both = lambda: pd.concat([w["land_sale"], w["office_sale"]])
    monkeypatch.setattr(weekly, "load_training", lambda url: both())
    monkeypatch.setattr(weekly, "tasks_of", lambda df: [(n, w[n], "real") for n in ("land_sale", "office_sale")])
    monkeypatch.setattr(weekly, "Markets", lambda df: None)
    monkeypatch.setattr(weekly, "old_cod", lambda d, known, alg, ways, *a: {"known_area": w["old"]})

    def fit_all(tasks, markets, jobs):
        w["fitted"] += [t[0] for t in tasks]
        cv = {"known_area": {"baseline": {"measurable": True}, "xgboost": {"cod": w["new"]}}}
        return {t[0]: (f"new {t[0]}", {"algorithm": "xgboost", "basis": "real", "cv": cv, "beats_baseline": True}) for t in tasks}

    monkeypatch.setattr(weekly, "fit_all", fit_all)
    info = {"algorithm": "xgboost", "basis": "real"}
    w["first"] = save({n: f"old {n}" for n in ("land_sale", "office_sale")}, {"land_sale": info, "office_sale": info},
                      {n: list(w[n].id) for n in ("land_sale", "office_sale")}, both(), tmp_path)
    use(w["first"], tmp_path)
    w["run"], w["out"], w["data"] = (lambda: weekly.run(out=tmp_path)), tmp_path, both
    return w


def test_same_prices_change_nothing(world):
    assert world["run"]()["result"] == "unchanged" and not world["fitted"]
    assert load_current(world["out"])[0] == world["first"]


def test_only_the_changed_model_is_replaced_and_the_old_version_stays(world):
    world["land_sale"] = rows(N + 30)
    r = world["run"]()
    version, models, meta = load_current(world["out"])
    assert r["result"] == "replaced" and r["to"] == version != world["first"] and world["fitted"] == ["land_sale"]
    assert models == {"land_sale": "new land_sale", "office_sale": "old office_sale"} and set(meta["models"]) == set(models)
    assert len(json.loads((world["out"] / version / "rows.json").read_text())["land_sale"]) == N + 30
    assert (world["out"] / world["first"] / "models.joblib").exists()
    assert world["run"]()["result"] == "unchanged"


def test_weaker_model_is_not_used_and_not_tried_again_on_the_same_prices(world):
    world["land_sale"], world["new"] = rows(N + 30), 31.0
    assert world["run"]()["result"] == "kept" and world["run"]()["result"] == "unchanged"
    assert world["fitted"] == ["land_sale"] and load_current(world["out"])[0] == world["first"]


def test_tiny_changes_do_not_add_up_to_a_lost_update(world):
    world["land_sale"] = rows(N + 2)
    assert world["run"]()["result"] == "unchanged"
    world["land_sale"] = rows(N + 4)  # counted from the rows the model knew, not from last week
    assert world["run"]()["result"] == "replaced"


def test_missing_data_or_freeze_stops_everything(world):
    full = world["land_sale"]
    world["land_sale"] = full[:200]
    assert world["run"]()["result"] == "stopped" and not world["fitted"]
    world["land_sale"] = rows(N + 30)
    (world["out"] / "FREEZE").touch()
    assert world["run"]()["result"] == "frozen" and not world["fitted"]
    (world["out"] / "FREEZE").unlink()
    assert world["run"]()["result"] == "replaced"


def test_model_that_lost_its_rows_is_kept_for_a_person_to_decide(world):
    world["land_sale"] = rows(N + 30)[20:]  # 20 of its 300 rows were deleted
    r = world["run"]()
    assert r["result"] == "unchanged" and r["by_hand"] == ["land_sale"] and not world["fitted"]


def test_failure_keeps_the_version_in_use(world, monkeypatch):
    world["land_sale"] = rows(N + 30)
    monkeypatch.setattr(weekly, "save", lambda *a, **k: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        world["run"]()
    assert load_current(world["out"])[0] == world["first"]


@pytest.mark.parametrize("old, new, ok", [
    ({"a": 30, "b": 40}, {"a": 29, "b": 40}, True), ({"a": 30}, {"a": 30}, True), ({"a": 30}, {"a": 30.1}, False),
    ({"a": 30, "b": 40}, {"a": 31.5, "b": 30}, False), ({}, {"a": 10}, False)])
def test_better(old, new, ok):
    assert weekly.better(old, new) is ok


def test_old_model_never_sees_the_held_out_rows_or_the_rows_it_did_not_know(eng):
    """Real prices: the comparison is fair only if the old side is fitted on known rows outside the fold."""
    d, seen = eng.rows[(eng.rows.use_type == "land") & ~eng.rows.is_synthetic].reset_index(drop=True), []
    real = weekly.UseModel

    class Spy(real):
        def fit(self, df, **k):
            seen.append(set(df.id))
            return super().fit(df, **k)

    weekly.UseModel = Spy
    try:
        known = set(d.id[:-40])
        cod = weekly.old_cod(d, known, "lightgbm", ["new_area"])
    finally:
        weekly.UseModel = real
    parts = weekly.folds(d, "new_area")
    assert len(seen) == len(parts) and 0 < cod["new_area"] < 200
    for ids, (_, te) in zip(seen, parts):
        assert ids <= known and not ids & set(d.id.iloc[te])


def test_current_version_lists_the_rows_of_every_real_model():
    version, _, meta = load_current()
    known = json.loads((weekly.MODELS / version / "rows.json").read_text(encoding="utf-8"))
    assert {n: len(r) for n, r in known.items()} == {n: i["rows"] for n, i in meta["models"].items() if i["basis"] == "real"}


def test_engine_takes_a_new_version_on_refresh(eng, tmp_path):
    import shutil
    first = tmp_path / eng.version
    shutil.copytree(weekly.MODELS / eng.version, first)
    shutil.copytree(first, tmp_path / "next")
    use(eng.version, tmp_path)
    e = Engine(models=tmp_path)
    before = e.models
    e.refresh()
    assert e.version == eng.version and e.models is before
    use("next", tmp_path)
    e.refresh()
    assert e.version == "next" and e.models is not before
