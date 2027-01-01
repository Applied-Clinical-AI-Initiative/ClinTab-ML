"""tests for the data dictionary: reading one, attaching it, and what it
changes in the plan check, the data overview and the scripted plan schema."""
import io

import pandas as pd
import pytest

from clintab import agent_tools, demo, plan, scripted, stats, store
from clintab import dictionary


@pytest.fixture
def sid(tmp_path, monkeypatch):
    runtime = tmp_path / "runtime"
    monkeypatch.setattr(store, "RUNTIME", str(runtime))
    monkeypatch.setattr(store, "SESSIONS", str(runtime / "sessions"))
    monkeypatch.setattr(store, "EXPORTS", str(runtime / "exports"))
    monkeypatch.setattr(store, "MODELS", str(tmp_path / "models"))
    store.ensure_dirs()
    s = store.new_session_id()
    store.session_dir(s, create=True)
    df = demo.make_demo_dataset(n=1500, seed=3)
    df.to_csv(store.session_path(s, "raw.csv"), index=False)
    store.save_meta(s, {"filename": "demo.csv", "n_rows": len(df),
                        "columns_detected": stats.detect_column_types(df), "stage": "uploaded"})
    return s


@pytest.fixture
def with_dict(sid):
    dictionary.save(sid, demo.DICTIONARY, source="test")
    return sid


@pytest.fixture
def client(tmp_path, monkeypatch):
    runtime = tmp_path / "runtime"
    monkeypatch.setattr(store, "RUNTIME", str(runtime))
    monkeypatch.setattr(store, "SESSIONS", str(runtime / "sessions"))
    monkeypatch.setattr(store, "EXPORTS", str(runtime / "exports"))
    monkeypatch.setattr(store, "MODELS", str(tmp_path / "models"))
    from app import create_app
    return create_app().test_client()


def _raw(sid):
    return pd.read_csv(store.session_path(sid, "raw.csv"))


def _plan(**over):
    p = {"title": "Readmission", "question": "30-day readmission after joint replacement",
         "outcome": "readmission_30d", "prediction_time": "pre_procedure",
         "predictors": [], "models": ["LogisticRegression"]}
    p.update(over)
    return p


# --- reading a dictionary --------------------------------------------------
def test_parse_reads_rows_and_fills_defaults():
    entries, warnings = dictionary.parse(
        "column,phase,kind,group\nage,baseline,predictor,Demographics\nbmi,baseline,,\n")
    assert entries == {"age": {"phase": "baseline", "kind": "predictor", "group": "Demographics"},
                       "bmi": {"phase": "baseline", "kind": "predictor",
                               "group": dictionary.UNGROUPED}}
    assert warnings == []


def test_parse_names_every_problem():
    with pytest.raises(dictionary.DictionaryError) as e:
        dictionary.parse("column,phase,kind\nage,someday,predictor\nbmi,baseline,guess\n"
                         "age,baseline,predictor\n")
    errs = e.value.errors
    assert len(errs) == 3
    assert "someday" in errs[0] and "guess" in errs[1] and "listed twice" in errs[2]


def test_parse_needs_column_and_phase():
    with pytest.raises(dictionary.DictionaryError):
        dictionary.parse("name,when\nage,baseline\n")


def test_parse_drops_columns_the_data_doesnt_have():
    entries, warnings = dictionary.parse("column,phase\nage,baseline\nghost,baseline\n",
                                         columns=["age", "bmi"])
    assert list(entries) == ["age"]
    assert "ghost" in warnings[0]
    with pytest.raises(dictionary.DictionaryError):
        dictionary.parse("column,phase\nghost,baseline\n", columns=["age"])


def test_the_demo_dictionary_lists_every_demo_column_in_order():
    df = demo.make_demo_dataset(n=200, seed=1)
    assert list(demo.DICTIONARY) == list(df.columns)
    for e in demo.DICTIONARY.values():
        assert e["phase"] in dictionary.PHASES and e["kind"] in dictionary.KINDS
    assert dictionary.PHASES == plan.TIMING


def test_save_and_load_round_trip(sid):
    assert dictionary.load(sid) is None
    dictionary.save(sid, demo.DICTIONARY, source="test")
    assert dictionary.load(sid) == demo.DICTIONARY


def test_for_overview_groups_columns_and_lists_the_unlisted():
    entries = {c: demo.DICTIONARY[c] for c in ("age", "sex", "creatinine")}
    out = dictionary.for_overview(entries, ["age", "sex", "creatinine", "mystery"])
    assert [g["group"] for g in out["groups"]] == ["Demographics", "Pre-op labs"]
    assert out["groups"][1]["known"] == ["pre_procedure"]
    assert out["not_in_dictionary"] == ["mystery"]


# --- groups in a plan --------------------------------------------------------
def test_expand_adds_a_groups_columns_known_by_the_prediction_time():
    p = plan.normalize(_plan(predictor_groups=["Demographics", "Pre-op labs", "Hospital stay"]))
    p, notes, errors = dictionary.expand(p, demo.DICTIONARY)
    assert errors == []
    got = [i["column"] for i in p["predictors"]]
    assert got == ["age", "sex", "bmi", "creatinine", "albumin", "hemoglobin"]
    assert all(i["available_at"] == demo.DICTIONARY[i["column"]]["phase"]
               for i in p["predictors"])
    assert any("left out length_of_stay" in n for n in notes)


def test_expand_never_adds_the_outcome_or_non_predictors():
    p = plan.normalize(_plan(predictor_groups=["Outcomes", "Procedure"],
                             prediction_time="follow_up"))
    p, _, errors = dictionary.expand(p, demo.DICTIONARY)
    assert errors == []
    assert [i["column"] for i in p["predictors"]] == ["joint"]


def test_expand_takes_the_dictionarys_timing_over_the_plans():
    p = plan.normalize(_plan(predictors=[{"column": "length_of_stay",
                                          "available_at": "baseline"}]))
    p, notes, _ = dictionary.expand(p, demo.DICTIONARY)
    assert p["predictors"][0]["available_at"] == "discharge"
    assert "the plan said baseline" in notes[0]


def test_expand_refuses_an_unknown_group():
    p = plan.normalize(_plan(predictor_groups=["Vibes"]))
    _, _, errors = dictionary.expand(p, demo.DICTIONARY)
    assert "Vibes" in errors[0]


# --- the plan check with a dictionary ---------------------------------------
def test_a_late_column_is_refused_even_when_the_plan_says_baseline(with_dict):
    p = plan.normalize(_plan(predictors=[{"column": "age", "available_at": "baseline"},
                                         {"column": "length_of_stay",
                                          "available_at": "baseline"}]))
    res = plan.check(p, _raw(with_dict), dictionary=dictionary.load(with_dict))
    assert any("length_of_stay" in e and "data dictionary" in e for e in res["errors"])


def test_without_a_dictionary_the_plans_timing_is_trusted(sid):
    p = plan.normalize(_plan(predictors=[{"column": "length_of_stay",
                                          "available_at": "baseline"}]))
    res = plan.check(p, _raw(sid))
    assert not any("length_of_stay" in e for e in res["errors"])


def test_a_column_marked_as_an_outcome_cant_be_a_predictor(with_dict):
    p = plan.normalize(_plan(predictors=[{"column": "revised", "available_at": "baseline"}],
                             prediction_time="follow_up"))
    res = plan.check(p, _raw(with_dict), dictionary=dictionary.load(with_dict))
    assert any("revised" in e and "outcome" in e for e in res["errors"])


def test_a_column_the_dictionary_doesnt_list_gets_a_question(with_dict):
    df = _raw(with_dict)
    df["mystery_score"] = range(len(df))
    entries = dictionary.load(with_dict)
    p = plan.normalize(_plan(predictors=[{"column": "age", "available_at": "baseline"},
                                         {"column": "mystery_score",
                                          "available_at": "baseline"}]))
    res = plan.check(p, df, dictionary=entries)
    assert res["errors"] == []
    ids = [d["id"] for d in res["decisions"]]
    assert "check_unlisted_mystery_score" in ids
    q = next(d for d in res["decisions"] if d["id"] == "check_unlisted_mystery_score")
    assert q["recommended"] != "keep"


def test_propose_with_groups_stores_the_expanded_plan(with_dict):
    out = plan.propose(with_dict, _plan(predictor_groups=["Demographics", "Pre-op labs",
                                                           "Hospital stay"]))
    assert out["ok"], out["errors"]
    cols = [i["column"] for i in out["record"]["plan"]["predictors"]]
    assert "age" in cols and "creatinine" in cols and "length_of_stay" not in cols
    assert any("length_of_stay" in w for w in out["warnings"])
    assert out["facts"]["dictionary"]


def test_propose_refuses_groups_without_a_dictionary(sid):
    out = plan.propose(sid, _plan(predictor_groups=["Demographics"]))
    assert not out["ok"] and "no data dictionary" in out["errors"][0]


def test_propose_refuses_an_unknown_group(with_dict):
    out = plan.propose(with_dict, _plan(predictor_groups=["Vibes"]))
    assert not out["ok"] and "Vibes" in out["errors"][0]


def test_approve_checks_against_the_dictionary_again(with_dict):
    out = plan.propose(with_dict, _plan(predictor_groups=["Demographics"]))
    rec = plan.approve(with_dict, out["plan_id"], {})
    assert rec["status"] == "locked"


# --- what the assistant sees ---------------------------------------------------
def test_the_overview_carries_the_dictionary(with_dict):
    out = agent_tools.data_overview(with_dict)
    facts = out["for_assistant"]
    assert {g["group"] for g in facts["dictionary"]["groups"]} >= {"Demographics", "Pre-op labs"}
    age = next(c for c in facts["columns"] if c["name"] == "age")
    assert age["known"] == "baseline" and age["group"] == "Demographics"
    assert "data dictionary" in out["for_user"]["summary"]


def test_the_overview_without_a_dictionary_has_none(sid):
    assert "dictionary" not in agent_tools.data_overview(sid)["for_assistant"]


def test_scripted_schema_limits_groups_to_the_dictionarys():
    cols = list(demo.DICTIONARY)
    groups = list(dictionary.groups(demo.DICTIONARY))
    schema = scripted.plan_schema(cols, groups)
    assert schema["properties"]["predictor_groups"]["items"]["enum"] == groups
    assert "predictor_groups" not in scripted.plan_schema(cols)["properties"]


# --- the app --------------------------------------------------------------------
def test_uploading_the_demo_file_attaches_its_dictionary(client):
    data = client.get("/api/demo.csv").data
    r = client.post("/api/upload", data={"file": (io.BytesIO(data), demo.DEMO_FILENAME)},
                    content_type="multipart/form-data")
    body = r.get_json()
    assert body["dictionary"] is True
    assert dictionary.load(body["session_id"]) == demo.DICTIONARY


def test_uploading_another_file_attaches_none(client):
    df = demo.make_demo_dataset(n=300, seed=2)
    r = client.post("/api/upload",
                    data={"file": (io.BytesIO(df.to_csv(index=False).encode()), "mine.csv")},
                    content_type="multipart/form-data")
    body = r.get_json()
    assert body["dictionary"] is False
    assert dictionary.load(body["session_id"]) is None


def test_the_dictionary_route_attaches_a_users_csv(client):
    df = demo.make_demo_dataset(n=300, seed=2)
    # the dictionary goes to the session the upload started (the cookie)
    client.post("/api/upload",
                data={"file": (io.BytesIO(df.to_csv(index=False).encode()), "mine.csv")},
                content_type="multipart/form-data")
    csv_text = dictionary.to_csv(demo.DICTIONARY) + "ghost,baseline,predictor,Other\n"
    r = client.post("/api/dictionary",
                    data={"file": (io.BytesIO(csv_text.encode()), "dict.csv")},
                    content_type="multipart/form-data")
    body = r.get_json()
    assert r.status_code == 200, body
    assert body["n_columns"] == 16 and "ghost" in body["warnings"][0]
    bad = client.post("/api/dictionary",
                      data={"file": (io.BytesIO(b"column,phase\nage,someday\n"), "d.csv")},
                      content_type="multipart/form-data")
    assert bad.status_code == 400
