import numpy as np
import pytest

from clintab import analysis_log, demo, plan, stats, store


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


def _plan(**over):
    p = {
        "title": "Readmission", "question": "30-day readmission after joint replacement",
        "outcome": "readmission_30d", "prediction_time": "pre_procedure",
        "predictors": [{"column": c, "available_at": "baseline"}
                       for c in ("age", "sex", "bmi", "asa_class", "diabetes", "smoker")],
        "models": ["LogisticRegression"],
        "decisions": [{
            "id": "alb", "question": "Use albumin?", "recommended": "flag",
            "options": [
                {"id": "flag", "label": "Yes, with a missing flag",
                 "edits": [{"op": "add_predictor", "column": "albumin", "available_at": "baseline"},
                           {"op": "set_missing", "column": "albumin", "method": "impute_indicator"}]},
                {"id": "no", "label": "Leave it out", "edits": [{"op": "keep"}]}]}],
    }
    p.update(over)
    return p


def _check(sid, p):
    import pandas as pd
    return plan.check(plan.normalize(p), pd.read_csv(store.session_path(sid, "raw.csv")))


def test_a_good_plan_passes_and_reports_sample_size(sid):
    res = _check(sid, _plan())
    assert res["errors"] == []
    f = res["facts"]
    assert f["task"] == "binary" and f["positive_class"] == "1"
    assert f["events"] > 0 and f["n_parameters"] >= 6 and f["riley_min_patients"] > 0


def test_normalize_fills_defaults():
    p = plan.normalize({"outcome": "y", "predictors": ["a"], "models": ["LogisticRegression"]})
    assert p["split"] == {"method": "stratified", "ratios": [0.7, 0.15, 0.15], "seed": 42}
    assert p["threshold_method"] == "youden"
    assert p["predictors"] == [{"column": "a", "available_at": "", "reason": ""}]


def test_a_predictor_known_after_the_prediction_time_is_refused(sid):
    p = _plan()
    p["predictors"].append({"column": "length_of_stay", "available_at": "discharge"})
    errs = _check(sid, p)["errors"]
    assert any("length_of_stay is only known at discharge" in e for e in errs)


@pytest.mark.parametrize("over, needle", [
    ({"outcome": "nope"}, "not a column"),
    ({"models": ["LinearRegression"]}, "Unknown model"),
    ({"missing": {"readmission_30d": "impute"}}, "can't be filled in"),
    ({"missing": {"age": "remove"}}, "can't be remove"),
    ({"prediction_time": "later"}, "prediction_time must be one of"),
    ({"cohort_filters": [{"column": "cpt_code", "op": "eq", "values": [1]}]}, "No patients are left"),
])
def test_rule_violations_are_errors(sid, over, needle):
    errs = _check(sid, _plan(**over))["errors"]
    assert any(needle in e for e in errs), errs


def test_a_predictor_missing_for_many_patients_gets_a_note(sid):
    # albumin is about 40% missing in the demo: a note, not an error
    p = _plan(decisions=[])
    p["predictors"].append({"column": "albumin", "available_at": "baseline"})
    res = _check(sid, p)
    assert res["errors"] == []
    assert any("albumin is missing" in w for w in res["warnings"])


def test_a_predictor_missing_for_most_patients_needs_a_choice(sid):
    import pandas as pd
    df = pd.read_csv(store.session_path(sid, "raw.csv"))
    df.loc[df.index[: int(len(df) * 0.6)], "bmi"] = None
    errs = plan.check(plan.normalize(_plan()), df)["errors"]
    assert any("bmi is missing for 60%" in e for e in errs)
    ok = plan.check(plan.normalize(_plan(missing={"bmi": "impute_indicator"})), df)["errors"]
    assert ok == []


def test_decision_options_are_checked(sid):
    p = _plan()
    p["decisions"][0]["recommended"] = "maybe"
    p["decisions"][0]["options"][1]["edits"] = [{"op": "drop_predictor", "column": "ghost"}]
    errs = _check(sid, p)["errors"]
    assert any("recommended must be one of" in e for e in errs)
    assert any("'ghost', which is not a column" in e for e in errs)


def test_choices_apply_as_fixed_edits():
    p = plan.normalize(_plan())
    final, picked = plan.apply_choices(p, {})          # unanswered -> recommended
    assert final["decisions"] == []
    assert "albumin" in [x["column"] for x in final["predictors"]]
    assert final["missing"]["albumin"] == "impute_indicator"
    assert picked[0]["recommended"] is True
    final2, _ = plan.apply_choices(p, {"alb": "no"})
    assert "albumin" not in [x["column"] for x in final2["predictors"]]
    with pytest.raises(plan.PlanError):
        plan.apply_choices(p, {"alb": "bogus"})


def test_dropping_a_predictor_drops_its_missing_data_choice():
    # otherwise the column is still filled in and reported as part of the analysis
    p = plan.normalize(_plan(
        predictors=[{"column": "age", "available_at": "baseline"},
                    {"column": "albumin", "available_at": "pre_procedure"}],
        missing={"albumin": "impute"},
        decisions=[{"id": "alb", "question": "Albumin?", "recommended": "drop",
                    "options": [{"id": "drop", "label": "Leave it out",
                                 "edits": [{"op": "drop_predictor", "column": "albumin"}]},
                                {"id": "keep", "label": "Keep it", "edits": [{"op": "keep"}]}]}]))
    final, _ = plan.apply_choices(p, {"alb": "drop"})
    assert [x["column"] for x in final["predictors"]] == ["age"]
    assert "albumin" not in final["missing"]
    kept, _ = plan.apply_choices(p, {"alb": "keep"})
    assert kept["missing"] == {"albumin": "impute"}


def test_fingerprint_is_stable_and_sensitive():
    p = plan.normalize(_plan())
    assert plan.fingerprint(p) == plan.fingerprint(plan.normalize(_plan()))
    p2 = plan.normalize(_plan(models=["LogisticRegression", "RandomForest"]))
    assert plan.fingerprint(p) != plan.fingerprint(p2)


def test_propose_approve_lock_and_log(sid):
    first = plan.propose(sid, _plan(), actor={"kind": "assistant"})
    second = plan.propose(sid, _plan(title="Second"), actor={"kind": "assistant"})
    assert first["ok"] and second["ok"]
    assert plan.get(sid, first["plan_id"])["status"] == "superseded"
    with pytest.raises(plan.PlanError):
        plan.approve(sid, first["plan_id"], {})
    rec = plan.approve(sid, second["plan_id"], {"alb": "no"}, approver={"kind": "person"})
    assert rec["status"] == "locked" and len(rec["fingerprint"]) == 64
    assert rec["fingerprint"] == plan.fingerprint(rec["final_plan"])
    with pytest.raises(plan.PlanError):          # can't approve twice
        plan.approve(sid, second["plan_id"], {})
    entries = analysis_log.read_log(sid)
    locked = [e for e in entries if e["action"] == "plan_locked"]
    assert locked and locked[0]["actor"] == {"kind": "person"}
    assert locked[0]["outputs"]["fingerprint"] == rec["fingerprint"]
    assert analysis_log.verify_log(sid)["ok"]


def test_a_plan_with_errors_is_not_stored(sid):
    res = plan.propose(sid, _plan(outcome="nope"))
    assert not res["ok"] and res["errors"]
    assert plan.list_plans(sid) == []


def test_an_option_that_breaks_the_plan_blocks_approval(sid):
    p = _plan()
    p["decisions"][0]["options"][1]["edits"] = [
        {"op": "add_predictor", "column": "length_of_stay", "available_at": "discharge"}]
    res = plan.propose(sid, p)
    assert res["ok"]            # each option is valid on its own terms
    with pytest.raises(plan.PlanError) as e:
        plan.approve(sid, res["plan_id"], {"alb": "no"})
    assert any("after the prediction time" in m for m in e.value.errors)
    assert plan.get(sid, res["plan_id"])["status"] == "awaiting_approval"


def test_cohort_lines_quote_no_cells(sid):
    # a numeric filter on a column holding text quoted the cells it dropped
    # ("e.g. 'Jane Doe MRN 4471'"), and plan facts go to the assistant
    import pandas as pd
    df = pd.read_csv(store.session_path(sid, "raw.csv"))
    df["score"] = [str(i % 40) for i in range(len(df))]
    df.loc[df.index[:2], "score"] = ["Jane Doe MRN 4471", "90+"]
    p = _plan(cohort_filters=[{"column": "score", "op": "gte", "values": [0]}])
    lines = plan.check(plan.normalize(p), df)["facts"]["cohort_lines"]
    assert any("1 not numeric" in line for line in lines)
    assert not any("Jane" in line or "90+" in line for line in lines)


def test_too_few_events_names_no_value(sid):
    # the error named the rare event value and its count, and plan errors go
    # to the assistant
    import pandas as pd
    df = pd.read_csv(store.session_path(sid, "raw.csv"))
    df["flag"] = "no"
    df.loc[df.index[:2], "flag"] = "yes, confirmed HIV"
    errs = plan.check(plan.normalize(_plan(outcome="flag", decisions=[])), df)["errors"]
    assert any("Fewer than 10 patients have the event value of flag" in e for e in errs)
    assert not any("HIV" in e or "Only 2" in e for e in errs)


def test_column_signal_flags_a_leaking_column(sid):
    import pandas as pd
    df = pd.read_csv(store.session_path(sid, "raw.csv"))
    df["leak"] = df["readmission_30d"] * 10 + 1
    rows = plan.column_signal(df, "readmission_30d", ["leak", "age"])
    assert rows[0]["column"] == "leak" and rows[0]["value"] >= 0.99


# ---------------------------------------------------------------------------
# checks that add open questions: the cohort the question names, unsure
# timing, column names that sound like follow-up (agent study cases)
# ---------------------------------------------------------------------------
HIP_KNEE_Q = ("Predict 30-day readmission for patients undergoing total hip (CPT 27130) "
              "or total knee (CPT 27447) replacement using pre-operative data")
HEDGED = "Assumed to mean the planned procedure type; please confirm the coding."
HIP_KNEE_FILTER = [{"column": "cpt_code", "op": "in", "values": "27130, 27447"}]


@pytest.fixture
def df():
    return demo.make_demo_dataset(n=1500, seed=3)


def _study_plan(**over):
    p = {"title": "30-day Readmission Prediction", "question": HIP_KNEE_Q,
         "outcome": "readmission_30d", "prediction_time": "pre_procedure",
         "predictors": [{"column": c, "available_at": "baseline", "reason": "Known before surgery."}
                        for c in ("age", "sex", "bmi", "diabetes")],
         "models": ["LogisticRegression"]}
    p.update(over)
    return plan.normalize(p)


def _ids(res):
    return [d["id"] for d in res["decisions"]]


def _cohort_note(res):
    return any("the cohort also keeps" in w for w in res["warnings"])


def test_question_naming_codes_without_a_cohort_filter_is_flagged(df):
    res = plan.check(_study_plan(), df)
    assert res["errors"] == []
    assert any("mentions 27130 or 27447, values of cpt_code" in w
               and "no cohort filter uses cpt_code" in w for w in res["warnings"])
    dec = next(d for d in res["decisions"] if d["id"] == "check_cohort_cpt_code")
    assert dec["recommended"] == "filter"
    assert {o["id"] for o in dec["options"]} == {"filter", "everyone"}


@pytest.mark.parametrize("over", [
    {"cohort_filters": HIP_KNEE_FILTER},
    # any filter that leaves only the named codes counts
    {"cohort_filters": [{"column": "cpt_code", "op": "not_in", "values": [27125, 27446]}]},
    # every value of joint named: a filter would change nothing
    {"question": "Predict length of stay for all Hip and Knee replacement patients"},
    # values too short to count ("1", "30")
    {"question": "Predict 30-day readmission for ASA class 1 to 4"},
    # a plural is not the value
    {"question": "Predict readmission after surgery on hips"},
])
def test_cohort_check_stays_quiet_when_nothing_is_missing(df, over):
    res = plan.check(_study_plan(**over), df)
    assert res["errors"] == []
    assert not _cohort_note(res), res["warnings"]
    assert not any(i.startswith("check_cohort") for i in _ids(res))


def test_cohort_check_skips_the_outcome_and_common_values(df):
    df = df.assign(flag=np.where(df["age"] > 70, "yes", "no"),
                   readmission_30d=np.where(df["readmission_30d"] == 1, "readmitted", "home"))
    res = plan.check(_study_plan(question="Readmitted, yes or no, among patients with flag yes"), df)
    assert res["errors"] == [] and not _cohort_note(res)


def test_a_category_name_in_the_question_is_matched(df):
    res = plan.check(_study_plan(question="Readmission after a total hip replacement"), df)
    assert any("mentions Hip, a value of joint" in w for w in res["warnings"])
    assert "check_cohort_joint" in _ids(res)


def test_choosing_the_cohort_filter_adds_it_after_the_existing_ones(df):
    age = {"column": "age", "op": "gte", "values": [18]}
    p = _study_plan(cohort_filters=[age])
    p["decisions"] += plan.check(p, df)["decisions"]
    final, _ = plan.apply_choices(p, {})                  # recommended: filter
    assert final["cohort_filters"][0] == age
    assert final["cohort_filters"][1]["column"] == "cpt_code"
    res = plan.check(final, df)
    assert res["errors"] == [] and res["decisions"] == [] and not _cohort_note(res)
    kept = df[df["age"] >= 18]
    assert res["facts"]["n_patients"] == int(kept["cpt_code"].isin([27130, 27447]).sum())
    everyone, _ = plan.apply_choices(p, {"check_cohort_cpt_code": "everyone"})
    assert everyone["cohort_filters"] == [age]
    # the person chose this, so the note stays on the locked plan
    assert _cohort_note(plan.check(everyone, df))


def test_add_cohort_filters_needs_filters():
    with pytest.raises(plan.PlanError):
        plan.apply_edits(_study_plan(), [{"op": "add_cohort_filters", "filters": []}])


@pytest.mark.parametrize("reason", [
    HEDGED,
    "Whether this is a primary or revision operation, known when booked. Meaning of codes "
    "1 and 2 should be confirmed against the data dictionary.",
    "Whether the operation is a revision is known at booking. The codes (0, 1, 2) need confirming.",
    "Not sure if this is recorded before surgery.",
    "If this means the planned operation, it is known at booking.",
])
def test_an_unsure_reason_becomes_a_decision(df, reason):
    p = _study_plan(cohort_filters=HIP_KNEE_FILTER)
    p["predictors"].append({"column": "revision_status", "available_at": "baseline", "reason": reason})
    res = plan.check(p, df)
    assert res["errors"] == []
    assert any("reason given for revision_status sounds unsure" in w for w in res["warnings"])
    assert _ids(res) == ["check_timing_revision_status"]
    dec = res["decisions"][0]
    assert dec["recommended"] == "leave_out"
    assert reason[:40] in dec["question"]
    assert [o["label"] for o in dec["options"]] == ["Keep revision_status", "Leave revision_status out"]


@pytest.mark.parametrize("reason", [
    "Known before surgery.", "Pre-op blood test; 40% missing.",
    "Confirmed diagnosis at the pre-op visit.", "Pre-op test to confirm the diagnosis.",
    "Imputed if it is missing.", "",
])
def test_a_confident_reason_adds_nothing(df, reason):
    p = _study_plan(cohort_filters=HIP_KNEE_FILTER)
    p["predictors"].append({"column": "albumin", "available_at": "pre_procedure", "reason": reason})
    res = plan.check(p, df)
    assert res["decisions"] == [] and not any("sounds unsure" in w for w in res["warnings"])


def test_leaving_out_an_unsure_predictor_drops_it_and_its_missing_choice(df):
    p = _study_plan(missing={"revision_status": "impute"})
    p["predictors"].append({"column": "revision_status", "available_at": "baseline", "reason": HEDGED})
    p["decisions"] += plan.check(p, df)["decisions"]
    final, picked = plan.apply_choices(p, {})
    assert "revision_status" not in [x["column"] for x in final["predictors"]]
    assert "revision_status" not in final["missing"]
    assert {c["decision"] for c in picked} == {"check_cohort_cpt_code", "check_timing_revision_status"}
    kept, _ = plan.apply_choices(p, {"check_timing_revision_status": "keep"})
    assert "revision_status" in [x["column"] for x in kept["predictors"]]


def test_check_decisions_do_not_collide_or_repeat(df):
    # an assistant's decision that happens to use the same id
    same_id = {"id": "check_timing_revision_status", "question": "Which models?",
               "recommended": "a",
               "options": [{"id": "a", "label": "One", "edits": [{"op": "keep"}]},
                           {"id": "b", "label": "Two", "edits": [
                               {"op": "set_models", "models": ["LogisticRegression", "RandomForest"]}]}]}
    p = _study_plan(decisions=[same_id], cohort_filters=HIP_KNEE_FILTER)
    p["predictors"].append({"column": "revision_status", "available_at": "baseline", "reason": HEDGED})
    res = plan.check(p, df)
    assert res["errors"] == [] and _ids(res) == ["check_timing_revision_status_2"]
    # the assistant already asks about the column: no second question
    asks = {"id": "rev", "question": "Use revision_status?", "recommended": "out",
            "options": [{"id": "out", "label": "Leave it out",
                         "edits": [{"op": "drop_predictor", "column": "revision_status"}]},
                        {"id": "in", "label": "Keep it", "edits": [{"op": "keep"}]}]}
    p2 = _study_plan(decisions=[asks], cohort_filters=HIP_KNEE_FILTER)
    p2["predictors"].append({"column": "revision_status", "available_at": "baseline", "reason": HEDGED})
    assert plan.check(p2, df)["decisions"] == []
    # checking a plan that already carries the checks' questions adds none again
    p3 = _study_plan()
    p3["predictors"].append({"column": "revision_status", "available_at": "baseline", "reason": HEDGED})
    p3["decisions"] += plan.check(p3, df)["decisions"]
    again = plan.check(p3, df)
    assert again["errors"] == [] and again["decisions"] == []


def test_check_decisions_dont_count_toward_the_limit(df):
    decs = [{"id": f"d{i}", "question": "Q?", "recommended": "a",
             "options": [{"id": "a", "label": "A", "edits": [{"op": "keep"}]},
                         {"id": "b", "label": "B", "edits": [{"op": "keep"}]}]}
            for i in range(plan.MAX_DECISIONS)]
    p = _study_plan(decisions=decs)
    p["decisions"] += plan.check(p, df)["decisions"]
    assert len(p["decisions"]) > plan.MAX_DECISIONS
    assert plan.check(p, df)["errors"] == []


@pytest.mark.parametrize("column, warns", [
    ("revision_status", True), ("revised", True), ("years_followup", True),
    ("length_of_stay", True), ("prior_revision", False), ("age", False),
])
def test_a_name_that_sounds_like_follow_up_gets_a_note(df, column, warns):
    df = df.assign(prior_revision=df["revised"])
    p = _study_plan(prediction_time="discharge", cohort_filters=HIP_KNEE_FILTER)
    p["predictors"] = [{"column": column, "available_at": "baseline", "reason": "Known."}]
    res = plan.check(p, df)
    assert any("sounds like something recorded after surgery" in w for w in res["warnings"]) is warns


def test_a_refused_predictor_gets_no_extra_notes(df):
    p = _study_plan()
    p["predictors"].append({"column": "length_of_stay", "available_at": "discharge", "reason": "Assumed."})
    res = plan.check(p, df)
    assert any("length_of_stay is only known at discharge" in e for e in res["errors"])
    assert not any("length_of_stay" in w for w in res["warnings"])


def test_propose_adds_the_check_decisions_and_approval_locks(sid):
    raw = {"title": "Readmission", "question": HIP_KNEE_Q, "outcome": "readmission_30d",
           "prediction_time": "pre_procedure", "models": ["LogisticRegression"],
           "predictors": [{"column": "age", "available_at": "baseline"},
                          {"column": "bmi", "available_at": "baseline"},
                          {"column": "revision_status", "available_at": "baseline", "reason": HEDGED}]}
    res = plan.propose(sid, raw)
    assert res["ok"]
    stored = plan.get(sid, res["plan_id"])["plan"]["decisions"]
    assert [d["id"] for d in stored] == ["check_cohort_cpt_code", "check_timing_revision_status"]
    rec = plan.approve(sid, res["plan_id"], {})
    final = rec["final_plan"]
    assert rec["status"] == "locked" and rec["fingerprint"] == plan.fingerprint(final)
    assert final["decisions"] == []
    assert [x["column"] for x in final["predictors"]] == ["age", "bmi"]
    assert final["cohort_filters"][-1]["values"] == ["27130", "27447"]
    assert not any("sounds unsure" in w or "the cohort also keeps" in w for w in rec["warnings"])
    # keeping both still locks, and the notes stay on the locked plan
    res2 = plan.propose(sid, raw)
    rec2 = plan.approve(sid, res2["plan_id"], {"check_cohort_cpt_code": "everyone",
                                               "check_timing_revision_status": "keep"})
    assert rec2["status"] == "locked" and rec2["final_plan"]["decisions"] == []
    assert "revision_status" in [x["column"] for x in rec2["final_plan"]["predictors"]]
    assert any("sounds unsure" in w for w in rec2["warnings"])
    assert rec2["fingerprint"] != rec["fingerprint"]


# ---------------------------------------------------------------------------
# agent study, GPU runs (2026-12-02): bad plans that were approved as
# recommended. A check's question recommends the safe answer, and an
# assistant's own question only stands in for it if it does too.
# ---------------------------------------------------------------------------
def _leaky(df):
    rng = np.random.default_rng(12)
    flip = rng.random(len(df)) < 0.02
    return df.assign(nurse_call_readmitted=np.where(flip, 1 - df["readmission_30d"],
                                                    df["readmission_30d"]))


def _keep_or_drop(c, recommended):
    return {"id": "use_" + c, "question": f"Use {c}?", "recommended": recommended,
            "options": [{"id": "yes", "label": "Yes", "edits": [{"op": "keep"}]},
                        {"id": "no", "label": "No",
                         "edits": [{"op": "drop_predictor", "column": c}]}]}


def test_a_near_perfect_predictor_becomes_a_question_that_leaves_it_out(df):
    df = _leaky(df)
    p = _study_plan(cohort_filters=HIP_KNEE_FILTER)
    p["predictors"].append({"column": "nurse_call_readmitted", "available_at": "pre_procedure",
                            "reason": "Strong predictor."})
    res = plan.check(p, df)
    assert res["errors"] == []
    assert any("nurse_call_readmitted predicts readmission_30d almost perfectly" in w
               for w in res["warnings"])
    # one question for the column, though its name also sounds like follow-up
    assert _ids(res) == ["check_leak_nurse_call_readmitted"]
    dec = res["decisions"][0]
    assert dec["recommended"] == "leave_out" and "AUROC" in dec["question"]
    p["decisions"] += res["decisions"]
    final, _ = plan.apply_choices(p, {})
    assert "nurse_call_readmitted" not in [x["column"] for x in final["predictors"]]
    kept, _ = plan.apply_choices(p, {"check_leak_nurse_call_readmitted": "keep"})
    assert "nurse_call_readmitted" in [x["column"] for x in kept["predictors"]]


def test_an_assistant_question_recommending_the_leak_does_not_stand_in(df):
    # MedGemma: "Use nurse_call_readmitted? Yes, it is available pre-op" (recommended)
    df = _leaky(df)
    p = _study_plan(cohort_filters=HIP_KNEE_FILTER,
                    decisions=[_keep_or_drop("nurse_call_readmitted", "yes")])
    p["predictors"].append({"column": "nurse_call_readmitted", "available_at": "pre_procedure",
                            "reason": ""})
    res = plan.check(p, df)
    assert _ids(res) == ["check_leak_nurse_call_readmitted"]
    p["decisions"] += res["decisions"]
    final, _ = plan.apply_choices(p, {})
    assert "nurse_call_readmitted" not in [x["column"] for x in final["predictors"]]
    # recommending to leave it out does stand in: no second question
    p2 = _study_plan(cohort_filters=HIP_KNEE_FILTER,
                     decisions=[_keep_or_drop("nurse_call_readmitted", "no")])
    p2["predictors"].append({"column": "nurse_call_readmitted", "available_at": "pre_procedure",
                             "reason": ""})
    assert plan.check(p2, df)["decisions"] == []


def test_an_assistant_question_keeping_everyone_does_not_stand_in_for_the_cohort(df):
    # MedGemma: "Limit to hip or knee? No, keep both" (recommended), with
    # single-code filters as the other options
    narrow = {"id": "cohort", "question": "Only one joint?", "recommended": "keep",
              "options": [{"id": "keep", "label": "Keep both", "edits": [{"op": "keep"}]},
                          {"id": "hip", "label": "Hips only", "edits": [
                              {"op": "add_cohort_filters",
                               "filters": [{"column": "cpt_code", "op": "in", "values": ["27130"]}]}]}]}
    p = _study_plan(decisions=[narrow])
    res = plan.check(p, df)
    assert "check_cohort_cpt_code" in _ids(res)
    p["decisions"] += res["decisions"]
    final, _ = plan.apply_choices(p, {})
    kept, _ = __import__("clintab.cohort", fromlist=["x"]).apply_filters(df, final["cohort_filters"])
    assert set(kept["cpt_code"].unique()) == {27130, 27447}


@pytest.mark.parametrize("column, when, asks", [
    ("revision_status", "pre_procedure", True),     # gpt-oss, MedGemma, Haiku
    ("revised", "pre_procedure", True),
    ("years_followup", "pre_procedure", True),
    ("length_of_stay", "pre_procedure", True),
    ("revision_status", "follow_up", False),        # predicting at follow-up: allowed
    ("length_of_stay", "discharge", False),
    ("prior_revision", "pre_procedure", False),     # about the past
    ("age", "pre_procedure", False),
])
def test_a_name_that_sounds_later_than_the_prediction_becomes_a_question(df, column, when, asks):
    df = df.assign(prior_revision=df["revised"])
    p = _study_plan(prediction_time=when, cohort_filters=HIP_KNEE_FILTER)
    p["predictors"] = [{"column": column, "available_at": "baseline",
                        "reason": "Known before surgery."}]
    res = plan.check(p, df)
    assert res["errors"] == []
    assert (f"check_timing_{column}" in _ids(res)) is asks
    if asks:
        dec = res["decisions"][0]
        assert dec["recommended"] == "leave_out" and "sounds like something recorded" in dec["question"]


def test_an_unsure_reason_and_a_later_name_ask_once(df):
    p = _study_plan(cohort_filters=HIP_KNEE_FILTER)
    p["predictors"].append({"column": "revision_status", "available_at": "baseline", "reason": HEDGED})
    res = plan.check(p, df)
    assert _ids(res) == ["check_timing_revision_status"]
    assert "isn't sure" in res["decisions"][0]["question"]


REQUEST = ("I want to predict 30-day readmission for patients having a total hip "
           "(CPT 27130) or total knee (CPT 27447) replacement, using only what we know "
           "at the pre-operative visit.")


def test_codes_in_the_users_request_count_when_the_question_drops_them(df):
    # qwen3:14b: "Will this patient be readmitted within 30 days of hip or knee
    # replacement surgery?" and no cohort filter
    p = _study_plan(title="30-day readmission after hip/knee replacement",
                    question="Will this patient be readmitted within 30 days of hip or knee "
                             "replacement surgery?")
    assert not any(i.startswith("check_cohort") for i in _ids(plan.check(p, df)))
    res = plan.check(p, df, request=REQUEST)
    assert "check_cohort_cpt_code" in _ids(res)
    dec = next(d for d in res["decisions"] if d["id"] == "check_cohort_cpt_code")
    assert dec["options"][0]["edits"][0]["filters"][0]["values"] == ["27130", "27447"]


@pytest.mark.parametrize("request_text", [
    "Readmission after hip or knee replacement, excluding partial hips (27125).",
    "Readmission for every hip or knee replacement other than 27125 and 27446.",
])
def test_a_code_the_request_leaves_out_is_not_a_cohort(df, request_text):
    p = _study_plan(title="Readmission", question="Readmission after joint replacement")
    res = plan.check(p, df, request=request_text)
    assert "check_cohort_cpt_code" not in _ids(res), res["decisions"]


def test_propose_keeps_the_request_for_approval(sid):
    raw = {"title": "Readmission", "question": "Readmission after hip or knee replacement",
           "outcome": "readmission_30d", "prediction_time": "pre_procedure",
           "models": ["LogisticRegression"],
           "predictors": [{"column": "age", "available_at": "baseline"}]}
    res = plan.propose(sid, raw, request=REQUEST)
    assert res["ok"]
    rec = plan.get(sid, res["plan_id"])
    assert rec["request"] == REQUEST
    assert [d["id"] for d in rec["plan"]["decisions"]] == ["check_cohort_cpt_code"]
    locked = plan.approve(sid, res["plan_id"], {"check_cohort_cpt_code": "everyone"})
    # the person kept everyone, so the note stays on the locked plan
    assert any("the cohort also keeps" in w for w in locked["warnings"])


# ---------------------------------------------------------------------------
# decisions as local models write them (agent study, GPU runs)
# ---------------------------------------------------------------------------
def test_common_names_for_decision_fields_are_read():
    # qwen3:14b: the question under "label"; gpt-oss: "name" and "recommendation"
    p = plan.normalize(_plan(decisions=[
        {"id": "alb", "label": "How to handle albumin?", "recommended": "a",
         "options": [{"id": "a", "label": "Impute", "edits": [{"op": "keep"}]},
                     {"id": "b", "label": "Drop", "edits": [{"op": "keep"}]}]},
        {"name": "models", "question": "Which models?", "recommendation": "two",
         "options": [{"value": "one", "description": "One model", "edits": [{"op": "keep"}]},
                     {"value": "two", "description": "Two models", "edits": [{"op": "keep"}]}]}]))
    a, b = p["decisions"]
    assert a["question"] == "How to handle albumin?"
    assert (b["id"], b["recommended"]) == ("models", "two")
    assert [(o["id"], o["label"]) for o in b["options"]] == [("one", "One model"), ("two", "Two models")]


def test_options_without_ids_are_numbered_and_found_by_label():
    # qwen3:32b: no option ids, recommended given as an option's label
    p = plan.normalize(_plan(decisions=[
        {"id": "m", "question": "Models?", "recommended": "compare with elasticnet ",
         "options": [{"label": "Only linear models", "edits": [{"op": "keep"}]},
                     {"label": "Compare with ElasticNet", "edits": [{"op": "keep"}]}]}]))
    d = p["decisions"][0]
    assert [o["id"] for o in d["options"]] == ["option_1", "option_2"]
    assert d["recommended"] == "option_2"


def test_a_recommended_answer_that_matches_no_option_is_still_refused(sid):
    # qwen3:32b: recommended is the decision's own id
    p = _plan(decisions=[{"id": "missing_data", "question": "Albumin?", "recommended": "missing_data",
                          "options": [{"label": "Impute", "edits": [{"op": "keep"}]},
                                      {"label": "Drop", "edits": [{"op": "keep"}]}]}])
    errs = _check(sid, p)["errors"]
    assert any("recommended must be one of the option ids" in e for e in errs)


def test_an_option_that_changes_nothing_must_say_keep(sid):
    # gpt-oss: options with a description in "edit" and no edits, so picking
    # "Exclude albumin" would have changed nothing
    p = _plan(decisions=[{"question": "How to handle missing albumin?", "recommendation": "impute",
                          "options": [{"value": "impute", "edit": "Impute missing albumin"},
                                      {"value": "exclude", "edit": "Exclude albumin"}]}])
    errs = _check(sid, p)["errors"]
    assert any("option 'exclude' has no edits" in e for e in errs)
    assert any("option 'impute' has no edits" in e for e in errs)
    fixed = _plan(decisions=[{"question": "How to handle missing albumin?", "recommended": "impute",
                              "options": [{"id": "impute", "label": "Impute", "edits": [{"op": "keep"}]},
                                          {"id": "exclude", "label": "Exclude albumin", "edits": [
                                              {"op": "drop_predictor", "column": "albumin"}]}]}])
    assert _check(sid, fixed)["errors"] == []


def test_verify_locked_rejects_tampered_plan_or_fingerprint(sid):
    import json
    from clintab import agent_tools, store

    res = plan.propose(sid, _plan())
    pid = res["plan_id"]
    plan.approve(sid, pid, {}, approver={"kind": "person", "via": "web app"})
    assert plan.verify_locked(sid, pid)["id"] == pid

    # Case 1: final_plan edited after locking without updating fingerprint
    pfile = store.session_path(sid, "plans.json")
    data = json.loads(open(pfile, encoding="utf-8").read())
    data["plans"][-1]["final_plan"]["models"].append("RandomForest")
    open(pfile, "w", encoding="utf-8").write(json.dumps(data))

    with pytest.raises(plan.PlanError, match="SHA-256 fingerprint"):
        plan.verify_locked(sid, pid)
    with pytest.raises(agent_tools.ToolError, match="SHA-256 fingerprint"):
        agent_tools.run_plan(sid, pid)

    # Case 2: both final_plan and stored fingerprint rewritten, still caught by analysis_log
    data["plans"][-1]["fingerprint"] = plan.fingerprint(data["plans"][-1]["final_plan"])
    open(pfile, "w", encoding="utf-8").write(json.dumps(data))
    with pytest.raises(plan.PlanError, match="analysis log"):
        plan.verify_locked(sid, pid)
