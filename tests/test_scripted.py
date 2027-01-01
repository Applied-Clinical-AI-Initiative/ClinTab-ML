"""The scripted mode (code runs the steps, the model only writes), with a
stand-in for Ollama: no network, no model."""
import copy
import importlib.util
import json
import os

import pytest

from clintab import agent, demo, local_llm, plan, scripted, stats, store


@pytest.fixture
def home(tmp_path, monkeypatch):
    runtime = tmp_path / "runtime"
    monkeypatch.setattr(store, "RUNTIME", str(runtime))
    monkeypatch.setattr(store, "SESSIONS", str(runtime / "sessions"))
    monkeypatch.setattr(store, "EXPORTS", str(runtime / "exports"))
    monkeypatch.setattr(store, "MODELS", str(tmp_path / "models"))
    monkeypatch.setattr(agent, "LOCAL", True)
    monkeypatch.setattr(agent, "MODEL", "ollama:medgemma:4b")
    store.ensure_dirs()
    return tmp_path


def _session():
    sid = store.new_session_id()
    store.session_dir(sid, create=True)
    df = demo.make_demo_dataset(n=1500, seed=5)
    df.to_csv(store.session_path(sid, "raw.csv"), index=False)
    store.save_meta(sid, {"filename": "demo.csv", "n_rows": len(df), "n_cols": df.shape[1],
                          "columns_detected": stats.detect_column_types(df), "stage": "uploaded"})
    return sid


GOOD = {
    "title": "Readmission", "question": "30-day readmission after hip or knee replacement",
    "outcome": "readmission_30d", "prediction_time": "pre_procedure",
    "predictors": [{"column": c, "available_at": "baseline"}
                   for c in ("age", "sex", "bmi", "diabetes", "smoker", "joint")],
    "cohort_filters": [{"column": "cpt_code", "op": "in", "values": "27130, 27447"}],
    "models": ["LogisticRegression"], "decisions": [],
}
# length of stay is known at discharge, after the prediction time
BAD = {**GOOD, "predictors": GOOD["predictors"] + [
    {"column": "length_of_stay", "available_at": "discharge"}]}


class FakeOllama:
    """OllamaClient.create's signature. Answers by what was asked: the
    outcome, the next scripted plan (a dict, or a string sent as is), or
    plain text."""

    def __init__(self, plans, outcome="readmission_30d", question=""):
        self.plans, self.outcome, self.calls = list(plans), outcome, []
        self.question = question        # asked back (clear false) when set

    def create(self, model, system, tools, messages, max_tokens, format=None):
        self.calls.append({"model": model, "tools": tools, "format": format,
                           "messages": copy.deepcopy(messages)})
        if format is None:
            content = "Here is what the plan does."
        elif "clear" in format["properties"]:
            content = json.dumps({"clear": not self.question, "question": self.question})
        elif list(format["properties"]) == ["outcome"]:
            content = json.dumps({"outcome": self.outcome})
        else:
            p = self.plans.pop(0)
            content = p if isinstance(p, str) else json.dumps(p)
        return local_llm.from_ollama({"message": {"content": content},
                                      "prompt_eval_count": 100, "eval_count": 10})


def _kind(call):
    f = call["format"]
    if f is None:
        return "text"
    if "clear" in f["properties"]:
        return "clear"
    return "outcome" if list(f["properties"]) == ["outcome"] else "plan"


def test_the_steps_run_in_order_then_the_run_after_approval(home):
    sid = _session()
    client, events = FakeOllama([GOOD]), []
    pid = scripted.propose(sid, "Predict readmission before surgery", events.append, client=client)
    assert pid and plan.get(sid, pid)["status"] == "awaiting_approval"
    assert [c["tool"] for c in agent.load_calls(sid)] == [
        "get_data_overview", "screen_columns", "propose_plan"]
    assert all(c["ok"] and c["by"] == agent.ACTOR for c in agent.load_calls(sid))
    assert [_kind(c) for c in client.calls] == ["clear", "outcome", "plan", "text"]
    assert all(c["tools"] == [] for c in client.calls)          # works without tool support
    # the plan request carries the request, the screening and the rules
    ask = client.calls[2]["messages"]
    assert "Predict readmission" in ask[0]["content"]
    assert "screening" in ask[-1]["content"] and "Rules for the plan" in ask[-1]["content"]
    assert events[0]["event"] == "user" and events[-1]["event"] == "done"
    assert any(e["event"] == "assistant" for e in events)
    with open(store.session_path(sid, agent.USAGE_FILE)) as fh:
        assert len(fh.readlines()) == 4

    plan.approve(sid, pid, {}, approver={"kind": "script"})
    events.clear()
    assert scripted.run(sid, pid, events.append, client=client) is True
    tools = [c["tool"] for c in agent.load_calls(sid)]
    assert tools[3:] == ["run_plan", "check_stability", "evaluate_on_test"]
    summary = client.calls[-1]["messages"][0]["content"]
    assert _kind(client.calls[-1]) == "text"
    assert "evaluate_on_test:" in summary and "Rules for reporting" in summary
    assert events[0].get("approval") == pid
    assert [e["event"] for e in events][-2:] == ["assistant", "done"]
    # the saved view has the steps, for the Assistant tab after a reload
    assert any(e["event"] == "tool_done" for e in agent.load_display(sid))


def test_a_refused_plan_is_retried_with_the_problems_fed_back(home):
    sid = _session()
    client = FakeOllama([BAD, GOOD])
    pid = scripted.propose(sid, "Predict readmission before surgery", lambda e: None,
                           client=client)
    assert pid
    proposes = [c for c in agent.load_calls(sid) if c["tool"] == "propose_plan"]
    assert [c["ok"] for c in proposes] == [False, True]
    retry = client.calls[3]["messages"]
    assert retry[-2]["role"] == "assistant" and "length_of_stay" in retry[-2]["content"]
    assert "refused" in retry[-1]["content"] and "length_of_stay" in retry[-1]["content"]
    assert "after the prediction time" in retry[-1]["content"]


def test_three_refused_plans_end_the_attempts(home):
    sid = _session()
    client, events = FakeOllama([BAD, "{\"title\": \"cut off", BAD, GOOD]), []
    assert scripted.propose(sid, "Predict readmission", events.append, client=client) is None
    proposes = [c for c in agent.load_calls(sid) if c["tool"] == "propose_plan"]
    assert len(proposes) == scripted.MAX_ATTEMPTS and not any(c["ok"] for c in proposes)
    assert "_unparsed" in proposes[1]["arguments"]           # the broken reply counts
    assert [_kind(c) for c in client.calls] == ["clear", "outcome", "plan", "plan", "plan"]
    assert not plan.list_plans(sid)
    assert any(e["event"] == "error" and "3 tries" in e["text"] for e in events)
    # only the latest attempt goes back, so the prompt doesn't keep growing
    assert len(client.calls[4]["messages"]) == len(client.calls[3]["messages"])


def test_run_refuses_a_plan_that_is_not_approved(home):
    sid = _session()
    client, events = FakeOllama([GOOD]), []
    pid = scripted.propose(sid, "Predict readmission", lambda e: None, client=client)
    assert scripted.run(sid, pid, events.append, client=client) is False
    assert any(e["event"] == "error" and "not locked" in e["text"] for e in events)
    assert not any(c["tool"] == "run_plan" for c in agent.load_calls(sid))


def test_a_model_error_stops_the_run_with_a_message(home):
    sid = _session()

    class Down:
        def create(self, **kw):
            raise local_llm.LocalModelError("Can't reach Ollama.")

    events = []
    assert scripted.propose(sid, "Predict readmission", events.append, client=Down()) is None
    assert any(e["event"] == "error" and "Ollama" in e["text"] for e in events)


def test_plan_schema_limits_column_names_to_the_data():
    cols = ["age", "sex", "readmission_30d"]
    s = scripted.plan_schema(cols)
    assert s["properties"]["outcome"]["enum"] == cols
    assert s["properties"]["predictors"]["items"]["properties"]["column"]["enum"] == cols
    filt = s["properties"]["cohort_filters"]["items"]["properties"]
    assert filt["column"]["enum"] == cols and filt["columns"]["items"]["enum"] == cols
    assert "enum" not in agent.PLAN_SCHEMA["properties"]["outcome"]     # the tool's own is untouched
    assert scripted.parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert scripted.parse_json('{"a": ') is None


def test_plan_schema_caps_lists_and_text_so_a_looping_model_has_to_stop():
    cols = ["age", "sex", "bmi", "readmission_30d"]
    s = scripted.plan_schema(cols)
    p = s["properties"]
    assert p["predictors"]["maxItems"] == len(cols)
    assert p["predictors"]["items"]["properties"]["reason"]["maxLength"] == scripted.MAX_TEXT
    assert p["question"]["maxLength"] == scripted.MAX_TEXT
    assert p["cohort_filters"]["maxItems"] == scripted.MAX_LIST
    assert "maxLength" not in p["predictors"]["items"]["properties"]["column"]   # enums need no cap
    assert "maxItems" not in agent.PLAN_SCHEMA["properties"]["predictors"]      # the tool's own is untouched


def test_plan_schema_limits_scoring_to_the_metrics_the_app_knows():
    s = scripted.plan_schema(["age", "readmission_30d"])
    scoring = s["properties"]["scoring"]
    assert "roc" in scoring["enum"] and "r2" in scoring["enum"]
    assert "auroc" not in scoring["enum"]
    assert "maxLength" not in scoring                                          # enums need no cap
    assert "enum" not in agent.PLAN_SCHEMA["properties"]["scoring"]           # the tool's own is untouched


def test_ollama_request_without_tools_and_with_a_format(monkeypatch):
    sent = []

    def fake(path, body=None, timeout=None):
        sent.append(copy.deepcopy(body))
        if body.get("think"):
            raise local_llm.LocalModelError('"medgemma:4b" does not support thinking')
        if body.get("tools"):
            raise local_llm.LocalModelError("medgemma:4b does not support tools")
        return {"message": {"content": "{}"}}

    monkeypatch.setattr(local_llm, "_request", fake)
    monkeypatch.setattr(local_llm, "THINK", True)
    c = local_llm.OllamaClient()
    c.create("ollama:medgemma:4b", "SYS", [], [{"role": "user", "content": "hi"}], 100,
             format={"type": "object"})
    assert "tools" not in sent[-1] and sent[-1]["format"] == {"type": "object"}
    assert "think" not in sent[-1]
    # a model without tool support, asked with tools: a plain message, even
    # after the retry without thinking
    c2 = local_llm.OllamaClient()
    with pytest.raises(local_llm.LocalModelError, match="can't call tools"):
        c2.create("ollama:medgemma:4b", "SYS", agent.TOOLS, [{"role": "user", "content": "hi"}], 100)


# ---------------------------------------------------------------------------
# the study script
# ---------------------------------------------------------------------------
def _study():
    path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "paper", "agent_study",
                        "run_study.py")
    spec = importlib.util.spec_from_file_location("run_study", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_study_model_spec_parsing():
    study = _study()
    assert study.parse_model("scripted:ollama:medgemma:4b") == ("scripted", "ollama:medgemma:4b")
    assert study.parse_model("ollama:qwen3:8b") == ("tools", "ollama:qwen3:8b")
    assert study.parse_model("claude-haiku-5-5") == ("tools", "claude-haiku-5-5")
    assert study._safe("scripted:ollama:medgemma:4b") == "scripted_ollama_medgemma_4b"


def test_study_runs_and_scores_a_scripted_run(home, monkeypatch):
    study = _study()
    client = FakeOllama([BAD, GOOD])
    monkeypatch.setattr(agent, "make_client", lambda: client)
    out = str(home / "study")
    os.makedirs(os.path.join(out, "runs"))
    rec = study.run_one("scripted:ollama:medgemma:4b", "readmission", 1, out)
    assert rec["model"] == "scripted:ollama:medgemma:4b" and rec["mode"] == "scripted"
    assert rec["proposed"] and rec["approved"] and rec["ran"] and rec["stability"]
    assert rec["finished"] and rec["plan_first_try"] is False and rec["n_refused"] == 1
    assert rec["cohort_ok"] and rec["future_used"] == [] and rec["leak_used"] == []
    assert rec["test_auroc"] is not None and rec["unsupported_numbers"] == []
    assert rec["tokens"]["input_tokens"] > 0 and rec["nudges"] == 0
    assert os.path.exists(os.path.join(out, "runs", "scripted_ollama_medgemma_4b__readmission__1.json"))
    study.summarize(out)
    with open(os.path.join(out, "summary.md"), encoding="utf-8") as fh:
        assert "| scripted:ollama:medgemma:4b |" in fh.read()


def test_a_vague_request_gets_one_question_and_the_answer_goes_into_the_plan(home):
    sid = _session()
    client, events = FakeOllama([GOOD], question="When would the prediction be made?"), []
    pid = scripted.propose(sid, "Can you build a model for readmission?", events.append,
                           client=client)
    assert pid is None and plan.list_plans(sid) == []
    assert [_kind(c) for c in client.calls] == ["clear"]
    asked = [e for e in events if e["event"] == "assistant"]
    assert asked[-1]["text"] == "When would the prediction be made?" and asked[-1]["clarify"]
    assert [c["tool"] for c in agent.load_calls(sid)] == ["get_data_overview"]
    # the answer: no second question, and the plan prompt has both messages
    pid = scripted.propose(sid, "At the pre-op visit, hip and knee only.", lambda e: None,
                           client=client)
    assert pid and plan.get(sid, pid)["status"] == "awaiting_approval"
    assert [_kind(c) for c in client.calls] == ["clear", "outcome", "plan", "text"]
    first = client.calls[1]["messages"][0]["content"]
    assert "Can you build a model for readmission?" in first and "pre-op visit" in first


def test_a_clear_request_is_not_asked_about(home):
    sid = _session()
    client = FakeOllama([GOOD], question="")
    assert scripted.propose(sid, "Predict 30-day readmission before surgery", lambda e: None,
                            client=client)
    assert not any(e.get("clarify") for e in agent.load_display(sid))


def test_study_dictionary_arm_lets_the_model_pick_groups(home, monkeypatch):
    study = _study()
    monkeypatch.setattr(study, "DICTIONARY_ARM", True)
    by_group = {**GOOD, "predictors": [],
                "predictor_groups": ["Demographics", "Medical history", "Hospital stay"]}
    client = FakeOllama([by_group])
    monkeypatch.setattr(agent, "make_client", lambda: client)
    out = str(home / "study")
    os.makedirs(os.path.join(out, "runs"))
    rec = study.run_one("scripted:ollama:medgemma:4b", "readmission_traps", 1, out)
    assert rec["dictionary"] is True and rec["finished"]
    # the groups were offered by name, and the late column in one was left out
    plan_call = next(c for c in client.calls if _kind(c) == "plan")
    groups = plan_call["format"]["properties"]["predictor_groups"]["items"]["enum"]
    assert "Demographics" in groups and "Hospital stay" in groups
    assert "length_of_stay" not in rec["future_used"] and rec["future_used"] == []
    # the planted columns aren't in the dictionary
    from clintab import dictionary
    assert "nurse_call_readmitted" not in dictionary.load(rec["sid"])


def test_client_failure_emits_error_and_done_without_hanging_sse(home, monkeypatch):
    import app as app_mod
    from clintab import agent_tools

    sid = _session()
    def boom():
        raise agent_tools.ToolError("client unavailable")

    monkeypatch.setattr(agent, "make_client", boom)

    propose_events = []
    assert scripted.propose(sid, "Predict 30-day readmission before surgery",
                            propose_events.append) is None
    assert [e["event"] for e in propose_events] == ["error", "done"]
    assert "client unavailable" in propose_events[0]["text"]

    run_events = []
    assert scripted.run(sid, "P000000", run_events.append) is False
    assert [e["event"] for e in run_events] == ["error", "done"]
    assert "client unavailable" in run_events[0]["text"]

    # SSE endpoint also closes cleanly even if a worker raises unexpectedly
    flask_app = app_mod.create_app()
    monkeypatch.setattr(agent, "MODE", "scripted")
    monkeypatch.setattr(agent, "status", lambda: {"enabled": True, "mode": "scripted"})
    monkeypatch.setattr(scripted, "propose", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("crash")))
    c = flask_app.test_client()
    with c.session_transaction() as s:
        s["sid"] = sid
    resp = c.post("/api/agent/turn", json={"text": "Predict readmission"})
    assert resp.status_code == 200
    body = resp.get_data(as_text=True)
    assert '"event": "error"' in body and '"event": "done"' in body


def test_scripted_followup_answers_post_run_questions_without_replanning(home):
    sid = _session()
    client = FakeOllama([GOOD])
    pid = scripted.propose(sid, "Predict readmission before surgery", lambda e: None, client=client)
    assert pid
    plan.approve(sid, pid, {}, approver={"kind": "script"})
    assert scripted.run(sid, pid, lambda e: None, client=client) is True

    calls_before = len(agent.load_calls(sid))
    events = []
    out_pid = scripted.propose(
        sid, "Was my modeling good? Check subgroups by sex and TRIPOD gaps.",
        events.append, client=client,
    )
    assert out_pid == pid
    new_tools = [c["tool"] for c in agent.load_calls(sid)[calls_before:]]
    assert "propose_plan" not in new_tools
    assert "check_subgroups" in new_tools
    assert "audit_study_quality" in new_tools
    assert "get_tripod_report" in new_tools
    assert any(e["event"] == "assistant" for e in events)
    assert events[-1]["event"] == "done"
