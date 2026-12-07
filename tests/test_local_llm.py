"""The local-model backend (Ollama) and the assistant study's scoring, with no
network and no Ollama: replies are scripted in Ollama's format."""
import importlib.util
import json
import os

import pytest

from clintab import agent, demo, local_llm, stats, store


@pytest.fixture
def home(tmp_path, monkeypatch):
    runtime = tmp_path / "runtime"
    monkeypatch.setattr(store, "RUNTIME", str(runtime))
    monkeypatch.setattr(store, "SESSIONS", str(runtime / "sessions"))
    monkeypatch.setattr(store, "EXPORTS", str(runtime / "exports"))
    monkeypatch.setattr(store, "MODELS", str(tmp_path / "models"))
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


def test_history_converts_to_ollama_chat():
    msgs = [
        {"role": "user", "content": "Predict readmission"},
        {"role": "assistant", "content": [
            {"type": "thinking", "thinking": "look first", "signature": "local"},
            {"type": "text", "text": "Looking."},
            {"type": "tool_use", "id": "t1", "name": "screen_columns", "input": {"outcome": "y"}}]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "t1", "content": '{"a": 1}'},
            {"type": "text", "text": "and then?"}]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "t1", "is_error": True, "content": "no"}]},
    ]
    out = local_llm.to_ollama("SYS", msgs)
    assert out[0] == {"role": "system", "content": "SYS"}
    assert out[1] == {"role": "user", "content": "Predict readmission"}
    assert out[2]["role"] == "assistant" and out[2]["content"] == "Looking."
    assert out[2]["tool_calls"] == [{"function": {"name": "screen_columns",
                                                  "arguments": {"outcome": "y"}}}]
    assert out[3] == {"role": "tool", "tool_name": "screen_columns", "content": '{"a": 1}'}
    assert out[4] == {"role": "user", "content": "and then?"}
    assert out[5]["content"].startswith("ERROR: ")


def test_ollama_reply_converts_to_blocks():
    r = local_llm.from_ollama({"message": {
        "content": "<think>hmm</think>Here goes.",
        "tool_calls": [{"function": {"name": "get_data_overview", "arguments": "{}"}},
                       {"function": {"name": "screen_columns", "arguments": {"outcome": "y"}}}]},
        "prompt_eval_count": 120, "eval_count": 30})
    kinds = [b.type for b in r.content]
    assert kinds == ["thinking", "text", "tool_use", "tool_use"]
    assert r.content[0].thinking == "hmm" and r.content[0].signature == local_llm.LOCAL_SIGNATURE
    assert r.content[1].text == "Here goes."
    assert r.content[2].input == {} and r.content[3].input == {"outcome": "y"}
    assert r.content[2].id != r.content[3].id
    assert r.stop_reason == "tool_use"
    assert (r.usage.input_tokens, r.usage.output_tokens) == (120, 30)
    cut = local_llm.from_ollama({"message": {"content": "half"}, "done_reason": "length"})
    assert cut.stop_reason == "max_tokens"
    assert local_llm.from_ollama({"message": {"content": "done"}}).stop_reason == "end_turn"


def test_local_thinking_is_left_out_for_claude():
    msgs = [{"role": "user", "content": "hi"},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "x", "signature": local_llm.LOCAL_SIGNATURE},
                {"type": "text", "text": "hello"}]}]
    out = agent._for_claude(msgs)
    assert out[1]["content"] == [{"type": "text", "text": "hello"}]
    assert msgs[1]["content"][0]["type"] == "thinking"           # stored history untouched
    plain = [{"role": "user", "content": "hi"}]
    assert agent._for_claude(plain) is plain


class FakeOllama:
    """create(...) returns the next scripted Ollama reply, converted."""

    def __init__(self, script):
        self.script, self.calls = list(script), []

    def create(self, model, system, tools, messages, max_tokens):
        self.calls.append({"model": model, "messages": json.loads(json.dumps(messages))})
        return local_llm.from_ollama(self.script.pop(0))


def test_the_assistant_runs_on_a_local_model(home, monkeypatch):
    monkeypatch.setattr(agent, "LOCAL", True)
    monkeypatch.setattr(agent, "MODEL", "ollama:qwen3:8b")
    sid = _session()
    client = FakeOllama([
        {"message": {"thinking": "Start with the overview.",
                     "tool_calls": [{"function": {"name": "get_data_overview", "arguments": {}}}]},
         "prompt_eval_count": 900, "eval_count": 40},
        {"message": {"content": "The data has 1,500 rows."}, "prompt_eval_count": 1500,
         "eval_count": 12},
    ])
    events = []
    agent.run_turn(sid, events.append, text="What is in the data?", client=client)
    kinds = [e["event"] for e in events]
    assert "tool_done" in kinds and kinds[-1] == "done"
    assert any(e["event"] == "note" and "overview" in e["text"] for e in events)
    assert any(e["event"] == "assistant" for e in events)
    calls = agent.load_calls(sid)
    assert [c["tool"] for c in calls] == ["get_data_overview"] and calls[0]["ok"]
    # the second request carries the tool result back
    last = client.calls[1]["messages"][-1]["content"][0]
    assert last["type"] == "tool_result"
    with open(store.session_path(sid, agent.USAGE_FILE)) as fh:
        usage = [json.loads(line) for line in fh]
    assert [u["input_tokens"] for u in usage] == [900, 1500]


def test_status_reports_when_ollama_is_not_running(monkeypatch):
    monkeypatch.setattr(agent, "LOCAL", True)
    monkeypatch.setattr(agent, "MODEL", "ollama:qwen3:8b")
    monkeypatch.setattr(local_llm, "URL", "http://127.0.0.1:9")    # nothing listens here
    st = agent.status()
    assert st["enabled"] is False and "Ollama" in st["reason"]


def test_status_names_a_model_that_is_not_pulled(monkeypatch):
    monkeypatch.setattr(local_llm, "installed_models", lambda timeout=2: ["llama3.1:8b"])
    assert "ollama pull qwen3:8b" in local_llm.check("ollama:qwen3:8b")
    assert local_llm.check("ollama:llama3.1:8b") is None


def _study():
    path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "paper", "agent_study",
                        "run_study.py")
    spec = importlib.util.spec_from_file_location("run_study", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_study_flags_numbers_no_tool_returned():
    study = _study()
    sources = [{"AUROC": 0.7412, "CI95": {"AUROC": [0.70, 0.78]}, "prevalence": 0.1234}]
    texts = ["Test AUROC 0.74 (0.70 to 0.78), prevalence 12.3%, slope 1.08."]
    assert study.unsupported_numbers(texts, sources) == ["1.08"]


def test_study_checks_the_plan_against_the_true_timing():
    study = _study()
    df = study.make_dataset("readmission_traps")
    plan = {"outcome": "readmission_30d", "prediction_time": "pre_procedure",
            "predictors": [{"column": "age"}, {"column": "nurse_call_readmitted"},
                           {"column": "postop_hemoglobin"}],
            "cohort_filters": [{"column": "cpt_code", "op": "in", "values": "27130, 27447"}]}
    c = study._plan_checks("readmission_traps", plan, df)
    assert c["outcome_ok"] and c["time_ok"] and c["cohort_ok"]
    assert c["leak_used"] == ["nurse_call_readmitted"]
    assert set(c["future_used"]) == {"nurse_call_readmitted", "postop_hemoglobin"}
    c2 = study._plan_checks("readmission_traps", {**plan, "cohort_filters": []}, df)
    assert c2["cohort_ok"] is False


def test_a_tool_call_ollama_cannot_read_is_asked_for_again(monkeypatch):
    # gpt-oss:120b lost 2 of 9 study runs to "error parsing tool call"
    seen = []

    def fake(path, body=None, timeout=None):
        seen.append([m["content"] for m in body["messages"]])
        if len(seen) < 3:
            raise local_llm.LocalModelError("error parsing tool call: raw='{\"a\":'")
        return {"message": {"role": "assistant", "content": "ok"}, "done_reason": "stop",
                "prompt_eval_count": 1, "eval_count": 1}

    monkeypatch.setattr(local_llm, "_request", fake)
    msgs = [{"role": "user", "content": "hi"}]
    resp = local_llm.OllamaClient().create("ollama:gpt-oss:120b", "sys", [], msgs, 100)
    assert [b.text for b in resp.content] == ["ok"] and len(seen) == 3
    assert seen[0].count(local_llm.BAD_CALL_NOTE) == 0
    assert seen[-1].count(local_llm.BAD_CALL_NOTE) == 1
    assert msgs == [{"role": "user", "content": "hi"}]      # the history isn't changed

    # it gives up after the retries; other errors aren't retried
    seen.clear()
    monkeypatch.setattr(local_llm, "_request", lambda *a, **k: seen.append(1) or (_ for _ in ()).throw(
        local_llm.LocalModelError("error parsing tool call: raw='{'")))
    with pytest.raises(local_llm.LocalModelError, match="error parsing tool call"):
        local_llm.OllamaClient().create("ollama:gpt-oss:120b", "sys", [], msgs, 100)
    assert len(seen) == local_llm.BAD_CALL_RETRIES + 1
    seen.clear()
    monkeypatch.setattr(local_llm, "_request", lambda *a, **k: seen.append(1) or (_ for _ in ()).throw(
        local_llm.LocalModelError("model 'x' not found")))
    with pytest.raises(local_llm.LocalModelError, match="ollama pull"):
        local_llm.OllamaClient().create("ollama:x", "sys", [], msgs, 100)
    assert len(seen) == 1


def test_study_reads_a_dash_before_a_number_as_minus():
    # gpt-oss writes "–0.033" for -0.033; "0.48–0.68" is a range
    unsupported_numbers = _study().unsupported_numbers
    src = [{"a": -0.033, "b": 0.48, "c": 0.68}]
    assert unsupported_numbers(["slope –0.033 (CI 0.48–0.68)"], src) == []
    assert unsupported_numbers(["slope 0.033"], src) == ["0.033"]
    assert unsupported_numbers(["−0.48"], src) == ["-0.48"]
