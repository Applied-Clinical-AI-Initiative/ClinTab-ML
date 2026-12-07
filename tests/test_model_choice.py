"""The Assistant tab's model picker: what it offers, switching, remembering
the pick, and scripted mode from the page. No network, no model."""
import json
import os

import pytest

from clintab import agent, local_llm, store

LOCAL_MODELS = [{"name": "medgemma:27b", "tools": False}, {"name": "qwen3:14b", "tools": True}]


@pytest.fixture
def home(tmp_path, monkeypatch):
    runtime = tmp_path / "runtime"
    monkeypatch.setattr(store, "RUNTIME", str(runtime))
    monkeypatch.setattr(store, "SESSIONS", str(runtime / "sessions"))
    monkeypatch.setattr(store, "EXPORTS", str(runtime / "exports"))
    monkeypatch.setattr(store, "MODELS", str(tmp_path / "models"))
    monkeypatch.delenv("CLINTAB_AGENT", raising=False)
    store.ensure_dirs()
    monkeypatch.setattr(local_llm, "available", lambda timeout=5: LOCAL_MODELS)
    monkeypatch.setattr(local_llm, "check", lambda model: None)
    monkeypatch.setattr(agent, "_claude_problem", lambda: None)
    old = agent.CHOICE
    yield tmp_path
    agent._configure(old)           # the module settings are shared by every test


def _ids():
    return [m["id"] for m in agent.choices()["models"]]


def test_parse_choice():
    assert agent.parse_choice("scripted:ollama:gemma3:27b") == ("scripted", "ollama:gemma3:27b")
    assert agent.parse_choice("ollama:qwen3:14b") == ("tools", "ollama:qwen3:14b")
    assert agent.parse_choice("claude-opus-5-5") == ("tools", "claude-opus-5-5")


def test_the_picker_offers_claude_and_each_local_model(home):
    agent._configure("claude-haiku-5-5")
    ids = _ids()
    assert ids[:3] == ["claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5"]
    # a model that can call tools is offered both ways; one that can't, scripted only
    assert "ollama:qwen3:14b" in ids and "scripted:ollama:qwen3:14b" in ids
    assert "scripted:ollama:medgemma:27b" in ids and "ollama:medgemma:27b" not in ids
    assert agent.choices()["current"] == "claude-haiku-5-5"


def test_without_ollama_the_claude_models_are_still_offered(home, monkeypatch):
    def down(timeout=5):
        raise local_llm.LocalModelError("Can't reach Ollama.")
    monkeypatch.setattr(local_llm, "available", down)
    agent._configure("claude-haiku-5-5")
    out = agent.choices()
    assert [m["local"] for m in out["models"]] == [False, False, False]
    assert out["ollama"] == "Can't reach Ollama."


def test_claude_without_a_key_is_offered_but_not_ready(home, monkeypatch):
    monkeypatch.setattr(agent, "_claude_problem", lambda: "No Claude API key found.")
    agent._configure("ollama:qwen3:14b")
    claude = [m for m in agent.choices()["models"] if not m["local"]]
    assert all(not m["ready"] and m["why"] == "No Claude API key found." for m in claude)
    with pytest.raises(agent.tools_mod.ToolError, match="No Claude API key"):
        agent.use_model("claude-sonnet-5-5")
    assert agent.CHOICE == "ollama:qwen3:14b"


def test_a_model_set_at_start_and_not_on_offer_is_listed_first(home):
    agent._configure("ollama:llama9:1b")
    out = agent.choices()
    assert out["models"][0]["id"] == "ollama:llama9:1b"


def test_switching_sets_everything_and_is_remembered(home):
    agent._configure("claude-haiku-5-5")
    st = agent.use_model("scripted:ollama:medgemma:27b")
    assert st["enabled"] and st["mode"] == "scripted" and st["model"] == "ollama:medgemma:27b"
    assert agent.LOCAL and agent.MODE == "scripted" and agent.MODEL == "ollama:medgemma:27b"
    assert agent.ACTOR == {"kind": "assistant", "via": "in-app assistant",
                           "model": "ollama:medgemma:27b", "mode": "scripted"}
    assert agent.PRIVACY == agent.PRIVACY_LOCAL
    with open(os.path.join(store.RUNTIME, agent.CHOICE_FILE), encoding="utf-8") as fh:
        assert json.load(fh)["model"] == "scripted:ollama:medgemma:27b"
    # the next start picks it up
    agent._configure("claude-haiku-5-5")
    agent.load_choice()
    assert agent.CHOICE == "scripted:ollama:medgemma:27b"


def test_switching_to_claude_sets_its_settings(home):
    agent._configure("ollama:qwen3:14b")
    agent.use_model("claude-opus-5-5")
    assert not agent.LOCAL and agent.MODE == "tools" and agent.PRIVACY == agent.PRIVACY_CLAUDE
    assert agent.BETAS and agent.THINKING["display"] == "updates"
    agent.use_model("claude-haiku-5-5")
    assert agent.BETAS == [] and agent.THINKING["display"] == "summarized"


def test_load_choice_without_a_saved_pick_changes_nothing(home):
    agent._configure("claude-sonnet-5-5")
    agent.load_choice()
    assert agent.CHOICE == "claude-sonnet-5-5"


def test_switching_is_refused_for_an_unknown_model_or_while_a_turn_runs(home):
    agent._configure("claude-haiku-5-5")
    with pytest.raises(agent.tools_mod.ToolError, match="isn't one of the models"):
        agent.use_model("ollama:not-installed:1b")
    lock = agent._lock("some-session")
    lock.acquire()
    try:
        with pytest.raises(agent.tools_mod.ToolError, match="still working"):
            agent.use_model("ollama:qwen3:14b")
    finally:
        lock.release()
    assert agent.CHOICE == "claude-haiku-5-5"


def test_scripted_mode_needs_a_local_model(home):
    agent._configure("scripted:claude-haiku-5-5")
    st = agent.status()
    assert not st["enabled"] and "Scripted mode needs a model on this computer" in st["reason"]


def test_turned_off_hides_nothing_but_refuses_a_switch(home, monkeypatch):
    monkeypatch.setenv("CLINTAB_AGENT", "off")
    assert agent.status()["turned_off"]
    with pytest.raises(agent.tools_mod.ToolError, match="turned off"):
        agent.use_model("claude-haiku-5-5")


# --- the page's endpoints ------------------------------------------------------
@pytest.fixture
def client(home):
    from app import create_app
    return create_app().test_client()


def _upload(client):
    from clintab import demo
    import io
    data = demo.make_demo_dataset(n=300, seed=1).to_csv(index=False).encode()
    client.post("/api/upload", data={"file": (io.BytesIO(data), "mine.csv")},
                content_type="multipart/form-data")


def test_models_and_model_routes(client):
    agent._configure("claude-haiku-5-5")
    out = client.get("/api/agent/models").get_json()
    assert out["current"] == "claude-haiku-5-5" and len(out["models"]) == 3 + 3
    r = client.post("/api/agent/model", json={"model": "ollama:qwen3:14b"})
    assert r.status_code == 200 and r.get_json()["choice"] == "ollama:qwen3:14b"
    assert client.get("/api/agent/status").get_json()["model"] == "ollama:qwen3:14b"
    bad = client.post("/api/agent/model", json={"model": "gpt-9"})
    assert bad.status_code == 400 and "isn't one of the models" in bad.get_json()["error"]


def test_a_scripted_pick_sends_the_page_turns_to_scripted_mode(client, monkeypatch):
    from clintab import scripted
    seen = []

    def fake_propose(sid, text, emit, client=None):
        seen.append(("propose", text))
        emit({"event": "assistant", "text": "A plan."})
        emit({"event": "done"})

    def fake_run(sid, plan_id, emit, client=None):
        seen.append(("run", plan_id))
        emit({"event": "done"})

    monkeypatch.setattr(scripted, "propose", fake_propose)
    monkeypatch.setattr(scripted, "run", fake_run)
    _upload(client)
    client.post("/api/agent/model", json={"model": "scripted:ollama:medgemma:27b"})
    r = client.post("/api/agent/turn", json={"text": "Predict readmission before surgery"})
    assert b"A plan." in r.data
    client.post("/api/agent/turn", json={"approved_plan_id": "P123"}).get_data()
    assert seen == [("propose", "Predict readmission before surgery"), ("run", "P123")]
    empty = client.post("/api/agent/turn", json={"text": "  "})
    assert empty.status_code == 400
