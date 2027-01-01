import pytest

from clintab import store


def test_safe_name_strips_path_characters():
    assert store.safe_name("../../etc/passwd") == ".._.._etc_passwd"
    assert "/" not in store.safe_name("a/b\\c d")


def test_model_base_name_keeps_the_timestamp_on_long_outcome_names():
    ts = "20261026-101010"
    name = store.model_base_name("GradientBoosting", "x" * 200, ts)
    assert name.endswith("_" + ts)
    # two runs of the same model must not collapse onto one file name
    assert name != store.model_base_name("GradientBoosting", "x" * 200, "20261026-101011")


def test_valid_session_id_rejects_path_tricks():
    assert store.valid_session_id("a1b2c3d4e5f6")
    for bad in ("", "..", "../x", "a/b", None, "x" * 80):
        assert not store.valid_session_id(bad)


def test_session_dir_refuses_an_invalid_id(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "SESSIONS", str(tmp_path))
    with pytest.raises(ValueError):
        store.session_dir("../escape", create=True)
    assert store.session_exists("../escape") is False


def test_model_path_stays_inside_the_models_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "MODELS", str(tmp_path))
    p = store.model_path("../../outside")
    assert p.startswith(str(tmp_path))


def test_session_listing_ignores_stray_files_like_ds_store(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "SESSIONS", str(tmp_path / "sessions"))
    monkeypatch.setattr(store, "RUNTIME", str(tmp_path))
    monkeypatch.setattr(store, "EXPORTS", str(tmp_path / "exports"))
    monkeypatch.setattr(store, "MODELS", str(tmp_path / "models"))
    store.ensure_dirs()
    store.session_dir("abc123", create=True)
    store.save_meta("abc123", {"filename": "x.csv"})
    (tmp_path / "sessions" / ".DS_Store").write_text("junk")

    assert [s["session_id"] for s in store.list_sessions()] == ["abc123"]
    store.delete_all_sessions()
    assert store.list_sessions() == []


def test_replace_file_waits_out_a_brief_lock(tmp_path, monkeypatch):
    src, dst = tmp_path / "a.tmp", tmp_path / "a.json"
    src.write_text("new")
    real, fails = store.os.replace, {"n": 2}

    def flaky(a, b):
        if fails["n"]:
            fails["n"] -= 1
            raise PermissionError("locked")
        real(a, b)

    monkeypatch.setattr(store.os, "replace", flaky)
    monkeypatch.setattr(store.time, "sleep", lambda s: None)
    store.replace_file(str(src), str(dst))
    assert dst.read_text() == "new"
    fails["n"] = 99
    src.write_text("again")
    with pytest.raises(PermissionError):
        store.replace_file(str(src), str(dst), tries=3)


def test_app_url_precedence(tmp_path, monkeypatch):
    import json
    monkeypatch.setattr(store, "RUNTIME", str(tmp_path))
    monkeypatch.delenv("CLINTAB_APP_URL", raising=False)
    # default when nothing recorded
    assert store.app_url() == "http://127.0.0.1:5000"
    # desktop_instance.json fallback
    (tmp_path / "desktop_instance.json").write_text(json.dumps({"url": "http://127.0.0.1:8765/"}))
    assert store.app_url() == "http://127.0.0.1:8765"
    # explicit app_url.txt takes priority over desktop_instance.json
    store.set_app_url("http://127.0.0.1:5001/")
    assert store.app_url() == "http://127.0.0.1:5001"
    # CLINTAB_APP_URL env overrides everything
    monkeypatch.setenv("CLINTAB_APP_URL", "http://127.0.0.1:9000/")
    assert store.app_url() == "http://127.0.0.1:9000"


def test_mcp_status_tracks_live_and_dead_processes(tmp_path, monkeypatch):
    import os
    monkeypatch.setattr(store, "RUNTIME", str(tmp_path))
    assert store.load_mcp_status() == {"connected": False}

    store.record_mcp_activity("started", pid=os.getpid())
    st = store.load_mcp_status()
    assert st["connected"] is True and st["alive"] is True
    assert st["event"] == "started" and st["tool"] is None

    store.record_mcp_activity("tool_call", tool="get_data_overview", pid=os.getpid())
    st2 = store.load_mcp_status()
    assert st2["connected"] is True and st2["tool"] == "get_data_overview"

    # dead process pid immediately reports disconnected
    monkeypatch.setattr(store, "_pid_alive", lambda pid: False)
    st3 = store.load_mcp_status()
    assert st3["connected"] is False and st3["alive"] is False
