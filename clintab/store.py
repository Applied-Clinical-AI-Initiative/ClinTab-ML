"""store.py
Filesystem layout + session metadata helpers. Knows nothing about Flask or
sklearn, just paths and JSON. Keeps the data-saving clean and in one place.

Layout (all created automatically on first use):

    ClinTAB-ML/
      runtime/
        sessions/<session_id>/
            raw.csv      # exactly what the user uploaded
            full.csv     # cleaned full dataset (after missing-value handling)
            train.csv    # split partitions
            val.csv
            test.csv
            meta.json    # column types, split config, etc.
        exports/         # generated CSVs / plot files offered for download
      models/<name>.pkl  # trained model pickles (+ <name>.meta.json sidecar)
"""
import json
import os
import re
import shutil
import tempfile
import time
import uuid

# clintab_home moves all generated data (the desktop app points it at the
# user's app data folder). default is the repo root.
BASE = os.environ.get("CLINTAB_HOME") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNTIME = os.path.join(BASE, "runtime")
SESSIONS = os.path.join(RUNTIME, "sessions")
EXPORTS = os.path.join(RUNTIME, "exports")
MODELS = os.path.join(BASE, "models")


def replace_file(src, dst, tries=10):
    """os.replace that waits out a brief lock. On Windows a virus scanner,
    the search indexer or an editor watching the folder can hold the target
    open for a moment, and the replace then fails with access denied."""
    for i in range(tries):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if i == tries - 1:
                raise
            time.sleep(0.05 * (i + 1))


def ensure_dirs():
    for d in (RUNTIME, SESSIONS, EXPORTS, MODELS):
        os.makedirs(d, exist_ok=True)


APP_URL_FILE = "app_url.txt"
DEFAULT_APP_URL = "http://127.0.0.1:5000"


def set_app_url(url):
    """Record the running web app URL inside runtime/ so the MCP server can
    direct external AI clients to the active Assistant tab (port 5000, 8765,
    or custom PORT)."""
    url = str(url or "").strip().rstrip("/")
    if not url:
        return
    os.makedirs(RUNTIME, exist_ok=True)
    dst = os.path.join(RUNTIME, APP_URL_FILE)
    fd, tmp = tempfile.mkstemp(dir=RUNTIME, prefix=".app_url_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(url + "\n")
        replace_file(tmp, dst)
    except Exception:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def app_url(default=DEFAULT_APP_URL):
    """Best known URL for the running ClinTAB-ML web app."""
    env = os.environ.get("CLINTAB_APP_URL", "").strip().rstrip("/")
    if env:
        return env
    try:
        with open(os.path.join(RUNTIME, APP_URL_FILE), encoding="utf-8") as fh:
            saved = fh.read().strip().rstrip("/")
        if saved:
            return saved
    except OSError:
        pass
    try:
        with open(os.path.join(RUNTIME, "desktop_instance.json"), encoding="utf-8") as fh:
            saved = str(json.load(fh).get("url") or "").strip().rstrip("/")
        if saved:
            return saved
    except (OSError, ValueError, AttributeError):
        pass
    return str(default).rstrip("/")


MCP_STATUS_FILE = "mcp_status.json"


def _pid_alive(pid):
    """Best-effort check whether a local process id is still running."""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes
            handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)
            if not handle:
                return False
            ctypes.windll.kernel32.CloseHandle(handle)
            return True
        except Exception:
            return True
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def record_mcp_activity(event, tool=None, pid=None):
    """Write a tiny heartbeat into runtime/mcp_status.json on MCP startup and
    each tool call so the web app can show a live Connected via MCP pill.
    Never raises."""
    try:
        os.makedirs(RUNTIME, exist_ok=True)
        dst = os.path.join(RUNTIME, MCP_STATUS_FILE)
        payload = {"event": str(event), "tool": tool, "pid": int(pid or os.getpid()),
                   "time": time.time()}
        fd, tmp = tempfile.mkstemp(dir=RUNTIME, prefix=".mcp_status_", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(payload, fh)
            replace_file(tmp, dst)
        except Exception:
            try:
                os.remove(tmp)
            except OSError:
                pass
    except Exception:
        pass


def load_mcp_status(stale_seconds=600):
    """Read runtime/mcp_status.json and report whether an external MCP server
    process is actively connected."""
    try:
        with open(os.path.join(RUNTIME, MCP_STATUS_FILE), encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return {"connected": False}
    if not isinstance(data, dict) or not isinstance(data.get("time"), (int, float)):
        return {"connected": False}
    ts = float(data["time"])
    age = max(0.0, time.time() - ts)
    pid = data.get("pid")
    alive = _pid_alive(pid) if pid else False
    connected = alive if pid else (age <= stale_seconds)
    return {
        "connected": bool(connected),
        "alive": bool(alive),
        "last_seen": ts,
        "age_seconds": round(age, 1),
        "event": data.get("event"),
        "tool": data.get("tool"),
        "pid": pid,
    }


ACTIVE_SESSION_FILE = "active_session.txt"


def set_active_session(session_id):
    """Record the dataset currently selected in the web app so external MCP
    clients (which don't share browser cookies) pick the exact dataset the
    user is looking at."""
    dst = os.path.join(RUNTIME, ACTIVE_SESSION_FILE)
    if not session_id:
        try:
            os.remove(dst)
        except OSError:
            pass
        return
    if not valid_session_id(session_id):
        return
    os.makedirs(RUNTIME, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=RUNTIME, prefix=".active_sid_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(session_id + "\n")
        replace_file(tmp, dst)
    except Exception:
        try:
            os.remove(tmp)
        except OSError:
            pass


def active_session():
    """Return the session_id currently active in the web app (if it still exists)."""
    try:
        with open(os.path.join(RUNTIME, ACTIVE_SESSION_FILE), encoding="utf-8") as fh:
            sid = fh.read().strip()
    except OSError:
        return None
    return sid if session_exists(sid) else None


_SID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")


def new_session_id():
    return uuid.uuid4().hex[:12]


def safe_name(name, max_len=120):
    """File-system safe version of a model/export name."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(name))[:max_len]


def model_base_name(model, outcome, ts):
    """<model>_<outcome>_<timestamp>. The prefix is trimmed, the timestamp never
    is, so a long outcome name can't make two runs overwrite each other."""
    return f"{safe_name(f'{model}_{outcome}', max_len=60)}_{ts}"


def valid_session_id(session_id):
    return isinstance(session_id, str) and _SID_RE.fullmatch(session_id) is not None


def session_dir(session_id, create=False):
    if not valid_session_id(session_id):
        raise ValueError(f"Invalid session id: {session_id!r}")
    d = os.path.join(SESSIONS, session_id)
    if create:
        os.makedirs(d, exist_ok=True)
    return d


def session_path(session_id, filename):
    return os.path.join(session_dir(session_id), filename)


def save_meta(session_id, meta):
    meta["updated"] = time.time()
    with open(session_path(session_id, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, default=str)


def load_meta(session_id):
    p = session_path(session_id, "meta.json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def session_exists(session_id):
    return valid_session_id(session_id) and os.path.exists(session_path(session_id, "meta.json"))


def _session_ids():
    """Session folders only, a stray file like .DS_Store isn't one."""
    return [sid for sid in os.listdir(SESSIONS)
            if valid_session_id(sid) and os.path.isdir(os.path.join(SESSIONS, sid))]


def list_sessions():
    ensure_dirs()
    out = []
    for sid in _session_ids():
        meta = load_meta(sid)
        if meta:
            out.append({"session_id": sid, **meta})
    return out


def delete_session(session_id):
    d = session_dir(session_id)
    if os.path.exists(d):
        shutil.rmtree(d)


def delete_all_sessions():
    ensure_dirs()
    for sid in _session_ids():
        delete_session(sid)


def model_path(name):
    return os.path.join(MODELS, safe_name(name) + ".pkl")


def model_meta_path(name):
    return os.path.join(MODELS, safe_name(name) + ".meta.json")


def model_exists(name):
    return bool(name) and os.path.exists(model_path(name))


def delete_model(name):
    for p in (model_path(name), model_meta_path(name)):
        if os.path.exists(p):
            os.remove(p)


def list_models():
    ensure_dirs()
    out = []
    for fn in sorted(os.listdir(MODELS)):
        if fn.endswith(".pkl"):
            name = fn[:-4]
            meta = {}
            mp = model_meta_path(name)
            if os.path.exists(mp):
                with open(mp) as f:
                    meta = json.load(f)
            out.append({"name": name, "meta": meta})
    return out


def timestamp():
    return time.strftime("%Y%m%d-%H%M%S")
