"""agent_routes.py
HTTP endpoints for the Assistant tab. The assistant itself is
clintab/agent.py, its tools are clintab/agent_tools.py and the plan rules are
clintab/plan.py; this file only does HTTP.

  GET  /api/agent/status    whether the assistant can run here, and why not
  GET  /api/agent/models    the models the picker offers (Claude, and Ollama's local ones)
  POST /api/agent/model     {model}; switch the assistant to that model
  GET  /api/agent/mcp-config   ready-to-copy & one-click MCP setup for Claude Desktop, Antigravity, Gemini CLI, Cursor/VS Code
  POST /api/agent/mcp-install  {client, action}; safely merge/remove 'clintab' in a local AI app's MCP config (loopback only)
  GET  /api/agent/history   the saved conversation and the dataset's plans (?since=N for new events)
  GET  /api/agent/calls     every tool call made on this dataset, with arguments and results
  GET  /api/agent/plan-results   the latest run plan's results, for the training and testing tabs
  POST /api/agent/turn      {text} or {approved_plan_id}; streams events (SSE)
  POST /api/agent/approve   {plan_id, choices}; the user's approval, locks the plan
  POST /api/agent/reset     forget the conversation (locked plans and the log stay)
"""
import json
import queue
import threading

from flask import Blueprint, Response, jsonify, request, session

from clintab import agent
from clintab import agent_tools as tools_mod
from clintab import plan as plan_mod
from clintab import scripted
from clintab import store
from clintab import workflow

agent_bp = Blueprint("agent", __name__)

APPROVER = {"kind": "person", "via": "web app (Assistant tab)"}


def _sid():
    sid = session.get("sid")
    return sid if store.session_exists(sid) else None


def _dataset_name(sid):
    if not sid:
        return None
    meta = store.load_meta(sid) or {}
    return meta.get("filename")


def _sse(obj):
    return f"data: {json.dumps(workflow.sanitize(obj), default=str)}\n\n"


@agent_bp.route("/api/agent/status")
def agent_status():
    sid = _sid()
    return jsonify({**agent.status(), "has_data": sid is not None,
                    "dataset_name": _dataset_name(sid),
                    "mcp_status": store.load_mcp_status()})


@agent_bp.route("/api/agent/models")
def agent_models():
    return jsonify(agent.choices())


@agent_bp.route("/api/agent/mcp-config")
def agent_mcp_config():
    """Ready-to-paste MCP configs for external AI apps using the live URL and
    data folder."""
    url = request.host_url.rstrip("/") if request.host_url else None
    if url:
        try:
            store.set_app_url(url)
        except OSError:
            pass
    return jsonify(agent.mcp_config(app_url=url))


@agent_bp.route("/api/agent/mcp-install", methods=["POST"])
def agent_mcp_install():
    """Safely connect or disconnect a supported local AI app (loopback only)."""
    if request.remote_addr not in (None, "127.0.0.1", "::1", "localhost"):
        return jsonify({"error": "One-click MCP setup is only available from this computer."}), 403
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return jsonify({"error": "Expected a JSON object with client and action."}), 400
    url = request.host_url.rstrip("/") if request.host_url else None
    if url:
        try:
            store.set_app_url(url)
        except OSError:
            pass
    try:
        res = agent.install_mcp(body.get("client"), action=body.get("action") or "connect",
                                app_url=url)
    except tools_mod.ToolError as e:
        return jsonify({"error": str(e)}), 400
    return jsonify(res)


@agent_bp.route("/api/agent/model", methods=["POST"])
def agent_model():
    """Switch the assistant to another model. Refused while a turn runs."""
    body = request.get_json(silent=True) or {}
    try:
        st = agent.use_model(body.get("model"))
    except tools_mod.ToolError as e:
        return jsonify({"error": str(e)}), 400
    return jsonify({**st, "has_data": _sid() is not None})


@agent_bp.route("/api/agent/history")
def agent_history():
    sid = _sid()
    mcp_st = store.load_mcp_status()
    if not sid:
        return jsonify({"events": [], "n_events": 0, "plans": [], "busy": False,
                        "dataset_name": None, "mcp_status": mcp_st})
    # ?since=N: only the events after the first N, so the page can poll for
    # what an outside assistant (MCP server) adds without refetching plots
    try:
        since = max(0, int(request.args.get("since", 0)))
    except ValueError:
        since = 0
    events = agent.load_display(sid)
    return jsonify({"events": events[since:], "n_events": len(events),
                    "plans": plan_mod.list_plans(sid), "busy": agent.busy(sid),
                    "cleared_at": agent.cleared_at(sid),
                    "dataset_name": _dataset_name(sid), "mcp_status": mcp_st})


@agent_bp.route("/api/agent/calls")
def agent_calls():
    """Every tool call an assistant made on this dataset (in-app or over MCP),
    with its arguments and what it got back."""
    sid = _sid()
    if not sid:
        return jsonify({"calls": []})
    return jsonify({"calls": workflow.sanitize(agent.load_calls(sid))})


@agent_bp.route("/api/agent/plan-results")
def agent_plan_results():
    """The most recently run plan and its validation, stability and test
    results, for the Model Training and Model Testing tabs."""
    sid = _sid()
    if not sid:
        return jsonify({"result": None})
    return jsonify({"result": workflow.sanitize(tools_mod.plan_results(sid))})


@agent_bp.route("/api/agent/turn", methods=["POST"])
def agent_turn():
    sid = _sid()
    if not sid:
        return jsonify({"error": "Upload a dataset first (Data Upload tab)."}), 400
    st = agent.status()
    if not st["enabled"]:
        return jsonify({"error": st["reason"]}), 400
    if agent.busy(sid):
        return jsonify({"error": "The assistant is still working on the last message."}), 409
    body = request.get_json(silent=True) or {}
    text = body.get("text")
    approved = body.get("approved_plan_id")
    mode = agent.MODE
    if mode == "scripted" and not approved and not str(text or "").strip():
        return jsonify({"error": "Type a message first."}), 400
    q = queue.Queue()
    done_sent = False

    def emit(ev):
        nonlocal done_sent
        if ev.get("event") == "done":
            done_sent = True
        q.put(ev)

    def work():
        # scripted mode: code runs the steps and the model only writes
        try:
            if mode == "scripted" and approved:
                scripted.run(sid, approved, emit)
            elif mode == "scripted":
                scripted.propose(sid, text, emit)
            else:
                agent.run_turn(sid, emit, text=text, approved_plan_id=approved)
        except Exception as e:
            emit({"event": "error", "text": f"The assistant stopped: {e}"})
        finally:
            if not done_sent:
                emit({"event": "done"})

    threading.Thread(target=work, daemon=True).start()

    def generate():
        while True:
            try:
                ev = q.get(timeout=15)
            except queue.Empty:
                yield ": keep-alive\n\n"           # sse comment, keeps proxies from timing out
                continue
            yield _sse(ev)
            if ev.get("event") == "done":
                break

    return Response(generate(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@agent_bp.route("/api/agent/approve", methods=["POST"])
def agent_approve():
    """The user's approval of a plan, with their pick for each open question.
    Only this endpoint (a person on the page) can lock a plan."""
    sid = _sid()
    if not sid:
        return jsonify({"error": "No active dataset."}), 400
    body = request.get_json(silent=True) or {}
    choices = body.get("choices") or {}
    if not isinstance(choices, dict):
        return jsonify({"error": "choices must be an object of {decision_id: option_id}."}), 400
    try:
        rec = plan_mod.approve(sid, str(body.get("plan_id") or ""), choices, approver=APPROVER)
    except plan_mod.PlanError as e:
        return jsonify({"error": "The plan can't be approved as it stands.",
                        "problems": e.errors}), 400
    return jsonify({"ok": True, "plan": rec})


@agent_bp.route("/api/agent/reset", methods=["POST"])
def agent_reset():
    sid = _sid()
    if not sid:
        return jsonify({"error": "No active dataset."}), 400
    if agent.busy(sid):
        return jsonify({"error": "Wait for the assistant to finish first."}), 409
    agent.reset(sid)
    return jsonify({"ok": True})
