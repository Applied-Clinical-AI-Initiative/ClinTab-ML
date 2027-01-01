"""clintab_mcp.py
ClinTAB-ML as an MCP server, so an outside AI assistant (Claude Code, Claude
Desktop, VS Code) can use the same tools as the in-app assistant, under the
same rules:

  - it sees summaries of the data only, never patient rows
  - it can propose an analysis plan, but only a person can approve it, on the
    Assistant tab of the web app
  - it can only run a plan that has been approved and locked

Run it as a stdio server from the ClinTab-ML folder:

    python clintab_mcp.py

and point your MCP client at that command (see docs/assistant.md). The web
app and this server must share the data folder (the same CLINTAB_HOME, or
both run from this folder), so a dataset uploaded in the app is visible here
and a plan proposed here shows up in the app for approval.
"""
import contextlib
import time

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from clintab import store

ACTOR = {"kind": "assistant", "via": "MCP server"}
VIA = "MCP server"

# Defer heavy ML/plotting imports (sklearn, lifelines, statsmodels, matplotlib)
# until the first real tool call so MCP handshake completes in <0.3s with no
# stray startup output.
_DEPS = None


def _deps():
    global _DEPS
    if _DEPS is None:
        from clintab import agent
        from clintab import agent_tools as T
        from clintab import plan as plan_mod
        from clintab import workflow
        _DEPS = (agent, T, plan_mod, workflow)
    return _DEPS


@contextlib.contextmanager
def _refusals():
    """ClinTAB-ML's refusals (a plan with problems, a plan not approved yet)
    as MCP tool errors. The SDK passes an mcp ToolError's message on to the
    assistant but treats any other exception as a crash and sends only
    "Error executing tool <name>", so the assistant couldn't see what to fix."""
    _, T, plan_mod, workflow = _deps()
    try:
        yield
    except (T.ToolError, plan_mod.PlanError) as e:
        raise ToolError(str(e)) from e
    except workflow.WorkflowError as e:
        raise ToolError(e.payload.get("error", str(e))) from e


def _show(sid, ev):
    """Add an event to the Assistant tab's saved view, the same file the
    in-app assistant writes, so the page shows what an outside assistant did.
    Never fails the tool: the page view is a convenience, the log is the record."""
    try:
        if store.session_exists(sid):
            agent, _, _, _ = _deps()
            agent.append_display(sid, {**ev, "via": VIA})
    except Exception:
        pass


def _record(sid, tool, args, started, result=None, error=None):
    """The call, its arguments and its result, in the session's tool-call record."""
    if store.session_exists(sid):
        agent, _, _, _ = _deps()
        agent.record_call(sid, tool, args, ACTOR, started, result=result, error=error)


def _on_page(sid, tool, args, fn):
    """Run a tool, record the call and put it on the Assistant tab: a running
    line, then the result card (or the refusal). Returns what the assistant reads."""
    store.record_mcp_activity("tool_call", tool=tool)
    agent, _, _, _ = _deps()
    label = agent.TOOL_LABELS.get(tool, tool)
    started = time.time()
    _show(sid, {"event": "tool_start", "tool": tool, "label": label})
    try:
        with _refusals():
            out = fn()
    except ToolError as e:
        _record(sid, tool, args, started, error=str(e))
        _show(sid, {"event": "tool_error", "tool": tool, "text": str(e)})
        raise
    except Exception as e:
        _record(sid, tool, args, started, error=f"The tool failed unexpectedly: {e}")
        _show(sid, {"event": "tool_error", "tool": tool, "text": f"The tool failed unexpectedly: {e}"})
        raise
    _record(sid, tool, args, started, result=out["for_assistant"])
    _show(sid, {"event": "tool_done", "tool": tool, "label": label, "display": out.get("for_user")})
    return out["for_assistant"]


server = MCPServer(
    "clintab-ml",
    instructions=(
        "Tools for building and checking clinical prediction models in ClinTAB-ML. "
        "You only ever see dataset summaries, never raw patient rows. "
        "Start with list_datasets (prefer the entry with active: true, which is currently open "
        "in the user's browser; the list is sorted newest first), then get_data_overview and "
        "screen_columns. Write a plan "
        "and call propose_plan; the user approves it on the Assistant tab of the ClinTAB-ML "
        "web app (use the URL returned by propose_plan). Check with get_plan, then call "
        "run_plan, check_stability and evaluate_on_test. For study critique, publication "
        "readiness, or fairness checks, call audit_study_quality, get_tripod_report, and "
        "check_subgroups (default split='validation'; split='test' only after evaluate_on_test). "
        "Report only numbers the tools return. "
        "The propose_plan input follows the same schema as the in-app assistant's: title, "
        "question, outcome, prediction_time, predictors [{column, available_at, reason}], "
        "cohort_filters, missing, split, models, scoring, threshold_method, "
        "success_criteria, rationale, decisions."),
)


@server.tool()
def list_datasets() -> list[dict]:
    """The datasets uploaded in the ClinTAB-ML web app, sorted with the
    currently open browser dataset first (marked active: true) and then newest
    first. Use its session_id with the other tools."""
    store.record_mcp_activity("tool_call", tool="list_datasets")
    # only these fields: the stored meta also holds sample cell values
    keep = ("session_id", "filename", "n_rows", "n_cols", "stage")
    active = store.active_session()
    sessions = sorted(
        store.list_sessions(),
        key=lambda s: (s.get("session_id") == active, float(s.get("updated") or 0)),
        reverse=True,
    )
    out = []
    for s in sessions:
        row = {k: s.get(k) for k in keep}
        if active and s.get("session_id") == active:
            row["active"] = True
        out.append(row)
    return out


@server.tool()
def get_data_overview(session_id: str) -> dict:
    """Column names, types, missing rates and summary statistics of a dataset,
    and the columns that could be a binary outcome. No patient rows."""
    _, T, _, _ = _deps()
    return _on_page(session_id, "get_data_overview", {}, lambda: T.data_overview(session_id))


@server.tool()
def screen_columns(session_id: str, outcome: str, cohort_filters: list[dict] | None = None) -> dict:
    """How well each column predicts the outcome on its own, to catch columns
    that give the outcome away (flag true). Not for choosing predictors."""
    _, T, _, _ = _deps()
    return _on_page(session_id, "screen_columns",
                    {"outcome": outcome, "cohort_filters": cohort_filters},
                    lambda: T.screen_columns(session_id, outcome, cohort_filters))


@server.tool()
def propose_plan(session_id: str, plan: dict) -> dict:
    """Check an analysis plan and, if it passes, put it on the Assistant tab of
    the web app for the user to approve. Returns the plan_id and warnings, or
    the problems to fix."""
    agent, T, _, _ = _deps()
    out = _on_page(session_id, "propose_plan", plan,
                   lambda: T.propose_plan(session_id, plan,
                                          actor=agent.tool_actor(ACTOR, "propose_plan")))
    url = store.app_url()
    out["app_url"] = url
    out["next"] = (f"Ask the user to open the Assistant tab in ClinTAB-ML ({url}), "
                   "review the plan and approve it. Then call "
                   f"get_plan with plan_id {out['plan_id']} to check it is locked.")
    return out


@server.tool()
def get_plan(session_id: str, plan_id: str) -> dict:
    """A plan's status (awaiting_approval, locked, superseded), the user's
    choices and the final plan once locked."""
    store.record_mcp_activity("tool_call", tool="get_plan")
    _, T, _, _ = _deps()
    started = time.time()
    try:
        with _refusals():
            out = T.plan_status(session_id, plan_id)["for_assistant"]
    except ToolError as e:
        _record(session_id, "get_plan", {"plan_id": plan_id}, started, error=str(e))
        raise
    _record(session_id, "get_plan", {"plan_id": plan_id}, started, result=out)
    return out


@server.tool()
def run_plan(session_id: str, plan_id: str) -> dict:
    """Run a locked plan: cohort, split, missing data, then train and tune its
    models. Returns validation results."""
    agent, T, _, _ = _deps()
    return _on_page(session_id, "run_plan", {"plan_id": plan_id},
                    lambda: T.run_plan(session_id, plan_id,
                                       actor=agent.tool_actor(ACTOR, "run_plan")))


@server.tool()
def check_stability(session_id: str, plan_id: str, model: str | None = None) -> dict:
    """Retrain one of the plan's models on fresh random splits of the training
    and validation patients and report how much the results move."""
    agent, T, _, _ = _deps()
    return _on_page(session_id, "check_stability", {"plan_id": plan_id, "model": model},
                    lambda: T.check_stability(session_id, plan_id, model=model,
                                              actor=agent.tool_actor(ACTOR, "check_stability")))


@server.tool()
def evaluate_on_test(session_id: str, plan_id: str) -> dict:
    """Score the plan's models once on the held-out test patients. The test
    set then stays locked to these models."""
    agent, T, _, _ = _deps()
    return _on_page(session_id, "evaluate_on_test", {"plan_id": plan_id},
                    lambda: T.evaluate_on_test(session_id, plan_id,
                                               actor=agent.tool_actor(ACTOR, "evaluate_on_test")))


@server.tool()
def get_methods_text(session_id: str) -> dict:
    """The methods paragraph, written from the analysis log by fixed templates."""
    _, T, _, _ = _deps()
    return _on_page(session_id, "get_methods_text", {}, lambda: T.get_methods_text(session_id))


@server.tool()
def get_tripod_report(session_id: str) -> dict:
    """Check what this session's analysis log covers on the TRIPOD+AI reporting
    guideline and list what is still missing or needs manual review."""
    _, T, _, _ = _deps()
    return _on_page(session_id, "get_tripod_report", {}, lambda: T.get_tripod_report(session_id))


@server.tool()
def audit_study_quality(session_id: str, plan_id: str | None = None) -> dict:
    """Run a local deterministic study quality audit covering clinical question
    and leakage timing, sample size (EPP vs Riley minimum) and missingness,
    validation-vs-test overfitting gap, calibration, stability, and TRIPOD+AI
    coverage. Works before or after training; never exposes patient rows."""
    _, T, _, _ = _deps()
    return _on_page(session_id, "audit_study_quality", {"plan_id": plan_id},
                    lambda: T.audit_study_quality(session_id, plan_id=plan_id))


@server.tool()
def check_subgroups(
    session_id: str,
    plan_id: str,
    column: str,
    model: str | None = None,
    split: str = "validation",
) -> dict:
    """Check a trained model's AUROC, calibration, sensitivity and specificity
    across subgroups of a clinical column. Suppresses any group with <5
    patients, events, or non-events. Defaults to validation; split='test' is
    allowed only after evaluate_on_test has locked the test set."""
    agent, T, _, _ = _deps()
    return _on_page(
        session_id, "check_subgroups",
        {"plan_id": plan_id, "column": column, "model": model, "split": split},
        lambda: T.check_subgroups(
            session_id, plan_id, column, model=model, split=split,
            actor=agent.tool_actor(ACTOR, "check_subgroups"),
        ),
    )


def run():
    store.ensure_dirs()
    store.record_mcp_activity("started")
    server.run("stdio")


if __name__ == "__main__":
    run()
