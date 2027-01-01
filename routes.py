"""routes.py
Every HTTP endpoint. This file only does HTTP: parse the request, call into
clintab/ (workflow.py for confirm, training and testing; ml.py / stats.py /
spline.py / epi.py / plots.py / validation.py / cohort.py / samplesize.py /
teaching.py) for the real work, return JSON (or an SSE stream / a file
download). No statistics or sklearn logic lives here.
"""
import hashlib
import io
import json
import math
import os
import queue
import shutil
import threading

import joblib
import numpy as np
import pandas as pd
from flask import (
    Blueprint, request, jsonify, session, Response, send_file,
    send_from_directory, current_app,
)

import clintab
from clintab import store
from clintab import stats
from clintab import ml
from clintab import plots
from clintab import spline as spline_mod
from clintab import epi
from clintab import cohort as cohort_mod
from clintab import samplesize
from clintab import teaching
from clintab import demo
from clintab import dictionary as dictionary_mod
from clintab import analysis_log
from clintab import methods_text
from clintab import tripod_report
from clintab import workflow

bp = Blueprint("api", __name__)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def current_sid():
    return session.get("sid")


def require_session():
    sid = current_sid()
    if not store.session_exists(sid):
        return None
    return sid


_safe = store.safe_name


# the analysis steps live in clintab/workflow.py (shared with the assistant
# and the mcp server); these names keep the rest of this file unchanged
_sanitize = workflow.sanitize
_now_iso = workflow.now_iso
_model_identity = workflow.model_identity
_record_test_use = workflow.record_test_use
_apply_model_missing = workflow.apply_model_missing
_derived_features = workflow.derived_features
_feature_cols = workflow.feature_cols
_num_or_none = workflow.num_or_none
_cohort_payload = workflow.cohort_payload
_outcome_imputed = workflow.outcome_imputed
_load_model = workflow.load_model
_flexible_calibration_fig = workflow.flexible_calibration_fig
LOCK_MESSAGE = workflow.LOCK_MESSAGE
THRESHOLD_METHODS = workflow.THRESHOLD_METHODS


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _test_lock_gate(sid, names, unlock_reason):
    """Returns (error_response or None, new_models). new_models are the
    requested models outside the lock; if there are any and a reason was
    given, they are added to the lock and a test_unlock entry is logged."""
    locked, new = workflow.test_lock_check(sid, names, unlock_reason)
    if locked is not None:
        return (jsonify(locked), 409), new
    return None, new


def _unlock_reason(body):
    return str(request.form.get("unlock_reason") or body.get("unlock_reason") or "").strip()


def _sse(obj):
    return f"data: {json.dumps(_sanitize(obj))}\n\n"


# ---------------------------------------------------------------------------
# static
# ---------------------------------------------------------------------------
@bp.route("/")
def index():
    return send_from_directory(current_app.static_folder, "index.html")


@bp.route("/api/version")
def version():
    return jsonify({"app": "ClinTAB-ML", "version": clintab.__version__})


# ===========================================================================
# 1. data upload
# ===========================================================================
@bp.route("/api/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded."}), 400
    f = request.files["file"]
    if not (f.filename or "").lower().endswith(".csv"):
        return jsonify({"error": "Please upload a CSV file."}), 400

    sid = store.new_session_id()
    store.session_dir(sid, create=True)
    raw_path = store.session_path(sid, "raw.csv")
    f.save(raw_path)

    try:
        df = pd.read_csv(raw_path)
    except Exception as e:
        shutil.rmtree(store.session_dir(sid), ignore_errors=True)   # dont leave a half session behind
        return jsonify({"error": f"Could not parse CSV: {e}"}), 400
    if df.empty:
        shutil.rmtree(store.session_dir(sid), ignore_errors=True)
        return jsonify({"error": "The CSV has no data rows."}), 400

    cols = stats.detect_column_types(df)
    meta = {
        "filename": f.filename,
        "n_rows": int(len(df)),
        "n_cols": int(df.shape[1]),
        "columns_detected": cols,
        "stage": "uploaded",
    }
    meta["sha256"] = _sha256_file(raw_path)
    store.save_meta(sid, meta)
    session["sid"] = sid
    store.set_active_session(sid)
    analysis_log.log_action(sid, "upload",
                            inputs={"filename": f.filename, "sha256": meta["sha256"]},
                            outputs={"n_rows": meta["n_rows"], "n_cols": meta["n_cols"],
                                     "environment": analysis_log.environment()})
    # the app's own demo file comes with its data dictionary
    has_dictionary = False
    if f.filename == demo.DEMO_FILENAME and list(df.columns) == list(demo.DICTIONARY):
        dictionary_mod.save(sid, demo.DICTIONARY, source="demo data")
        has_dictionary = True

    preview = df.head(20).where(pd.notnull(df.head(20)), None).to_dict(orient="records")
    return jsonify({
        "session_id": sid,
        "filename": f.filename,
        "n_rows": meta["n_rows"],
        "n_cols": meta["n_cols"],
        "columns": cols,
        "preview": preview,
        "preview_cols": [str(c) for c in df.columns],
        "dictionary": has_dictionary,
    })


@bp.route("/api/dictionary", methods=["POST"])
def upload_dictionary():
    """Attach a data dictionary (CSV: column, phase, kind, group) to the
    current dataset. See clintab/dictionary.py."""
    sid = require_session()
    if not sid:
        return jsonify({"error": "No active session. Upload a file first."}), 400
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded."}), 400
    try:
        text = request.files["file"].read().decode("utf-8-sig")
        columns = list(pd.read_csv(store.session_path(sid, "raw.csv"), nrows=0).columns)
        entries, warnings = dictionary_mod.parse(text, columns)
    except UnicodeDecodeError:
        return jsonify({"error": "The dictionary must be a UTF-8 CSV file."}), 400
    except dictionary_mod.DictionaryError as e:
        return jsonify({"error": "; ".join(e.errors)}), 400
    dictionary_mod.save(sid, entries, source=request.files["file"].filename or "upload")
    return jsonify({"n_columns": len(entries), "warnings": warnings,
                    "groups": dictionary_mod.groups(entries),
                    "not_in_dictionary": [c for c in columns if c not in entries]})


@bp.route("/api/demo.csv")
def demo_csv():
    """the made-up hip and knee cohort from clintab/demo.py, for trying the
    app without real data. the page loads it through the normal upload."""
    return Response(demo.demo_csv_text(), mimetype="text/csv",
                    headers={"Content-Disposition":
                             f'attachment; filename="{demo.DEMO_FILENAME}"'})


@bp.route("/api/cohort/preview", methods=["POST"])
def cohort_preview():
    """Run cohort filters on the raw upload without saving anything, so the
    flow can be checked before confirm."""
    sid = require_session()
    if not sid:
        return jsonify({"error": "No active session. Upload a file first."}), 400
    body = request.get_json(silent=True) or {}
    df = pd.read_csv(store.session_path(sid, "raw.csv"))
    try:
        _, flow = cohort_mod.apply_filters(df, body.get("filters") or [])
    except cohort_mod.CohortFilterError as e:
        return jsonify({"error": str(e), "problems": e.problems}), 400
    except (TypeError, ValueError) as e:
        return jsonify({"error": f"Could not apply the cohort filters: {e}",
                        "problems": [str(e)]}), 400
    out = _cohort_payload(flow, len(df))
    out["png"] = plots.fig_to_png(plots.flow_plot(flow, len(df)))
    return jsonify(out)


@bp.route("/api/confirm", methods=["POST"])
def confirm():
    sid = require_session()
    if not sid:
        return jsonify({"error": "No active session. Upload a file first."}), 400
    body = request.get_json(force=True)
    try:
        return jsonify(workflow.confirm(sid, body))
    except workflow.WorkflowError as e:
        return jsonify(e.payload), e.status


# ===========================================================================
# 2. data summary
# ===========================================================================
@bp.route("/api/summary")
def summary():
    sid = require_session()
    if not sid:
        return jsonify({"error": "No active session."}), 400
    meta = store.load_meta(sid)
    if meta.get("stage") != "confirmed":
        return jsonify({"error": "Confirm the dataset first."}), 400
    df = pd.read_csv(store.session_path(sid, "full.csv"))
    return jsonify(stats.summarize(df, meta["coltypes"]))


@bp.route("/api/session")
def session_info():
    sid = current_sid()
    if not store.session_exists(sid):
        return jsonify({"active": False})
    if store.active_session() != sid:
        store.set_active_session(sid)
    return jsonify({"active": True, "meta": store.load_meta(sid)})


@bp.route("/api/sessions")
def list_sessions():
    sessions = sorted(store.list_sessions(), key=lambda m: m.get("updated") or 0, reverse=True)
    out = [{"session_id": m["session_id"], "filename": m.get("filename"),
            "n_rows": m.get("n_rows"), "stage": m.get("stage")} for m in sessions]
    return jsonify({"sessions": out, "active": current_sid()})


@bp.route("/api/sessions/<sid>/activate", methods=["POST"])
def activate_session(sid):
    if not store.session_exists(sid):
        return jsonify({"error": "Dataset not found."}), 404
    session["sid"] = sid
    store.set_active_session(sid)
    return jsonify({"ok": True, "meta": store.load_meta(sid)})


@bp.route("/api/sessions/<sid>", methods=["DELETE"])
def delete_session_route(sid):
    if not store.session_exists(sid):
        return jsonify({"error": "Dataset not found."}), 404
    store.delete_session(sid)
    if current_sid() == sid:
        session.pop("sid", None)
    if store.active_session() in (None, sid):
        store.set_active_session(None)
    return jsonify({"ok": True})


@bp.route("/api/sessions", methods=["DELETE"])
def clear_all_sessions():
    store.delete_all_sessions()
    session.pop("sid", None)
    store.set_active_session(None)
    return jsonify({"ok": True})


# ===========================================================================
# 3. model training
# ===========================================================================
@bp.route("/api/train/columns")
def train_columns():
    sid = require_session()
    if not sid:
        return jsonify({"error": "No active session."}), 400
    meta = store.load_meta(sid)
    coltypes = meta.get("coltypes", {})
    names = [c for c, t in coltypes.items() if t in ("binary", "categorical", "continuous")]
    # the same rule /api/train applies, so the page and the server agree
    tasks = {}
    if names:
        head = pd.read_csv(store.session_path(sid, "train.csv"), usecols=names)
        tasks = {c: ml.determine_task(head[c]) for c in names}
    outcomes = [{"name": c, "type": coltypes[c], "task": tasks.get(c)} for c in names]
    return jsonify({
        "outcomes": outcomes,
        "columns": [{"name": c, "type": t} for c, t in coltypes.items()],
        "default_grids_binary": ml.default_grids("binary"),
        "default_grids_continuous": ml.default_grids("continuous"),
        "smote_available": ml.HAS_SMOTE,
        "n_train": meta.get("n_train"),
    })


@bp.route("/api/train/upload-split", methods=["POST"])
def train_upload_split():
    """Bring-your-own train/validation split: replaces train.csv/val.csv for
    this session with user-uploaded CSVs instead of the automatic split from
    /api/confirm. The held-out test.csv and full.csv (used by Data Summary /
    Spline / Clinical Epi) are left untouched."""
    sid = require_session()
    if not sid:
        return jsonify({"error": "No active session."}), 400
    if "train_file" not in request.files or "val_file" not in request.files:
        return jsonify({"error": "Both a train CSV and a validation CSV are required."}), 400

    try:
        train_df = pd.read_csv(request.files["train_file"])
        val_df = pd.read_csv(request.files["val_file"])
    except Exception as e:
        return jsonify({"error": f"Could not parse CSV: {e}"}), 400

    if train_df.empty or val_df.empty:
        return jsonify({"error": "Uploaded train/validation CSVs must not be empty."}), 400
    if set(train_df.columns) != set(val_df.columns):
        return jsonify({"error": "Train and validation CSVs must have the same columns."}), 400

    train_df.to_csv(store.session_path(sid, "train.csv"), index=False)
    val_df.to_csv(store.session_path(sid, "val.csv"), index=False)

    # re-detect column types from the uploaded data so outcome selection and
    # coltype-aware preprocessing downstream stay consitent with what's
    # actually in these files
    combined = pd.concat([train_df, val_df], axis=0, ignore_index=True)
    cols = stats.detect_column_types(combined)
    coltypes = {c["name"]: c["type"] for c in cols}

    meta = store.load_meta(sid)
    meta.update({
        "coltypes": coltypes,
        "n_train": int(len(train_df)),
        "n_val": int(len(val_df)),
        "custom_split": True,
    })
    store.save_meta(sid, meta)
    analysis_log.log_action(
        sid, "upload_custom_split",
        inputs={"train_filename": request.files["train_file"].filename,
                "val_filename": request.files["val_file"].filename},
        outputs={"n_train": len(train_df), "n_val": len(val_df)})

    return jsonify({"ok": True, "n_train": len(train_df), "n_val": len(val_df), "columns": cols})


@bp.route("/api/train", methods=["POST"])
def train_config():
    """Store the training configuration; execution happens on the SSE stream."""
    sid = require_session()
    if not sid:
        return jsonify({"error": "No active session."}), 400
    body = request.get_json(force=True)
    try:
        cfg = workflow.make_train_config(sid, body)
    except workflow.WorkflowError as e:
        return jsonify(e.payload), e.status
    return jsonify({"ok": True, "task": cfg["task"], "n_models": len(cfg["models"])})


@bp.route("/api/train/stream")
def train_stream():
    sid = require_session()
    if not sid:
        return jsonify({"error": "No active session."}), 400
    try:
        events = workflow.train_events(sid)
    except workflow.WorkflowError as e:
        return jsonify(e.payload), e.status
    return Response((_sse(ev) for ev in events), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ===========================================================================
# 4. model testing
# ===========================================================================
@bp.route("/api/models")
def list_models():
    return jsonify({"models": store.list_models()})


@bp.route("/api/model/upload", methods=["POST"])
def model_upload():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded."}), 400
    f = request.files["file"]
    fname = f.filename or ""
    if not fname.lower().endswith((".pkl", ".joblib")):
        return jsonify({"error": "Please upload a .pkl (joblib) model file."}), 400
    store.ensure_dirs()
    name = _safe(fname.rsplit(".", 1)[0], max_len=80) + "_uploaded"
    f.save(store.model_path(name))
    return jsonify({"ok": True, "name": name})


@bp.route("/api/models/<name>", methods=["DELETE"])
def delete_model(name):
    if not store.model_exists(name):
        return jsonify({"error": "Model not found."}), 404
    store.delete_model(name)
    return jsonify({"ok": True})


@bp.route("/api/test", methods=["POST"])
def test_models():
    """Evaluate one or more saved models on the held-out test set (or a new CSV).

    The internal test partition is locked to the models of its first use.
    Testing any other model on it returns 409 {"locked": true} unless the
    request carries a non-empty unlock_reason, which is logged. External
    CSVs are never locked.

    With no threshold in the request each model uses the threshold saved
    with it (chosen on the validation set at training); a threshold given
    here overrides it for every model."""
    body = request.get_json(silent=True) or {}
    names = request.form.getlist("models") or body.get("models", [])
    names = list(dict.fromkeys(names))          # same model twice = once
    source = request.form.get("source") or body.get("source", "test")
    raw_thr = request.form.get("threshold")
    if raw_thr is None:
        raw_thr = body.get("threshold")
    try:
        user_threshold = _num_or_none(raw_thr, "Threshold")
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    if not names:
        return jsonify({"error": "No models selected."}), 400

    # choose dataframe
    external = source == "upload"
    ext_info = {}
    if external:
        if "file" not in request.files:
            return jsonify({"error": "Choose a CSV to test on."}), 400
        f = request.files["file"]
        raw = f.read()
        try:
            df = pd.read_csv(io.BytesIO(raw))
        except Exception as e:
            return jsonify({"error": f"Could not parse CSV: {e}"}), 400
        ext_info = {"filename": f.filename, "sha256": hashlib.sha256(raw).hexdigest(),
                    "n": int(len(df))}
        sid = require_session()       # optional: logged if a session is active
    else:
        sid = require_session()
        if not sid:
            return jsonify({"error": "No session test set; upload a CSV instead."}), 400
        err, _ = _test_lock_gate(sid, names, _unlock_reason(body))
        if err is not None:
            return err
        df = pd.read_csv(store.session_path(sid, "test.csv"))

    out, evaluated = workflow.evaluate_models(sid, names, df, external=external,
                                              ext_info=ext_info,
                                              user_threshold=user_threshold)
    if not external:
        out["test_lock"] = _record_test_use(sid, evaluated)
    return jsonify(out)


@bp.route("/api/model/features")
def model_features():
    """Feature list for a saved model (for building a single-prediction form)."""
    name = request.args.get("name")
    try:
        mdl = _load_model(name)
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 404
    return jsonify({"name": name, "features": mdl["feat_cols"],
                    "derived_features": _derived_features(mdl),
                    "outcome": mdl["outcome"], "task": mdl["task"],
                    "classes": mdl["classes"]})


@bp.route("/api/model/<name>/odds-ratios")
def model_odds_ratios(name):
    """The adjusted odds ratio table saved with a LogisticRegression model
    trained on a binary outcome (ml.adjusted_odds_ratios, fitted on the
    training partition)."""
    meta = None
    if store.model_exists(name):
        try:
            with open(store.model_meta_path(name)) as fh:
                meta = json.load(fh)
        except (OSError, ValueError):
            meta = None
    if not meta or not isinstance(meta.get("odds_ratios"), dict):
        return jsonify({"error": "No adjusted odds ratios for this model. They are saved "
                                 "for a LogisticRegression model trained on a binary "
                                 "outcome."}), 404
    return jsonify({**meta["odds_ratios"], "name": name, "model": meta.get("model"),
                    "outcome": meta.get("outcome")})


@bp.route("/api/predict-single", methods=["POST"])
def predict_single():
    """Upload a JSON row (+ choose a model) -> single prediction with probability."""
    try:
        if "model_file" in request.files and "json_file" in request.files:
            pipe_obj = joblib.load(request.files["model_file"])
            mdl = pipe_obj if isinstance(pipe_obj, dict) else {"pipe": pipe_obj,
                  "feat_cols": None, "task": "binary", "classes": None}
            row = json.load(request.files["json_file"])
        else:
            body = request.get_json(force=True)
            mdl = _load_model(body["model"])
            row = body.get("row", {})
            if isinstance(row, str):
                row = json.loads(row)
        if not isinstance(row, dict):
            return jsonify({"error": "The row must be a JSON object of {feature: value}."}), 400

        feat_cols = mdl["feat_cols"] or list(row.keys())
        task = mdl["task"] or "binary"
        if mdl.get("missing_handling"):
            # same training-fitted fills and indicators as the model saw;
            # indicators always come from whether the value was given
            derived = set(_derived_features(mdl))
            frame = pd.DataFrame([{c: row.get(c, np.nan) for c in feat_cols
                                   if c not in derived}])
            row = _apply_model_missing(frame, mdl).iloc[0].to_dict()
        result = ml.predict_single(mdl["pipe"], row, feat_cols, task, mdl.get("classes"))
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 404
    except Exception as e:
        return jsonify({"error": f"Could not predict: {e}"}), 400
    return jsonify(result)


# ===========================================================================
# 5. spline
# ===========================================================================
@bp.route("/api/spline", methods=["POST"])
def spline_fit():
    sid = require_session()
    if not sid:
        return jsonify({"error": "No active session."}), 400
    body = request.get_json(force=True)
    df = pd.read_csv(store.session_path(sid, "full.csv"))
    try:
        res = spline_mod.fit_rcs(df, body["predictor"], body["outcome"],
                                 n_knots=body.get("n_knots", 4))
    except Exception as e:
        return jsonify({"error": str(e)}), 400
    res["png"] = plots.fig_to_png(plots.spline_plot(
        res["x"], res["logodds"], res["lower"], res["upper"], res["knots"],
        predictor=res["predictor"],
        title=f"RCS: {res['outcome']} ~ {res['predictor']} ({res['n_knots']} knots)"))
    analysis_log.log_action(sid, "fit_spline",
                            inputs={"predictor": res["predictor"], "outcome": res["outcome"],
                                    "n_knots": res["n_knots"]},
                            outputs={"aic": res["aic"], "n": res["n"]})
    return jsonify(res)


# ===========================================================================
# 6. clinical epi
# ===========================================================================
def _cells(b):
    return {k: b[k] for k in ("a", "b", "c", "d")}


def _time_points(value):
    """optional list of follow-up times for risk tables, None when not given."""
    if value is None or value == "" or value == []:
        return None
    if not isinstance(value, (list, tuple)):
        raise ValueError("time_points must be a list of numbers.")
    try:
        pts = [float(v) for v in value]
    except (TypeError, ValueError):
        raise ValueError("time_points must be a list of numbers.")
    if any(not math.isfinite(v) or v < 0 for v in pts):
        raise ValueError("time_points must be numbers of 0 or more.")
    return pts


@bp.route("/api/epi/or", methods=["POST"])
def epi_or():
    b = request.get_json(force=True)
    try:
        res = epi.two_by_two(b["a"], b["b"], b["c"], b["d"])
    except (KeyError, TypeError, ValueError) as e:
        return jsonify({"error": f"Invalid 2x2 table: {e}"}), 400
    sid = require_session()
    if sid:     # the calculator works without a dataset, it's only logged with one
        analysis_log.log_action(sid, "epi_or", inputs=_cells(b), outputs=_sanitize({
            k: res.get(k) for k in ("odds_ratio", "or_ci", "risk_ratio", "rr_ci",
                                    "abs_risk_diff", "rd_ci", "nnt", "nnt_ci",
                                    "p_value", "fisher_p_value", "corrected")}))
    return jsonify(res)


@bp.route("/api/epi/nnt", methods=["POST"])
def epi_nnt():
    b = request.get_json(force=True)
    try:
        res = epi.nnt_nnh(b["a"], b["b"], b["c"], b["d"])
    except (KeyError, TypeError, ValueError) as e:
        return jsonify({"error": f"Invalid 2x2 table: {e}"}), 400
    sid = require_session()
    if sid:
        analysis_log.log_action(sid, "epi_nnt", inputs=_cells(b), outputs=_sanitize({
            k: res.get(k) for k in ("measure", "value", "abs_risk_diff", "rd_ci",
                                    "nnt_ci", "risk_exposed", "risk_unexposed")}))
    return jsonify(res)


@bp.route("/api/epi/km", methods=["POST"])
def epi_km():
    sid = require_session()
    if not sid:
        return jsonify({"error": "No active session."}), 400
    b = request.get_json(force=True)
    try:
        time_points = _time_points(b.get("time_points"))
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    df = pd.read_csv(store.session_path(sid, "full.csv"))
    try:
        res = epi.kaplan_meier(df, b["time"], b["event"], b.get("group") or None,
                               time_points=time_points)
    except Exception as e:
        return jsonify({"error": str(e)}), 400
    res["png"] = plots.fig_to_png(plots.km_plot(res["curves"], risk_table=res["risk_table"]))
    analysis_log.log_action(sid, "epi_km",
                            inputs={"time": b["time"], "event": b["event"],
                                    "group": b.get("group"), "time_points": time_points},
                            outputs=_sanitize({"n_curves": len(res["curves"]),
                                               "n": sum(c.get("n", 0) for c in res["curves"]),
                                               "logrank": res["logrank"]}))
    return jsonify(res)


@bp.route("/api/epi/cox", methods=["POST"])
def epi_cox():
    sid = require_session()
    if not sid:
        return jsonify({"error": "No active session."}), 400
    b = request.get_json(force=True)
    categorical = b.get("categorical") or []
    reference = b.get("reference") or {}
    ph_transform = b.get("ph_transform") or "rank"
    if not isinstance(categorical, (list, tuple)) or not isinstance(reference, dict):
        return jsonify({"error": "categorical must be a list of columns and reference "
                                 "an object of {column: level}."}), 400
    df = pd.read_csv(store.session_path(sid, "full.csv"))
    try:
        res = epi.cox_ph(df, b["time"], b["event"], b["covariates"],
                         categorical=list(categorical), reference=reference,
                         ph_transform=ph_transform)
    except Exception as e:
        return jsonify({"error": str(e)}), 400
    analysis_log.log_action(sid, "epi_cox",
                            inputs={"time": b["time"], "event": b["event"],
                                    "covariates": b["covariates"],
                                    "categorical": res.get("categorical"),
                                    "reference": res.get("reference_levels"),
                                    "ph_transform": ph_transform},
                            outputs=_sanitize({"concordance": res["concordance"], "n": res["n"],
                                               "n_events": res.get("n_events"),
                                               "ph_test": {"transform": ph_transform,
                                                           "global": res["ph_test"]["global"]}}))
    return jsonify(res)


@bp.route("/api/epi/cif", methods=["POST"])
def epi_cif():
    """Cumulative incidence with competing risks (Aalen-Johansen), Gray's
    test across groups and the naive 1 minus Kaplan-Meier for comparison."""
    sid = require_session()
    if not sid:
        return jsonify({"error": "No active session."}), 400
    b = request.get_json(silent=True) or {}
    if not b.get("time") or not b.get("event"):
        return jsonify({"error": "Choose a time column and an event column."}), 400
    try:
        time_points = _time_points(b.get("time_points"))
        k = _num_or_none(b.get("event_of_interest"), "The event of interest")
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    k = 1 if k is None else (int(k) if float(k).is_integer() else k)
    group = b.get("group") or None
    df = pd.read_csv(store.session_path(sid, "full.csv"))
    try:
        res = epi.cumulative_incidence(df, b["time"], b["event"], event_of_interest=k,
                                       group_col=group, time_points=time_points)
    except (KeyError, TypeError, ValueError) as e:
        return jsonify({"error": str(e)}), 400
    res["png"] = plots.fig_to_png(plots.cif_plot(res["curves"], naive=res["naive"],
                                                 risk_table=res["risk_table"]))
    gray = res.get("gray_test") or {}
    analysis_log.log_action(sid, "epi_cif",
                            inputs={"time": b["time"], "event": b["event"],
                                    "event_of_interest": k, "group": group},
                            outputs=_sanitize({"n": sum(c["n"] for c in res["curves"]),
                                               "n_curves": len(res["curves"]),
                                               "gray_p": gray.get("p_value")}))
    return jsonify(res)


@bp.route("/api/epi/hl", methods=["POST"])
def epi_hl():
    """Hosmer-Lemeshow from a saved model applied to the test set. This uses
    the internal test partition, so it is under the same test-set lock as
    /api/test."""
    sid = require_session()
    if not sid:
        return jsonify({"error": "No active session."}), 400
    b = request.get_json(force=True)
    try:
        mdl = _load_model(b["model"])
    except Exception as e:
        return jsonify({"error": f"Could not load model: {e}"}), 400
    if mdl["task"] != "binary" or not mdl["feat_cols"]:
        return jsonify({"error": "Hosmer-Lemeshow needs a binary model trained in ClinTAB-ML."}), 400
    err, _ = _test_lock_gate(sid, [b["model"]], _unlock_reason(b))
    if err is not None:
        return err
    df = pd.read_csv(store.session_path(sid, "test.csv"))
    if mdl["outcome"] not in df.columns:
        return jsonify({"error": "Outcome column not found in the test set."}), 400
    y, _ = ml.encode_outcome(df[mdl["outcome"]], "binary", mdl.get("classes"))
    mask = ~pd.isna(y)
    try:
        scores = ml.predict_scores(mdl["pipe"], df[mdl["feat_cols"]][mask], "binary")
    except Exception as e:
        return jsonify({"error": f"Could not score the test set: {e}"}), 400
    res = epi.hosmer_lemeshow(np.asarray(y)[mask], scores)
    res["png"] = plots.fig_to_png(plots.calibration_hl_plot(
        res["mean_pred"], res["observed_rate"]))
    _record_test_use(sid, [b["model"]])
    model_type, model_outcome = _model_identity(b["model"], mdl)
    analysis_log.log_action(sid, "epi_hl",
                            inputs={"model": b["model"], "source": "internal_test",
                                    "model_type": model_type, "outcome": model_outcome},
                            outputs={"hl_statistic": res["hl_statistic"],
                                     "p_value": res["p_value"]})
    return jsonify(res)


# ===========================================================================
# 6b. sample size (riley et al. / pmsampsize), works without a dataset
# ===========================================================================
def _train_outcome_counts(sid, outcome, exclude):
    """(n, events, n_parameters, task) from the session's training
    partition: rows with an outcome, rows in the positive (second) class,
    and candidate parameters for the features training would use."""
    meta = store.load_meta(sid) or {}
    df = pd.read_csv(store.session_path(sid, "train.csv"))
    if outcome not in df.columns:
        raise ValueError(f"Outcome column {outcome!r} is not in the training data.")
    task = ml.determine_task(df[outcome])
    feat_cols = _feature_cols(meta, df, outcome, exclude)
    k = ml.count_parameters(df, feat_cols, meta.get("coltypes", {}))
    if task == "binary":
        y, _ = ml.encode_outcome(df[outcome], task)
        y = np.asarray(y, dtype=float)
        y = y[~np.isnan(y)]
        return int(len(y)), int(np.sum(y == 1)), k, task
    n = int(df[outcome].notna().sum())
    return n, None, k, task


def _exclude_list(value):
    if value is None:
        return []
    if isinstance(value, str):
        return [c.strip() for c in value.split(",") if c.strip()]
    return list(value)


@bp.route("/api/samplesize", methods=["POST"])
def sample_size():
    b = request.get_json(silent=True) or {}
    otype = str(b.get("outcome_type") or "binary").strip().lower()
    if otype not in ("binary", "continuous"):
        return jsonify({"error": "outcome_type must be binary or continuous."}), 400
    compare = b.get("compare")
    sid = require_session()
    if compare and not sid:
        return jsonify({"error": "Comparing with the data needs an active dataset."}), 400
    if compare is not None and not isinstance(compare, dict):
        return jsonify({"error": "compare must be an object {outcome, exclude}."}), 400

    def num(key, what):
        return _num_or_none(b.get(key), what)

    try:
        n_par = num("n_parameters", "The number of parameters")
        if n_par is None:
            raise ValueError("Give the number of candidate predictor parameters.")
        opts = {}
        if otype == "binary":
            prevalence = num("prevalence", "The prevalence")
            if prevalence is None:
                raise ValueError("Give the anticipated outcome prevalence.")
            for key, what in (("cstatistic", "The C statistic"),
                              ("csrsquared", "The Cox-Snell R2"),
                              ("nagrsquared", "The Nagelkerke R2"),
                              ("shrinkage", "Shrinkage"), ("delta", "delta"),
                              ("margin", "margin")):
                v = num(key, what)
                if v is not None:
                    opts[key] = v
            result = samplesize.binary_sample_size(prevalence, n_par, **opts)
        else:
            needed = {}
            for key, what in (("rsquared", "R2"), ("intercept", "The mean outcome (intercept)"),
                              ("sd", "The outcome SD")):
                needed[key] = num(key, what)
                if needed[key] is None:
                    raise ValueError("Give the anticipated R2, the mean outcome "
                                     "(intercept) and the outcome SD.")
            for key, what in (("shrinkage", "Shrinkage"), ("delta", "delta"),
                              ("mmoe", "mmoe")):
                v = num(key, what)
                if v is not None:
                    opts[key] = v
            result = samplesize.continuous_sample_size(
                needed["rsquared"], n_par, needed["intercept"], needed["sd"], **opts)
        comparison = None
        if compare:
            outcome = compare.get("outcome")
            n, events, k, task = _train_outcome_counts(
                sid, outcome, _exclude_list(compare.get("exclude")))
            if otype == "binary" and task != "binary":
                raise ValueError(f"{outcome} is not a binary outcome, so it can't be "
                                 "compared with a binary sample size.")
            if otype == "continuous" and task != "continuous":
                raise ValueError(f"{outcome} is not a continuous outcome, so it can't be "
                                 "compared with a continuous sample size.")
            # a continuous outcome has no events, every row counts
            comparison = samplesize.compare_with_data(
                result, n, events if events is not None else n, k)
    except (TypeError, ValueError) as e:
        return jsonify({"error": str(e)}), 400

    if sid:
        a = result.get("assumptions", {})
        inputs = {"outcome_type": otype, "n_parameters": a.get("n_parameters"),
                  "shrinkage": a.get("shrinkage")}
        if otype == "binary":
            inputs["prevalence"] = a.get("prevalence")
            for key in ("cstatistic", "csrsquared", "nagrsquared"):
                if key in opts:
                    inputs[key] = opts[key]
        else:
            inputs["rsquared"] = a.get("rsquared")
        outputs = {"min_n": result.get("min_n"), "min_events": result.get("min_events"),
                   "epp": result.get("epp"), "criteria": result.get("criteria")}
        if comparison:
            outputs["compare"] = {k: comparison.get(k) for k in ("adequate", "n", "events")}
        analysis_log.log_action(sid, "sample_size", inputs=_sanitize(inputs),
                                outputs=_sanitize(outputs))
    return jsonify({"result": result, "compare": comparison})


@bp.route("/api/samplesize/defaults")
def sample_size_defaults():
    """Prevalence, parameters, n and events from the training partition, so
    the sample size form can be prefilled. Binary outcomes only."""
    sid = require_session()
    if not sid:
        return jsonify({"error": "No active session."}), 400
    outcome = request.args.get("outcome")
    if not outcome:
        return jsonify({"error": "Choose an outcome."}), 400
    try:
        n, events, k, task = _train_outcome_counts(
            sid, outcome, _exclude_list(request.args.get("exclude")))
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    if task != "binary":
        return jsonify({"error": f"{outcome} is not a binary outcome. Defaults are only "
                                 "filled in for a binary outcome."}), 400
    return jsonify({"prevalence": round(events / n, 4) if n else None,
                    "n_parameters": k, "n": n, "events": events})


# ===========================================================================
# 6c. teaching mode: leakage demo on the user's own data
# ===========================================================================
TEACHING_MAX_SEEDS = 5


@bp.route("/api/teaching", methods=["POST"])
def teaching_config():
    """Store the leakage demo configuration; it runs on the SSE stream."""
    sid = require_session()
    if not sid:
        return jsonify({"error": "No active session."}), 400
    meta = store.load_meta(sid) or {}
    if meta.get("stage") != "confirmed":
        return jsonify({"error": "Confirm the dataset first."}), 400
    b = request.get_json(silent=True) or {}
    outcome = b.get("outcome")
    exclude = _exclude_list(b.get("exclude"))
    model = b.get("model") or "logistic"
    cols = list(pd.read_csv(store.session_path(sid, "full.csv"), nrows=0).columns)
    if outcome not in cols:
        return jsonify({"error": f"Outcome column {outcome!r} is not in the data."}), 400
    unknown = [c for c in exclude if c not in cols]
    if unknown:
        return jsonify({"error": f"Unknown column(s) to exclude: {unknown}"}), 400
    if model not in teaching.MODELS:
        return jsonify({"error": f"Unknown model {model!r}. Use one of "
                                 f"{list(teaching.MODELS)}."}), 400
    try:
        n_seeds = int(b["n_seeds"]) if b.get("n_seeds") not in (None, "") else 3
        max_rows = int(b["max_rows"]) if b.get("max_rows") not in (None, "") else 20000
    except (TypeError, ValueError):
        return jsonify({"error": "n_seeds and max_rows must be whole numbers."}), 400
    if not 1 <= n_seeds <= TEACHING_MAX_SEEDS:
        return jsonify({"error": f"n_seeds must be between 1 and {TEACHING_MAX_SEEDS}."}), 400
    if max_rows < 1:
        return jsonify({"error": "max_rows must be at least 1."}), 400
    y = pd.read_csv(store.session_path(sid, "full.csv"), usecols=[outcome])[outcome]
    if y.dropna().nunique() != 2:
        return jsonify({"error": f"Teaching mode needs a binary outcome (exactly 2 values), "
                                 f"but {outcome} has {int(y.dropna().nunique())}."}), 400
    meta["teaching_config"] = {"outcome": outcome, "exclude": exclude, "model": model,
                               "seeds": list(range(1, n_seeds + 1)), "max_rows": max_rows}
    store.save_meta(sid, meta)
    return jsonify({"ok": True})


@bp.route("/api/teaching/stream")
def teaching_stream():
    """SSE: progress messages, then the leakage demo result and its plot.
    The demo runs on a background thread (joblib threads inside, never
    processes, so it also works in the packaged desktop app)."""
    sid = require_session()
    if not sid:
        return jsonify({"error": "No active session."}), 400
    meta = store.load_meta(sid) or {}
    cfg = meta.get("teaching_config")
    if not cfg:
        return jsonify({"error": "No teaching configuration. Call /api/teaching first."}), 400
    df = pd.read_csv(store.session_path(sid, "full.csv"))
    coltypes = meta.get("coltypes", {})
    feat_cols = _feature_cols(meta, df, cfg["outcome"], cfg.get("exclude"))

    def generate():
        q = queue.Queue()
        box = {}

        def work():
            try:
                box["result"] = teaching.leakage_demo(
                    df, cfg["outcome"], feat_cols, coltypes=coltypes, model=cfg["model"],
                    seeds=cfg["seeds"], max_rows=cfg["max_rows"],
                    progress=lambda m: q.put(("progress", str(m))))
            except Exception as e:
                box["error"] = e
            finally:
                q.put(("done", None))

        threading.Thread(target=work, daemon=True).start()
        yield _sse({"event": "progress", "message": "Starting the leakage demo"})
        while True:
            try:
                kind, msg = q.get(timeout=15)
            except queue.Empty:
                yield ": keep-alive\n\n"           # sse comment, keeps proxies from timing out
                continue
            if kind == "done":
                break
            yield _sse({"event": "progress", "message": msg})
        if "error" in box:
            yield _sse({"event": "error", "error": str(box["error"])})
            return
        result = box["result"]
        try:
            png = plots.fig_to_png(plots.teaching_plot(result))
        except Exception:
            png = None
        arms = [{"arm": a["arm"],
                 **{q_: (a.get(q_) or {}).get("mean")
                    for q_ in ("reported_auroc", "lockbox_auroc", "optimism")}}
                for a in result.get("arms", [])]
        analysis_log.log_action(sid, "leakage_demo",
                                inputs={"outcome": cfg["outcome"], "model": cfg["model"],
                                        "seeds": cfg["seeds"], "max_rows": cfg["max_rows"]},
                                outputs=_sanitize({"arms": arms}))
        yield _sse({"event": "complete", "result": result, "png": png})

    return Response(generate(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ===========================================================================
# 7. pdf export (any chart), "render this data as a downloadable pdf"
# ===========================================================================
def _build_fig(kind, data):
    if kind == "roc":
        return plots.roc_overlay(data["series"])
    if kind == "pr":
        return plots.pr_overlay(data["series"])
    if kind == "confusion":
        return plots.confusion_plot(data["confusion"])
    if kind == "calibration":
        return plots.calibration_plot(data["prob_pred"], data["prob_true"])
    if kind == "residuals":
        return plots.residual_plot(data["pred"], data["resid"])
    if kind == "pred_vs_actual":
        return plots.pred_vs_actual_plot(data["actual"], data["pred"])
    if kind == "importance":
        return plots.importance_plot(data["names"], data["values"])
    if kind == "spline":
        return plots.spline_plot(data["x"], data["logodds"], data["lower"],
                                 data["upper"], data["knots"], data.get("predictor", "x"))
    if kind == "km":
        return plots.km_plot(data["curves"], risk_table=data.get("risk_table"))
    if kind == "hl":
        return plots.calibration_hl_plot(data["mean_pred"], data["observed_rate"])
    if kind == "cif":
        return plots.cif_plot(data["curves"], naive=data.get("naive"),
                              risk_table=data.get("risk_table"))
    if kind == "dca":
        # the /api/test "dca" object: {thresholds, treat_all, models}
        return plots.dca_plot(data.get("models") or data["curves"], data["treat_all"],
                              data["thresholds"])
    if kind == "calibration_flexible":
        return _flexible_calibration_fig(data)
    if kind == "teaching":
        return plots.teaching_plot(data.get("result") or data)
    if kind == "flow":
        return plots.flow_plot(data["flow"], data.get("n_start"),
                               title=data.get("title") or "Cohort")
    raise ValueError(f"Unknown chart kind: {kind}")


@bp.route("/api/render/pdf", methods=["POST"])
def render_pdf():
    b = request.get_json(force=True)
    try:
        fig = _build_fig(b["kind"], b["data"])
    except (KeyError, TypeError, ValueError) as e:
        return jsonify({"error": f"Could not render that chart: {e}"}), 400
    pdf = plots.fig_to_pdf_bytes(fig)
    return send_file(io.BytesIO(pdf), mimetype="application/pdf",
                     as_attachment=True,
                     download_name=f"{_safe(b.get('name', b['kind']))}.pdf")


# ===========================================================================
# 8. reports (methods text + tripod+ai coverage), from the analysis log
# ===========================================================================
@bp.route("/api/report/methods")
def report_methods():
    sid = require_session()
    if not sid:
        return jsonify({"error": "No active session."}), 400
    return jsonify({"text": methods_text.generate_methods_text(sid)})


@bp.route("/api/report/tripod")
def report_tripod():
    sid = require_session()
    if not sid:
        return jsonify({"error": "No active session."}), 400
    return jsonify(tripod_report.generate_tripod_report(sid))


@bp.route("/api/report/verify-log")
def report_verify_log():
    """Check the analysis log's hash chain: {ok, n_entries, first_bad_line, legacy}."""
    sid = require_session()
    if not sid:
        return jsonify({"error": "No active session."}), 400
    return jsonify(analysis_log.verify_log(sid))


@bp.route("/api/report/log")
def report_log():
    """Every analysis log entry, oldest first, for the step-by-step view."""
    sid = require_session()
    if not sid:
        return jsonify({"error": "No active session."}), 400
    return jsonify({"entries": analysis_log.read_log(sid)})


@bp.route("/api/report/log/download")
def report_log_download():
    """The raw analysis log (JSON Lines), exactly as written, hashes included."""
    sid = require_session()
    if not sid:
        return jsonify({"error": "No active session."}), 400
    path = analysis_log.log_path(sid)
    if not os.path.exists(path):
        return jsonify({"error": "Nothing has been logged yet."}), 404
    return send_file(path, mimetype="application/x-ndjson", as_attachment=True,
                     download_name=f"clintab_analysis_log_{sid}.jsonl")
