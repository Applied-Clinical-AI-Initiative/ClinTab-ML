"""workflow.py
The steps behind the confirm, training and testing screens, as plain
functions with no Flask. routes.py, the in-app assistant (agent_tools.py) and
the MCP server (clintab_mcp.py) all call these, so every path runs the same
code and writes the same analysis log.

  confirm()             cohort, split, missing-data handling, saved partitions
  make_train_config()   check and store a training configuration
  train_events()        train the configured models, one event dict per step
  test_lock_check()     the internal test partition's lock (see LOCK_MESSAGE)
  evaluate_models()     metrics and plots for saved models on a data frame

Errors the user can fix raise WorkflowError, whose payload is the JSON body
the web app returns.
"""
import json
import math
import os
import re
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from clintab import analysis_log
from clintab import cohort as cohort_mod
from clintab import ml
from clintab import plots
from clintab import stats
from clintab import store
from clintab import validation


class WorkflowError(Exception):
    """A request the analysis can't run. payload is the JSON body the web app
    sends back (it always has "error"), status the HTTP status code."""

    def __init__(self, payload, status=400):
        if isinstance(payload, str):
            payload = {"error": payload}
        super().__init__(payload.get("error", ""))
        self.payload = payload
        self.status = status


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def sanitize(o):
    """Recursively make a payload strict-JSON safe: NaN/Infinity -> null, and
    numpy scalars/arrays -> plain Python. Browsers' JSON.parse rejects the NaN
    and Infinity tokens that Python's json module emits by default (e.g. from
    a metric that's undefined for a degenerate train/val split)."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, np.floating):
        f = float(o)
        return f if math.isfinite(f) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.ndarray):
        return sanitize(o.tolist())
    if isinstance(o, dict):
        return {k: sanitize(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [sanitize(v) for v in o]
    return o


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


_TS_SUFFIX = re.compile(r"_\d{8}-\d{6}$")


def model_identity(name, mdl=None):
    """(model type, outcome) for a saved model, from its sidecar meta, else
    from the loaded object, else None. Used so logs and reports name models
    by type and outcome instead of by file id."""
    model_type, outcome = None, (mdl or {}).get("outcome")
    try:
        with open(store.model_meta_path(name)) as fh:
            m = json.load(fh)
        model_type = m.get("model") or model_type
        outcome = m.get("outcome") or outcome
    except (OSError, ValueError):
        pass
    if model_type is None and name and not name.endswith("_uploaded"):
        stem = _TS_SUFFIX.sub("", name)
        model_type = stem.split("_", 1)[0] if _TS_SUFFIX.search(name) else None
    return model_type, outcome


def num_or_none(value, what):
    """float, or None for a missing or blank value. ValueError with a plain
    message otherwise."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{what} must be a number.")
    if not math.isfinite(out):
        raise ValueError(f"{what} must be a number.")
    return out


def cohort_payload(flow, n_start):
    n_final = flow[-1]["n_after"] if flow else n_start
    return {"flow": flow, "lines": cohort_mod.summarize_flow(flow, n_start),
            "n_start": int(n_start), "n_final": int(n_final)}


def feature_cols(meta, df, outcome, exclude):
    """the model features: every column but the outcome, the excluded ones
    and date columns (dates are never features)."""
    exclude = list(exclude or [])
    for c, t in (meta or {}).get("coltypes", {}).items():
        if t == "date" and c not in exclude:
            exclude.append(c)
    return ml.feature_columns(df, outcome, exclude)


def apply_model_missing(df, mdl):
    """Run new data (an external CSV, a single row) through the missing-data
    handling the model was trained with: training-fitted fill values and
    missing indicators. Session partitions already had it applied at confirm."""
    mh = (mdl or {}).get("missing_handling")
    if not mh:
        return df
    # never fill the outcome: rows without one are dropped from evaluation
    decisions = {c: d for c, d in mh.get("decisions", {}).items() if c != mdl.get("outcome")}
    return stats.apply_fitted_missing_handling(
        df, decisions,
        {"fills": mh.get("fills", {}), "indicators": mh.get("indicators", {})})


def derived_features(mdl):
    """indicator columns the app builds itself, so a form shouldn't ask for them."""
    return list(((mdl or {}).get("missing_handling") or {}).get("indicators", {}).values())


def load_model(name):
    """Load a saved model by name. Pickles run code when loaded, so this is
    only for model files you trust (see the security note in the README)."""
    if not store.model_exists(name):
        raise FileNotFoundError(f"Model not found: {name}")
    obj = joblib.load(store.model_path(name))
    if not isinstance(obj, dict):       # raw pipeline pickle (user uploaded)
        return {"pipe": obj, "feat_cols": None, "outcome": None,
                "task": None, "classes": None, "threshold": 0.5}
    return obj


def flexible_calibration_fig(coords, name="model", title="Calibration"):
    """flexible calibration plot from ml.binary_metrics coords (or the same
    keys flattened, as the page may send them back for a pdf)."""
    flex = coords.get("calibration_flexible") or {}
    binned = coords.get("calibration") or {}
    return plots.flexible_calibration_plot(
        flex.get("p_grid", coords.get("p_grid")), flex.get("observed", coords.get("observed")),
        binned_pred=binned.get("prob_pred", coords.get("binned_pred")),
        binned_obs=binned.get("prob_true", coords.get("binned_obs")),
        predictions=coords.get("risk_histogram", coords.get("predictions")),
        stats=coords.get("calibration_stats", coords.get("stats")),
        name=coords.get("name", name), title=coords.get("title", title))


# ---------------------------------------------------------------------------
# test-set lock: once the internal test partition has been used, testing a
# model that wasn't in that first use needs a stated reason, because picking a
# model after seeing test results makes the test results optimistic.
# ---------------------------------------------------------------------------
LOCK_MESSAGE = ("The internal test partition has already been used. Choosing a model "
                "after seeing test results makes those results optimistic, so testing "
                "a new model on it needs a reason, which is logged.")


def test_lock_check(sid, names, unlock_reason, actor=None):
    """Returns (locked_payload or None, new_models). new_models are the
    requested models outside the lock. With no reason, locked_payload is the
    409 body the web app returns; with a reason, the new models join the lock
    and a test_unlock entry is logged."""
    meta = store.load_meta(sid) or {}
    lock = meta.get("test_lock")
    if not lock:
        return None, []
    new = [n for n in names if n not in lock.get("models", [])]
    if not new:
        return None, []
    if not unlock_reason:
        return {"error": LOCK_MESSAGE, "locked": True, "new_models": new,
                "locked_models": lock.get("models", [])}, new
    lock["models"] = list(lock.get("models", [])) + new
    meta["test_lock"] = lock
    store.save_meta(sid, meta)
    analysis_log.log_action(sid, "test_unlock",
                            inputs={"reason": unlock_reason, "models": new},
                            outputs={"locked_models": lock["models"]}, actor=actor)
    return None, new


def record_test_use(sid, evaluated):
    """First use of the internal test partition: lock it to these models."""
    if not evaluated:
        return (store.load_meta(sid) or {}).get("test_lock")
    meta = store.load_meta(sid) or {}
    if not meta.get("test_lock"):
        meta["test_lock"] = {"locked_at": now_iso(), "models": list(evaluated)}
        store.save_meta(sid, meta)
    return meta["test_lock"]


# ===========================================================================
# confirm: cohort, split, missing data, saved partitions
# ===========================================================================
def confirm(sid, body, actor=None):
    """The /api/confirm step for an uploaded session. body is the same JSON
    the page sends: types, missing, ratios, method, stratify_col, smote, seed
    and cohort (filters). Returns the response payload."""
    coltypes = body.get("types", {})          # {col: binary|categorical|continuous|date|exclude}
    missing = body.get("missing") or {}       # {col: include|zero|impute|impute_indicator|remove}
    ratios = body.get("ratios", [0.70, 0.15, 0.15])
    method = body.get("method", "random")      # random | stratified
    stratify_col = body.get("stratify_col") or None
    smote_pref = bool(body.get("smote", False))
    try:
        seed = int(body.get("seed", 42))
        r = [float(x) for x in ratios]
    except (TypeError, ValueError):
        raise WorkflowError("Split ratios and seed must be numbers.")
    if len(r) != 3 or min(r) <= 0:
        raise WorkflowError("Train, validation and test shares must all be above zero.")
    r = [x / sum(r) for x in r]
    if not isinstance(missing, dict):
        raise WorkflowError("Missing-data decisions must be an object of {column: decision}.")
    bad = sorted({str(d) for d in missing.values() if d not in stats.MISSING_DECISIONS})
    if bad:
        raise WorkflowError(f"Unknown missing-data decision(s): {bad}. "
                            f"Use one of {list(stats.MISSING_DECISIONS)}.")

    filters = body.get("cohort") or []
    df = pd.read_csv(store.session_path(sid, "raw.csv"))
    # the cohort comes first, so missingness, fills and the split all
    # describe the study cohort, not the whole file
    cohort_info = None
    if filters:
        n_start = len(df)
        try:
            df, flow = cohort_mod.apply_filters(df, filters)
        except cohort_mod.CohortFilterError as e:
            raise WorkflowError({"error": str(e), "problems": e.problems})
        except (TypeError, ValueError) as e:
            raise WorkflowError({"error": f"Could not apply the cohort filters: {e}",
                                 "problems": [str(e)]})
        if len(df) == 0:
            raise WorkflowError({"error": "No rows are left after the cohort filters. "
                                          "Loosen a filter and try again.",
                                 "cohort": cohort_payload(flow, n_start)})
        cohort_info = cohort_payload(flow, n_start)
    # measured before anything is dropped or filled, for the log and tripod
    missing_pct = stats.missing_percentages(df)
    missing = {c: d for c, d in missing.items() if c in df.columns}

    # drop removed + excluded columns now; fills wait until after the split so
    # they can be learned from the training partition alone
    excluded = [c for c, t in coltypes.items() if t == "exclude"]
    removed = [c for c, d in missing.items() if d == "remove"]
    df = df.drop(columns=[c for c in df.columns if c in set(excluded) | set(removed)])
    kept_types = {c: t for c, t in coltypes.items()
                  if t != "exclude" and c in df.columns}
    # columns an assistant's plan leaves out of the model: kept in the data
    # (other tabs use them) but not described as part of the analysis
    unused = [c for c in body.get("unused") or [] if c in df.columns]

    if method == "stratified" and stratify_col not in df.columns:
        raise WorkflowError("Choose a column to stratify by (it can't be excluded or removed).")

    # split -------------------------------------------------------------
    # stratify on string labels, so a still-missing value is just one more level
    strat = df[stratify_col].astype(str) if method == "stratified" else None
    try:
        train, temp = train_test_split(df, test_size=(r[1] + r[2]),
                                       random_state=seed, stratify=strat)
        strat2 = temp[stratify_col].astype(str) if strat is not None else None
        val_frac = r[1] / (r[1] + r[2])
        val, test = train_test_split(temp, test_size=(1 - val_frac),
                                     random_state=seed, stratify=strat2)
    except (ValueError, TypeError):
        # stratification can fail on tiny/rare classes -> fall back to random
        try:
            train, temp = train_test_split(df, test_size=(r[1] + r[2]), random_state=seed)
            val, test = train_test_split(temp, test_size=(r[2] / (r[1] + r[2])),
                                         random_state=seed)
        except ValueError:
            raise WorkflowError("Not enough rows to make three non-empty partitions.")
        if method == "stratified":
            method = "random (stratify fell back)"

    # class imbalance note: reports the minority share (observed values, before
    # any fill), never recommends resampling (it usually worsens calibration,
    # van den Goorbergh et al. 2022)
    smote_hint = None
    if stratify_col and stratify_col in df.columns:
        balance = stats.class_balance(df[stratify_col])
        if balance is not None:
            smote_hint = {"column": stratify_col, **balance}

    # missing data: fill values come from the training partition only, then
    # the same values go to validation, test and the full cleaned dataset
    fitted = stats.fit_missing_handling(train, missing, kept_types)
    train, val, test, df = (stats.apply_fitted_missing_handling(p, missing, fitted)
                            for p in (train, val, test, df))
    for ind in fitted["indicators"].values():
        kept_types[ind] = "binary"

    # save cleaned full dataset + partitions
    df.to_csv(store.session_path(sid, "full.csv"), index=False)

    for name, part in [("train", train), ("val", val), ("test", test)]:
        part.to_csv(store.session_path(sid, f"{name}.csv"), index=False)

    meta = store.load_meta(sid)
    meta.update({
        "stage": "confirmed",
        "custom_split": False,          # a new split replaces any uploaded one
        "coltypes": kept_types,
        "missing": missing,
        "missing_pct": missing_pct,
        "fill_values": fitted["fills"],
        "indicators": fitted["indicators"],
        "excluded": excluded,
        "split": {"ratios": r, "method": method, "stratify_col": stratify_col, "seed": seed},
        "smote_pref": smote_pref,
        "n_rows_clean": int(len(df)),
        "n_train": int(len(train)), "n_val": int(len(val)), "n_test": int(len(test)),
        "smote_hint": smote_hint,
        "cohort": ({"filters": filters, "flow": cohort_info["flow"],
                    "n_start": cohort_info["n_start"], "n_final": cohort_info["n_final"]}
                   if cohort_info else None),
    })
    store.save_meta(sid, sanitize(meta))
    if cohort_info:
        analysis_log.log_action(sid, "cohort_filter", inputs={"filters": filters},
                                outputs=sanitize({"flow": cohort_info["flow"],
                                                  "n_start": cohort_info["n_start"],
                                                  "n_final": cohort_info["n_final"]}),
                                actor=actor)
    analysis_log.log_action(sid, "confirm",
                            inputs={"method": method, "ratios": r, "seed": seed,
                                    "stratify_col": stratify_col, "smote_pref": smote_pref,
                                    "missing": missing, "missing_pct": missing_pct,
                                    "excluded": excluded, "smote_hint": smote_hint,
                                    # 0 tells the reports an earlier cohort no longer applies
                                    "cohort_filters": len(filters) if cohort_info else 0,
                                    **({"unused": unused} if unused else {})},
                            outputs={"n_rows": int(len(df)), "n_train": len(train),
                                     "n_val": len(val), "n_test": len(test),
                                     "fill_values": fitted["fills"],
                                     "indicators": fitted["indicators"],
                                     "removed": removed,
                                     "fill_source": "training partition"},
                            actor=actor)
    return {"ok": True, "n_train": len(train), "n_val": len(val),
            "n_test": len(test), "method": method, "smote_hint": smote_hint,
            "missing_pct": missing_pct, "fill_values": fitted["fills"],
            "indicators": fitted["indicators"], "cohort": cohort_info}


# ===========================================================================
# training
# ===========================================================================
THRESHOLD_METHODS = ("youden", "sensitivity", "specificity", "prevalence", "fixed")


def outcome_imputed(meta, outcome):
    """A message when confirm filled missing values of this outcome column
    (an imputed outcome is not an observed one), else None. A user-supplied
    split never went through confirm, so it is not checked."""
    if meta.get("custom_split"):
        return None
    filled = (outcome in (meta.get("fill_values") or {})
              or outcome in (meta.get("indicators") or {}))
    pct = meta.get("missing_pct")
    had_missing = pct is None or (pct or {}).get(outcome, 0) > 0
    if not (filled and had_missing):
        return None
    return (f"The outcome {outcome} had missing values that were filled in at confirm, "
            f"so some outcomes would be made up rather than observed. Set the "
            f"missing-data choice for {outcome} to \"Include as is\" (rows with a missing "
            f"outcome are then left out of training) and confirm again.")


def make_train_config(sid, body):
    """Check a training request (the /api/train JSON) and store it as the
    session's train_config. Returns the stored config."""
    meta = store.load_meta(sid)

    outcome = body.get("outcome")
    train_cols = list(pd.read_csv(store.session_path(sid, "train.csv"), nrows=0).columns)
    if outcome not in train_cols:
        raise WorkflowError(f"Outcome column {outcome!r} is not in the training data.")
    # read teh whole outcome column, not a head sample: task detection counts
    # distinct values, and a few hundred rows can show <=10 for a continuous
    # outcome (e.g. length of stay) or miss a rare class completely.
    task = ml.determine_task(pd.read_csv(store.session_path(sid, "train.csv"),
                                         usecols=[outcome])[outcome])
    unknown = [m for m in body.get("models", []) if m not in ml.model_catalogue(task)]
    if unknown:
        raise WorkflowError(f"Unknown model(s) for a {task} outcome: {unknown}")
    guard = outcome_imputed(meta, outcome)
    if guard:
        raise WorkflowError(guard)
    try:
        cv_folds = int(body["cv_folds"]) if body.get("cv_folds") else None
        threshold = float(body.get("threshold", 0.5))
    except (TypeError, ValueError):
        raise WorkflowError("cv_folds must be a whole number and threshold a number.")
    if cv_folds is not None and cv_folds < 2:
        raise WorkflowError("cv_folds must be at least 2.")
    thr_method, thr_target, recalibrate = None, None, False
    if task == "binary":
        thr_method = str(body.get("threshold_method") or "youden").strip().lower()
        if thr_method not in THRESHOLD_METHODS:
            raise WorkflowError(f"Unknown threshold method {thr_method!r}. "
                                f"Use one of {list(THRESHOLD_METHODS)}.")
        try:
            thr_target = num_or_none(body.get("threshold_target"), "The threshold target")
        except ValueError as e:
            raise WorkflowError(str(e))
        if thr_method == "fixed" and thr_target is None and "threshold" in body:
            thr_target = threshold          # older clients send the fixed value as threshold
        if thr_method in ("fixed", "sensitivity", "specificity") and thr_target is None:
            raise WorkflowError(f"The {thr_method} threshold method needs a target "
                                "value (threshold_target).")
        if thr_method == "fixed" and not 0 < thr_target < 1:
            raise WorkflowError("A fixed threshold must be between 0 and 1.")
        if thr_method in ("sensitivity", "specificity") and not 0 < thr_target <= 1:
            raise WorkflowError(f"A {thr_method} target must be above 0 and at most 1.")
        if thr_method not in ("fixed", "sensitivity", "specificity"):
            thr_target = None
        if thr_method == "fixed":
            threshold = thr_target
        recalibrate = bool(body.get("recalibrate", False))

    cfg = {
        "outcome": outcome,
        "task": task,
        "exclude": body.get("exclude", []),
        "confounders": body.get("confounders", []),
        "models": body.get("models", []),
        "grids": body.get("grids", {}),         # {model: {param: [..]}}  (optional overrides)
        "scoring": body.get("scoring", "roc"),
        "grid_search": bool(body.get("grid_search", True)),
        "smote": bool(body.get("smote", meta.get("smote_pref", False))),
        "threshold": threshold,
        # binary only: how the threshold is picked on the validation set,
        # and whether predictions are logistically recalibrated there
        "threshold_method": thr_method,
        "threshold_target": thr_target,
        "recalibrate": recalibrate,
        # k-fold cv on the training set for grid search, instead of the
        # single validation set split, helps on small datasets. none keeps
        # the default (validation set only).
        "cv_folds": cv_folds,
    }
    meta["train_config"] = cfg
    store.save_meta(sid, meta)
    return cfg


def train_events(sid, actor=None):
    """Train the session's configured models. Checks run now (WorkflowError);
    the returned generator then yields one event dict per step: start,
    progress, model_done or model_error for each model, then complete."""
    meta = store.load_meta(sid)
    cfg = meta.get("train_config")
    if not cfg:
        raise WorkflowError("No training configuration. Call /api/train first.")

    df_train = pd.read_csv(store.session_path(sid, "train.csv"))
    df_val = pd.read_csv(store.session_path(sid, "val.csv"))

    outcome = cfg["outcome"]
    task = cfg["task"]
    confounders = list(cfg.get("confounders", []))
    # confounders are forced in, so they can't also be excluded
    exclude = [c for c in cfg["exclude"] if c not in confounders]
    # date columns should never be features
    feats = feature_cols(meta, df_train, outcome, exclude)
    confounders = [c for c in confounders if c in feats]
    coltypes = meta.get("coltypes", {})
    # saved with each model so external data and single rows get the same
    # training-fitted fills and indicators. not for a user-supplied split,
    # whose files never went through the confirm-step handling.
    missing_handling = None
    if meta.get("missing") and not meta.get("custom_split"):
        missing_handling = {"decisions": meta["missing"],
                            "fills": meta.get("fill_values", {}),
                            "indicators": meta.get("indicators", {})}

    def generate():
        models = cfg["models"]
        yield {"event": "start", "n_models": len(models), "task": task,
               "features": len(feats), "outcome": outcome}
        results = []
        for i, name in enumerate(models):
            yield {"event": "progress", "model": name, "index": i,
                   "total": len(models),
                   "pct": round(100 * i / max(len(models), 1)),
                   "message": f"Training {name}…"}
            try:
                grid = cfg["grids"].get(name)
                pipe, info = ml.train_one_model(
                    name, df_train, df_val, outcome, feats, task,
                    param_grid=grid, scoring=cfg["scoring"],
                    use_smote=cfg["smote"], do_grid_search=cfg["grid_search"],
                    coltypes=coltypes, cv_folds=cfg["cv_folds"])
                classes = info.get("classes")

                # binary: optional recalibration, then the threshold, both
                # fitted on the validation rows that have an outcome
                threshold = cfg["threshold"]
                thr_method = thr_target = recal = None
                notes = []
                if task == "binary":
                    thr_method = cfg.get("threshold_method") or "fixed"
                    thr_target = cfg.get("threshold_target")
                    y_va, _ = ml.encode_outcome(df_val[outcome], task, classes)
                    keep = ~pd.isna(y_va)
                    X_va = df_val[feats][keep]
                    y_va = np.asarray(y_va, dtype=float)[keep].astype(int)
                    if cfg.get("recalibrate"):
                        pipe = validation.recalibrate(pipe, X_va, y_va)
                        recal = {"a": pipe.a, "b": pipe.b}
                        notes.append("Predictions were recalibrated on the validation set, "
                                     "so the validation calibration shown here is optimistic "
                                     "(it was fitted on these patients). Judge calibration "
                                     "on the test set.")
                    if thr_method == "fixed":
                        threshold = thr_target if thr_target is not None else threshold
                    else:
                        choice = validation.choose_threshold(
                            y_va, ml.predict_scores(pipe, X_va, task), thr_method, thr_target)
                        threshold = choice["threshold"]
                        notes.append("The threshold was chosen on the validation set, so "
                                     "sensitivity and specificity there are optimistic. The "
                                     "test set gives honest values.")

                vmetrics, vcoords = ml.evaluate(pipe, df_val, outcome, feats,
                                                task, threshold=threshold,
                                                classes=classes)

                # adjusted odds ratios from an unpenalized glm on the training
                # rows, next to the reference logistic model
                odds = None
                if name == "LogisticRegression" and task == "binary":
                    try:
                        odds = ml.adjusted_odds_ratios(df_train, outcome, feats, coltypes)
                    except Exception as e:
                        notes.append(f"Adjusted odds ratios could not be computed: {e}")

                # feature importance -> csv + png
                imp = ml.feature_importance(pipe, df_val, outcome, feats, task,
                                            classes=classes)
                ts = store.timestamp()
                base = store.model_base_name(name, outcome, ts)
                thr_fields = {"threshold": threshold, "threshold_method": thr_method,
                              "threshold_target": thr_target, "recalibrated": recal is not None}
                if recal is not None:
                    thr_fields["recalibration"] = recal
                joblib.dump({"pipe": pipe, "feat_cols": feats, "outcome": outcome,
                             "task": task, "classes": classes,
                             "missing_handling": missing_handling, **thr_fields},
                            store.model_path(base))
                store_meta = {
                    "model": name, "outcome": outcome, "task": task,
                    "scoring": cfg["scoring"], "smote": info["smote"],
                    "best_params": info["best_params"], "classes": classes,
                    "features": feats, "confounders": confounders,
                    "val_metrics": vmetrics,
                    **thr_fields, "created": ts,
                    "session": sid,
                }
                if odds is not None:
                    store_meta["odds_ratios"] = odds
                with open(store.model_meta_path(base), "w") as fh:
                    json.dump(sanitize(store_meta), fh, indent=2, default=str)
                imp.to_csv(os.path.join(store.EXPORTS, f"{base}_importance.csv"), index=False)

                imp_png = plots.fig_to_png(plots.importance_plot(
                    imp["feature"], imp["importance"], f"{name}: feature importance"))

                results.append({"model": name, "metrics": vmetrics})
                outputs = {"saved_as": base, "metrics": vmetrics,
                           "n_train": info.get("n_train", int(len(df_train))), **thr_fields}
                if task == "binary":
                    # events = training rows in the positive (second) class
                    y_tr, _ = ml.encode_outcome(df_train[outcome], task, classes)
                    y_tr = np.asarray(y_tr, dtype=float)
                    outputs["events"] = int(np.sum(y_tr == 1))
                    if classes and len(classes) == 2:
                        outputs["positive_class"] = str(classes[1])
                try:
                    # candidate parameters, one-hot with a reference level dropped
                    outputs["n_parameters"] = ml.count_parameters(df_train, feats, coltypes)
                except Exception:
                    pass
                analysis_log.log_action(sid, "train_model",
                                        inputs={"model": name, "outcome": outcome,
                                                "task": task,
                                                "scoring": cfg["scoring"],
                                                "smote": info["smote"],
                                                "tuned": info["tuned"],
                                                "cv_folds": info["cv_folds"],
                                                "confounders": confounders},
                                        outputs=sanitize(outputs), actor=actor)
                if odds is not None:
                    analysis_log.log_action(sid, "adjusted_or",
                                            inputs={"outcome": outcome, "features": feats},
                                            outputs=sanitize({k: odds.get(k) for k in (
                                                "n", "events", "n_parameters", "epp")}),
                                            actor=actor)
                done = {"event": "model_done", "model": name,
                        "saved_as": base, "metrics": vmetrics,
                        "best_params": info["best_params"],
                        "coords": vcoords,
                        "importance": imp.head(20).to_dict(orient="records"),
                        "importance_png": imp_png,
                        **thr_fields, "notes": notes,
                        "pct": round(100 * (i + 1) / max(len(models), 1))}
                if odds is not None:
                    done["odds_ratios"] = odds
                yield done
            except Exception as e:
                yield {"event": "model_error", "model": name, "error": str(e)}
        yield {"event": "complete", "results": results}

    return generate()


# ===========================================================================
# testing
# ===========================================================================
def evaluate_models(sid, names, df, external=False, ext_info=None,
                    user_threshold=None, actor=None):
    """Metrics and plots for saved models on df: the internal test partition
    (external=False, the caller checks the lock first) or an uploaded CSV.
    Each model uses its saved threshold unless user_threshold is given.
    Returns (payload, evaluated_names). Logged when sid is set."""
    ext_info = ext_info or {}
    roc_series, pr_series, dca_series = [], [], []
    dca_base = None
    out = {"models": [], "task": None}
    evaluated = []
    for name in names:
        try:
            mdl = load_model(name)
        except Exception as e:
            out["models"].append({"name": name, "error": f"Could not load model: {e}"})
            continue
        pipe, feats = mdl["pipe"], mdl["feat_cols"]
        outcome, task = mdl["outcome"], mdl["task"]
        # external rows get the model's own training-fitted fills/indicators
        data = apply_model_missing(df, mdl) if external else df
        if outcome is None or outcome not in data.columns:
            out["models"].append({"name": name, "error": "Outcome column not found in data."})
            continue
        if feats is None:
            feats = [c for c in data.columns if c != outcome]
        absent = [c for c in feats if c not in data.columns]
        if absent:
            out["models"].append({"name": name, "error": f"Missing feature column(s): {absent[:5]}"})
            continue
        out["task"] = task
        classes = mdl.get("classes")
        if user_threshold is not None:
            threshold, thr_source, how = user_threshold, "user", "user"
        else:
            saved = mdl.get("threshold")
            threshold = 0.5 if saved is None else float(saved)
            # how the saved threshold was picked, for the methods text
            thr_source, how = "saved", mdl.get("threshold_method") or "fixed"
        try:
            metrics, coords = ml.evaluate(pipe, data, outcome, feats, task, threshold, classes)
        except Exception as e:
            out["models"].append({"name": name, "error": f"Could not evaluate: {e}"})
            continue
        evaluated.append(name)
        recalibrated = bool(mdl.get("recalibrated"))
        if sid:
            model_type, model_outcome = model_identity(name, mdl)
            if external:
                inputs = {"model": name, "source": "external", **ext_info}
            else:
                inputs = {"model": name, "source": "internal_test", "n": int(len(df))}
            inputs.update({"model_type": model_type, "outcome": model_outcome,
                           "task": task, "threshold": threshold})
            outputs = {"metrics": metrics, "threshold_method": how,
                       "threshold_source": thr_source, "recalibrated": recalibrated}
            if thr_source == "saved" and mdl.get("threshold_target") is not None:
                outputs["threshold_target"] = mdl["threshold_target"]
            if task == "binary":
                outputs["dca"] = True
            analysis_log.log_action(sid, "test_model", inputs=inputs,
                                    outputs=sanitize(outputs), actor=actor)
        entry = {"name": name, "metrics": metrics, "coords": coords,
                 "threshold": threshold, "threshold_method": thr_source,
                 "recalibrated": recalibrated}
        if task in ("binary", "continuous"):
            corr = ml.feature_outcome_correlations(data, outcome, feats, task, classes)
            entry["correlations"] = corr.head(20).to_dict(orient="records")
        if task == "binary":
            roc_series.append({"name": name, **coords["roc"]})
            pr_series.append({"name": name, **coords["pr"]})
            entry["confusion_png"] = plots.fig_to_png(
                plots.confusion_plot(coords["confusion"], title=f"{name}: confusion"))
            entry["calibration_png"] = plots.fig_to_png(flexible_calibration_fig(
                coords, name=name, title=f"{name}: calibration"))
            entry["calibration_stats"] = coords["calibration_stats"]
            dca = coords["dca"]
            if dca_base is None:
                dca_base = {"thresholds": dca["threshold"], "treat_all": dca["treat_all"]}
            dca_series.append({"name": name, "net_benefit": dca["net_benefit"]})
        elif task == "continuous":
            entry["residuals_png"] = plots.fig_to_png(plots.residual_plot(
                coords["residuals"]["pred"], coords["residuals"]["resid"],
                title=f"{name}: residuals"))
            entry["pred_vs_actual_png"] = plots.fig_to_png(plots.pred_vs_actual_plot(
                coords["pred_vs_actual"]["actual"], coords["pred_vs_actual"]["pred"],
                title=f"{name}: predicted vs actual"))
        elif task == "multiclass" and coords.get("roc"):
            entry["roc_png"] = plots.fig_to_png(plots.roc_overlay(
                coords["roc"], title=f"{name}: ROC (one-vs-rest)"))
            entry["pr_png"] = plots.fig_to_png(plots.pr_overlay(
                coords["pr"], title=f"{name}: PR (one-vs-rest)"))
        out["models"].append(entry)

    if roc_series:
        out["roc_png"] = plots.fig_to_png(plots.roc_overlay(roc_series))
        out["pr_png"] = plots.fig_to_png(plots.pr_overlay(pr_series))
    if dca_series:
        # every model is on the same 0.01 to 0.99 grid; treat all comes from
        # the first model's data (the same rows unless outcomes differ)
        out["dca"] = {**dca_base, "models": dca_series}
        out["dca_png"] = plots.fig_to_png(plots.dca_plot(
            dca_series, dca_base["treat_all"], dca_base["thresholds"]))
    out["source"] = "external" if external else "internal_test"
    return out, evaluated
