"""plan.py
Analysis plans: the one thing an AI assistant writes. A plan says what to
predict, from which columns, for which patients, with which models, and
which questions the user still has to answer. ClinTAB-ML checks every plan
against fixed rules, the user picks an answer to each open question on the
page, and the result is locked with a fingerprint (sha256). After that an
assistant can only run the locked plan; it can't change it.

  TIMING / TIMING_LABELS   when a column's value becomes known
  normalize()              fill defaults, tidy types
  check()                  the rules: errors block a plan, warnings are shown,
                           and some add open questions of their own
  apply_choices()          the user's picks, applied as fixed edits
  propose() / approve() / get() / list_plans() / mark()
                           storage in the session folder (plans.json)

A decision option carries its edits with it, so the page applies the user's
pick in code; the assistant never re-reads or reinterprets the choice.

Pure Python + pandas, no Flask.
"""
import copy
import hashlib
import json
import os
import re
import threading
import time
import uuid

import numpy as np
import pandas as pd

from clintab import analysis_log
from clintab import cohort as cohort_mod
from clintab import dictionary as dictionary_mod
from clintab import ml
from clintab import samplesize
from clintab import stats
from clintab import store

# when a column's value becomes known, in time order. a predictor known after
# the prediction time can't be used: the model would need the future.
TIMING = ("baseline", "pre_procedure", "intra_procedure", "post_procedure",
          "discharge", "follow_up")
TIMING_LABELS = {
    "baseline": "at baseline (admission or registration)",
    "pre_procedure": "before the procedure",
    "intra_procedure": "during the procedure",
    "post_procedure": "after the procedure",
    "discharge": "at discharge",
    "follow_up": "during follow-up",
}

SPLIT_METHODS = ("stratified", "random")
THRESHOLD_METHODS = ("youden", "sensitivity", "specificity", "prevalence", "fixed")
SCORING = {"classification": ("roc", "auprc", "f1", "f2", "recall", "precision",
                              "accuracy", "balanced_accuracy"),
           "continuous": ("r2", "mae", "rmse")}
# missing-data choices a plan may make for a predictor ("remove" drops the
# column, so it can't go with using it; "zero" is for counts only and is
# left to the manual screens)
PREDICTOR_MISSING = ("impute", "impute_indicator", "include")
EDIT_OPS = ("keep", "drop_predictor", "add_predictor", "set_missing", "set_models",
            "set_cohort_filters", "add_cohort_filters", "set_split_method",
            "set_threshold_method", "set_prediction_time")

# decisions the checks add themselves (check_cohort_<column>,
# check_timing_<column>) start with this; they don't count toward MAX_DECISIONS
CHECK_PREFIX = "check_"
MAX_DECISIONS = 6
MAX_OPTIONS = 4
MIN_EVENTS = 10                 # fewer events than this can't support a model at all
HIGH_MISSING_NOTE = 30.0        # % missing that earns a note about informative missingness
MAX_MISSING_PREDICTOR = 50.0    # above this a predictor needs an explicit choice
LEAK_AUROC = 0.80               # one column predicting this well on its own is suspicious
DEFAULT_CSTAT = 0.75            # Riley sample size assumption when the plan gives none
MAX_COHORT_LEVELS = 50          # a column with more distinct values isn't matched to the question

# cohort check: values too short or too common to mean anything when the
# question happens to contain them
_COMMON_VALUES = {"yes", "no", "true", "false", "none", "other", "unknown", "missing",
                  "nan", "null", "n/a", "all", "any", "not", "and"}
# timing check: a predictor's reason that says the assistant guessed what the
# column means or when it is known. "confirm" only counts when it asks for a
# confirmation ("please confirm", "should be confirmed", "need confirming"),
# so "confirmed diagnosis" doesn't count.
_UNSURE = re.compile(
    r"\bassum|\bnot sure\b|\bunsure\b|\bunclear\b|\buncertain|\bpresumabl|"
    r"\bif (?:this|it) (?:means|refers)\b|\b(?:likely|probably|may|might) (?:means?|refers?)\b|"
    r"\b(?:please|needs?|need to|should be|must be|to be|worth) (?:confirm|verif|check)|"
    r"\bconfirm whether\b|\bunconfirmed\b", re.I)
# name hint: a column name that sounds like something recorded after surgery
# or during follow-up, unless it also says it is about the past
_LATER_NAME = re.compile(r"(?:revis|follow_?up|post_?op|discharg|readmi|death|died|mortal|"
                         r"surviv)[a-z0-9]*|length_of_stay|(?:^|_)los(?:_|$)")
_EARLIER_NAME = re.compile(r"(?:^|_)(?:prior|previous|prev|history|hx|baseline|preop|pre_op)(?:_|$)")
# cohort check on the user's request: words that, earlier in the same clause,
# mean a value is named to be left out
_EXCLUDED_BEFORE = re.compile(r"\b(?:exclud\w*|except|not|without|other than|apart from|besides|"
                              r"rather than)\b[^.;:!?]*$", re.I)

_LOCK = threading.Lock()


class PlanError(ValueError):
    """A plan or a choice that can't be used. errors: list of plain messages."""

    def __init__(self, errors):
        self.errors = list(errors) if isinstance(errors, (list, tuple)) else [str(errors)]
        super().__init__("; ".join(self.errors))


# ---------------------------------------------------------------------------
# normalize
# ---------------------------------------------------------------------------
def _str(v):
    return "" if v is None else str(v).strip()


def _num(v, default=None):
    try:
        out = float(v)
    except (TypeError, ValueError):
        return default
    return out if np.isfinite(out) else default


def normalize(raw):
    """A plan dict with every field present and tidy types. Unknown values
    are kept as given so check() can name them."""
    if not isinstance(raw, dict):
        raise PlanError(["The plan must be a JSON object."])
    p = {}
    p["title"] = _str(raw.get("title")) or "Prediction model"
    p["question"] = _str(raw.get("question"))
    p["outcome"] = _str(raw.get("outcome"))
    p["prediction_time"] = _str(raw.get("prediction_time"))
    preds = []
    for item in raw.get("predictors") or []:
        if isinstance(item, str):
            item = {"column": item}
        if not isinstance(item, dict):
            continue
        preds.append({"column": _str(item.get("column")),
                      "available_at": _str(item.get("available_at")),
                      "reason": _str(item.get("reason"))})
    p["predictors"] = preds
    # with a data dictionary, predictors can also be picked by group
    groups = raw.get("predictor_groups") or []
    groups = groups if isinstance(groups, list) else [groups]
    p["predictor_groups"] = [_str(g) for g in groups if _str(g)]
    filters = raw.get("cohort_filters") or []
    p["cohort_filters"] = filters if isinstance(filters, list) else [filters]
    missing = raw.get("missing") or {}
    p["missing"] = ({_str(k): _str(v) for k, v in missing.items()}
                    if isinstance(missing, dict) else missing)
    split = raw.get("split") or {}
    ratios = split.get("ratios") or [0.70, 0.15, 0.15]
    p["split"] = {"method": _str(split.get("method")) or "stratified",
                  "ratios": [_num(r, 0.0) for r in ratios] if isinstance(ratios, list) else ratios,
                  "seed": int(_num(split.get("seed"), 42))}
    models = raw.get("models") or []
    p["models"] = [_str(m) for m in models] if isinstance(models, list) else [_str(models)]
    p["scoring"] = _str(raw.get("scoring"))
    p["threshold_method"] = _str(raw.get("threshold_method")) or "youden"
    p["threshold_target"] = _num(raw.get("threshold_target"))
    sc = raw.get("success_criteria") or {}
    slope = sc.get("calibration_slope") if isinstance(sc, dict) else None
    p["success_criteria"] = {
        "min_auroc": _num(sc.get("min_auroc")) if isinstance(sc, dict) else None,
        "calibration_slope": ([_num(slope[0]), _num(slope[1])]
                              if isinstance(slope, (list, tuple)) and len(slope) == 2 else None),
    }
    p["rationale"] = _str(raw.get("rationale"))
    p["decisions"] = [_decision(d, i) for i, d in enumerate(raw.get("decisions") or [])
                      if isinstance(d, dict)]
    return p


def _first(d, *keys):
    """The first of d's keys with a non-empty text value."""
    return next((_str(d.get(k)) for k in keys if _str(d.get(k))), "")


def _decision(d, i):
    """One decision, tidied. Local models name the fields differently
    (agent study: "label" for the question, "recommendation" for
    recommended, options without ids recommended by their label), so the
    common synonyms are read and missing ids are numbered. Nothing about
    the analysis is guessed: an option's edits are taken only from "edits",
    and a recommended answer that matches no option is kept as given for
    check() to refuse."""
    options = []
    for j, o in enumerate(d.get("options") or []):
        if not isinstance(o, dict):
            continue
        edits = o.get("edits")
        edits = [] if edits is None else edits if isinstance(edits, list) else [edits]
        oid = _first(o, "id", "key", "value", "name")
        options.append({"id": oid or f"option_{j + 1}",
                        "label": _first(o, "label", "text", "description", "title", "name") or oid,
                        "edits": edits})
    rec = _first(d, "recommended", "recommendation", "default")
    ids = [o["id"] for o in options]
    if rec and rec not in ids:
        # the label (or the id in another case) of exactly one option
        same = [o["id"] for o in options
                if rec.casefold() in (o["label"].strip().casefold(), o["id"].casefold())]
        if len(same) == 1:
            rec = same[0]
    return {"id": _first(d, "id", "name", "key") or f"decision_{i + 1}",
            "question": _first(d, "question", "label", "title", "text", "prompt"),
            "why": _str(d.get("why")), "recommended": rec, "options": options}


# ---------------------------------------------------------------------------
# column screening and cohort lines (shared with agent_tools)
# ---------------------------------------------------------------------------
def _rank_auroc(x, y):
    """AUROC of one numeric column for a 0/1 outcome, folded so 0.3 and 0.7
    count the same (a column can predict either way)."""
    pos, neg = x[y == 1], x[y == 0]
    if len(pos) < 5 or len(neg) < 5:
        return None
    ranks = pd.Series(np.concatenate([pos, neg])).rank().to_numpy()
    auc = (ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
    return float(max(auc, 1 - auc))


def column_signal(df, outcome, columns, min_level=20):
    """How well each column predicts the outcome on its own, to spot columns
    that give the outcome away. Binary outcome: folded AUROC (categories are
    scored by their outcome rate; levels under min_level rows are pooled).
    Continuous outcome: absolute Spearman correlation. Also the outcome rate
    with and without a missing value, when a column has some.
    Returns a list of dicts, strongest first."""
    task = ml.determine_task(df[outcome])
    y_all = None
    if task == "binary":
        y_all, classes = ml.encode_outcome(df[outcome], "binary")
        y_all = np.asarray(y_all, dtype=float)
    out = []
    for c in columns:
        if c == outcome or c not in df.columns:
            continue
        s = df[c]
        row = {"column": c, "measure": "AUROC" if task == "binary" else "abs Spearman"}
        has_y = ~np.isnan(y_all) if y_all is not None else df[outcome].notna().to_numpy()
        miss = s.isna().to_numpy()
        keep = has_y & ~miss
        if task == "binary":
            y = y_all[keep].astype(int)
            x = s[keep]
            if pd.api.types.is_numeric_dtype(x):
                xv = pd.to_numeric(x, errors="coerce").to_numpy(dtype=float)
            else:
                lab = x.astype(str)
                counts = lab.value_counts()
                lab = lab.where(lab.map(counts) >= min_level, "__other__")
                rate = pd.Series(y, index=lab.index).groupby(lab).mean()
                xv = lab.map(rate).to_numpy(dtype=float)
            row["value"] = _rank_auroc(xv, y) if len(np.unique(y)) == 2 else None
            if miss.any() and (~miss).any():
                y_m, y_p = y_all[has_y & miss], y_all[has_y & ~miss]
                if len(y_m) >= 20 and len(y_p) >= 20:
                    row["outcome_rate_when_missing"] = round(float(np.mean(y_m)), 4)
                    row["outcome_rate_when_present"] = round(float(np.mean(y_p)), 4)
        else:
            yv = pd.to_numeric(df[outcome], errors="coerce")
            xv = s if pd.api.types.is_numeric_dtype(s) else s.astype("category").cat.codes.where(~s.isna())
            rho = pd.Series(xv[keep]).corr(yv[keep], method="spearman") if keep.sum() >= 10 else None
            row["value"] = None if rho is None or not np.isfinite(rho) else abs(float(rho))
        if row["value"] is not None:
            row["value"] = round(row["value"], 3)
        row["pct_missing"] = round(100.0 * miss.mean(), 1)
        out.append(row)
    out.sort(key=lambda r: -1 if r["value"] is None else r["value"], reverse=True)
    return out


def cohort_lines(flow, n_start):
    """The cohort flow as text (cohort.summarize_flow) without the example
    cells a step's note can quote: a cell that isn't a number can be a name
    or an identifier, and these lines go to the assistant."""
    return cohort_mod.summarize_flow(
        [dict(s, non_numeric_examples=[], top_coded_examples=[]) for s in flow], n_start)


# ---------------------------------------------------------------------------
# check
# ---------------------------------------------------------------------------
def _coltypes(df):
    return {c["name"]: c["type"] for c in stats.detect_column_types(df)}


def _label(t):
    return TIMING_LABELS.get(t, t)


def _value_text(v):
    """A cell as the text a question would write: 27130.0 -> '27130'."""
    if isinstance(v, (float, np.floating)) and np.isfinite(v) and float(v).is_integer():
        return str(int(v))
    return str(v).strip()


def _filter_columns(filters):
    """Every column a list of cohort filters names."""
    out = set()
    for f in filters or []:
        if isinstance(f, dict):
            if f.get("column"):
                out.add(str(f["column"]))
            cols = f.get("columns")
            out.update(str(c) for c in ([cols] if isinstance(cols, str) else cols or []))
    return out


def _recommends(p, ops, test):
    """True if a decision the plan already has recommends an edit for this:
    an edit whose op is in ops and for which test(edit) is true, in the
    option the decision recommends. An assistant's own question about a
    column doesn't stand in for a check's question when it recommends the
    risky answer (agent study: "Use nurse_call_readmitted? Yes" as the
    recommended option, approved as is)."""
    for d in p["decisions"]:
        rec = next((o for o in d["options"] if o["id"] == d["recommended"]), None)
        if rec and any(isinstance(e, dict) and e.get("op") in ops and test(e)
                       for e in rec["edits"]):
            return True
    return False


def _new_id(base, ids):
    out, i = base, 2
    while out in ids:
        out, i = f"{base}_{i}", i + 1
    ids.add(out)
    return out


def _or_list(vals):
    return vals[0] if len(vals) == 1 else ", ".join(vals[:-1]) + " or " + vals[-1]


def _short(text, n=200):
    return text if len(text) <= n else text[:n].rstrip() + "..."


def _named_in(v, text, guard=False):
    """True if text names value v as a whole word. guard: not when the words
    just before it, in the same clause, exclude it ("excluding revisions
    (27134)", "other than 27447")."""
    for m in re.finditer(r"(?<![A-Za-z0-9])" + re.escape(v) + r"(?![A-Za-z0-9])", text, re.I):
        if not guard or not _EXCLUDED_BEFORE.search(text[max(0, m.start() - 50):m.start()]):
            return True
    return False


def _cohort_mentions(p, dfc, types, request=""):
    """Check A. Columns whose values the plan's title or question, or the
    user's own request, names while the cohort still keeps patients with
    other values of that column. The request counts because an assistant
    can drop the codes when it rewrites the question ("hip or knee
    replacement" for "CPT 27130 or 27447"; agent study, qwen3:14b).
    Returns [(column, [mentioned values], cohort filter that keeps them or None)]."""
    text = f"{p['title']} {p['question']}"
    request = str(request or "")
    out = []
    for c in dfc.columns:
        if c == p["outcome"] or types.get(c) not in ("categorical", "binary"):
            continue
        levels = dfc[c].dropna().map(_value_text)
        uniq = list(dict.fromkeys(levels))
        if not uniq or len(uniq) > MAX_COHORT_LEVELS:
            continue
        named = [v for v in uniq
                 if len(v) >= 3 and v.lower() not in _COMMON_VALUES
                 and (_named_in(v, text) or _named_in(v, request, guard=True))]
        if not named or len(named) == len(uniq):
            continue            # nothing named, or the cohort holds only named values
        # the filter that keeps the named values, used only if it keeps exactly
        # the rows a person would expect
        filt = {"column": c, "op": "in", "values": named,
                "label": f"{c} {_or_list(named)} (named in the question)"}
        try:
            kept, _ = cohort_mod.apply_filters(dfc, [filt])
            want = dfc.index[dfc[c].notna() & dfc[c].map(_value_text).isin(named)]
            if not kept.index.equals(want):
                filt = None
        except (cohort_mod.CohortFilterError, TypeError, ValueError, KeyError):
            filt = None
        out.append((c, named, filt))
    return out


def _leave_out(did, c, question, why):
    """A check's question about one predictor: keep it or leave it out, with
    leaving it out recommended, so a plan approved without reading the
    question doesn't use the column."""
    return {"id": did, "question": question, "why": why, "recommended": "leave_out",
            "options": [
                {"id": "keep", "label": f"Keep {c}", "edits": [{"op": "keep"}]},
                {"id": "leave_out", "label": f"Leave {c} out",
                 "edits": [{"op": "drop_predictor", "column": c}]}]}


def _later_time(token):
    """The earliest time a value whose name has this token (from _LATER_NAME)
    is usually recorded."""
    if token.startswith(("post", "death", "died", "mortal", "surviv")):
        return "post_procedure"
    if token.startswith(("discharg", "length_of_stay", "los")):
        return "discharge"
    return "follow_up"          # revision, follow-up, readmission


def _auto_checks(p, dfc, types, items, leaks=(), request="", dictionary=None):
    """Checks A and B, the near-perfect predictors and the name hint:
    (warnings, decisions). With a data dictionary, B is replaced: a column
    the dictionary lists has a known timing, and one it doesn't list gets a
    question that recommends leaving it out. The decisions are added to the plan when it is
    proposed (propose), never to a final plan. Each predictor gets at most
    one question; a question the plan already has stands in for a check's
    only if its recommended option already does what the check would."""
    warnings, decisions = [], []
    ids = {d["id"] for d in p["decisions"]}
    pt_label = _label(p["prediction_time"])
    pt = TIMING.index(p["prediction_time"]) if p["prediction_time"] in TIMING else None
    asked = set()

    def dropped(c):
        return c in asked or _recommends(p, ("drop_predictor",),
                                         lambda e: _str(e.get("column")) == c)

    # A. the question names a value but the cohort keeps other values too
    for c, named, filt in _cohort_mentions(p, dfc, types, request):
        vals = _or_list(named)
        warnings.append(f"The question mentions {vals}, {'a value' if len(named) == 1 else 'values'} "
                        f"of {c}, but the cohort also keeps patients with other {c} values"
                        + ("" if c in _filter_columns(p["cohort_filters"])
                           else f", because no cohort filter uses {c}") + ".")
        if filt is None or _recommends(p, ("set_cohort_filters", "add_cohort_filters"),
                                       lambda e: c in _filter_columns(e.get("filters"))):
            continue
        decisions.append({
            "id": _new_id(f"{CHECK_PREFIX}cohort_{c}", ids),
            "question": f"The question names {vals} ({c}), but the cohort includes other {c} "
                        "values too. Keep only the patients the question names?",
            "why": "Added by ClinTAB-ML's checks. Without a filter, patients with other values "
                   f"of {c} are part of training and testing.",
            "recommended": "filter",
            "options": [
                {"id": "filter", "label": f"Keep only patients whose {c} is {vals}",
                 "edits": [{"op": "add_cohort_filters", "filters": [filt]}]},
                {"id": "everyone", "label": f"Keep every {c} value", "edits": [{"op": "keep"}]}]})

    # a predictor that gives the outcome away on its own
    for c, value in leaks:
        warnings.append(f"{c} predicts {p['outcome']} almost perfectly on its own (AUROC {value}). "
                        "Check it isn't recorded after, or because of, the outcome.")
        if not dropped(c):
            decisions.append(_leave_out(
                _new_id(f"{CHECK_PREFIX}leak_{c}", ids), c,
                f"Use {c}? On its own it predicts {p['outcome']} almost perfectly (AUROC {value}). "
                "A column like this is usually recorded after, or because of, the outcome.",
                "Added by ClinTAB-ML's checks. Keep it only if you know it is recorded before the "
                f"prediction is made ({pt_label}) and isn't part of how {p['outcome']} is decided."))
        asked.add(c)

    # B. a reason that says the assistant guessed the column's meaning or timing,
    # and the name hint, for predictors the timing rule let through
    for item in items:
        c, at, reason = item["column"], item["available_at"], item["reason"]
        if at not in TIMING:
            continue
        if dictionary is not None:
            if c not in dictionary:
                warnings.append(f"{c} isn't in the data dictionary, so ClinTAB-ML doesn't know "
                                f"when it is recorded; the plan says {_label(at)}.")
                if not dropped(c):
                    decisions.append(_leave_out(
                        _new_id(f"{CHECK_PREFIX}unlisted_{c}", ids), c,
                        f"Use {c}? It isn't in the data dictionary, so ClinTAB-ML doesn't know "
                        f"when it is recorded. The plan says it is known {_label(at)}.",
                        "Added by ClinTAB-ML's checks. Keep it only if you know its value is "
                        f"already recorded when the prediction is made ({pt_label})."))
                asked.add(c)
            continue
        if reason and _UNSURE.search(reason):
            quote = _short(reason)
            warnings.append(f"The reason given for {c} sounds unsure of what it means or when it "
                            f"is known: \"{quote}\" ClinTAB-ML can't check a timing it is told. "
                            f"The prediction is made {pt_label}; if {c} is only recorded later, "
                            "the model would be using information from the future.")
            if not dropped(c):
                decisions.append(_leave_out(
                    _new_id(f"{CHECK_PREFIX}timing_{c}", ids), c,
                    f"Use {c}? The plan says it is known {_label(at)}, but its reason "
                    f"isn't sure: \"{quote}\"",
                    "Added by ClinTAB-ML's checks. Keep it only if you know its value is "
                    f"already recorded when the prediction is made ({pt_label})."))
            asked.add(c)
        name = re.sub(r"[^a-z0-9]+", "_", c.lower())
        m = _LATER_NAME.search(name)
        if m and not _EARLIER_NAME.search(name):
            token = m.group(0).strip("_")
            warnings.append(f"{c} sounds like something recorded after surgery or during follow-up "
                            f"(its name has \"{token}\"), but the plan says it is "
                            f"known {_label(at)}. Check when it is recorded.")
            later = _later_time(token)
            if pt is not None and pt < TIMING.index(later) and not dropped(c):
                decisions.append(_leave_out(
                    _new_id(f"{CHECK_PREFIX}timing_{c}", ids), c,
                    f"Use {c}? Its name (\"{token}\") sounds like something recorded "
                    f"{_label(later)}, but the plan says it is known {_label(at)}.",
                    "Added by ClinTAB-ML's checks. ClinTAB-ML can't check a timing it is told. "
                    f"Keep it only if you know its value is already recorded when the prediction "
                    f"is made ({pt_label})."))
            asked.add(c)
    return warnings, decisions


def check(p, df, request="", dictionary=None):
    """Check a normalized plan against the raw data. request: the user's own
    words to the assistant, if any (the cohort check reads them).
    dictionary: the session's data dictionary (dictionary.load), if any; its
    phase for a column replaces the plan's available_at. Returns
    {"errors": [...], "warnings": [...], "facts": {...}, "decisions": [...]};
    a plan with errors can't be proposed or approved. "decisions" are open
    questions the checks add (a cohort that keeps more than the question
    names, a predictor whose timing the assistant wasn't sure of); propose()
    adds them to the plan, approve() ignores them on the final plan."""
    errors, warnings, facts, added = [], [], {}, []
    if not p["outcome"]:
        errors.append("The plan needs an outcome column.")
    if p["prediction_time"] not in TIMING:
        errors.append(f"prediction_time must be one of {list(TIMING)}, "
                      f"not {p['prediction_time']!r}.")
    if not p["predictors"]:
        errors.append("The plan needs at least one predictor.")
    if not p["models"]:
        errors.append("The plan needs at least one model.")

    # cohort first: everything else describes the study cohort
    dfc = df
    if p["cohort_filters"]:
        try:
            dfc, flow = cohort_mod.apply_filters(df, p["cohort_filters"])
        except cohort_mod.CohortFilterError as e:
            errors.extend(f"Cohort filter: {m}" for m in e.problems)
            dfc = None
        except (TypeError, ValueError, KeyError) as e:
            errors.append(f"Cohort filter: {e}")
            dfc = None
        if dfc is not None:
            facts["cohort_lines"] = cohort_lines(flow, len(df))
            if len(dfc) == 0:
                errors.append("No patients are left after the cohort filters.")
                dfc = None
    if dfc is None:
        return {"errors": errors, "warnings": warnings, "facts": facts, "decisions": added}
    facts["n_patients"] = int(len(dfc))

    outcome = p["outcome"]
    if outcome and outcome not in dfc.columns:
        errors.append(f"The outcome {outcome!r} is not a column in the data.")
        return {"errors": errors, "warnings": warnings, "facts": facts, "decisions": added}
    if not outcome:
        return {"errors": errors, "warnings": warnings, "facts": facts, "decisions": added}

    types = _coltypes(dfc)
    if types.get(outcome) == "date":
        errors.append(f"The outcome {outcome!r} is a date column.")
    task = ml.determine_task(dfc[outcome])
    facts["task"] = task
    n_outcome = int(dfc[outcome].notna().sum())
    if n_outcome < len(dfc):
        warnings.append(f"{len(dfc) - n_outcome} patients have no value for {outcome}; "
                        "they are left out of training and testing.")
    if n_outcome < MIN_EVENTS:
        errors.append(f"Fewer than {MIN_EVENTS} patients have an observed value of {outcome}. "
                      f"At least {MIN_EVENTS} are needed to fit any model.")
    events = None
    if task == "binary":
        y, classes = ml.encode_outcome(dfc[outcome], "binary")
        y = np.asarray(y, dtype=float)
        events = int(np.nansum(y == 1))
        rare = len(classes) != 2 or events < 5 or (n_outcome - events) < 5
        facts.update({"positive_class": None if rare else str(classes[1]),
                      "events": None if rare else events,
                      "prevalence": None if rare else round(events / max(n_outcome, 1), 4)})
        if len(classes) != 2:
            errors.append(f"{outcome} needs two outcome values in the cohort.")
        elif events < MIN_EVENTS:
            # neither the value nor the count: a value seen in this few rows can
            # point to a patient, and the message goes to the assistant
            errors.append(f"Fewer than {MIN_EVENTS} patients have the event value of {outcome}. "
                          f"At least {MIN_EVENTS} are needed to fit any model.")
        elif (n_outcome - events) < MIN_EVENTS:
            errors.append(f"Fewer than {MIN_EVENTS} patients have the non-event value of "
                          f"{outcome}. At least {MIN_EVENTS} are needed to fit any model.")
    elif task == "multiclass":
        vc = dfc[outcome].dropna().astype(str).value_counts()
        if len(vc) < 2:
            errors.append(f"{outcome} needs at least two outcome values in the cohort.")
        elif int((vc >= 5).sum()) < 2:
            errors.append(f"{outcome} needs at least two outcome classes with 5 or more "
                          "patients to fit a model.")

    # predictors -------------------------------------------------------------
    seen, cols, timed = set(), [], []
    pt = TIMING.index(p["prediction_time"]) if p["prediction_time"] in TIMING else None
    for item in p["predictors"]:
        c = item["column"]
        if not c:
            errors.append("A predictor has no column name.")
            continue
        if c in seen:
            errors.append(f"{c} is listed twice as a predictor.")
            continue
        seen.add(c)
        if c not in dfc.columns:
            errors.append(f"Predictor {c!r} is not a column in the data.")
            continue
        if c == outcome:
            errors.append(f"{c} is the outcome, so it can't also be a predictor.")
            continue
        if types.get(c) == "date":
            errors.append(f"{c} is a date column. Dates can't be predictors; leave it out.")
            continue
        at = item["available_at"]
        entry = (dictionary or {}).get(c)
        if entry:
            if entry["kind"] in dictionary_mod.NOT_PREDICTORS:
                errors.append(f"{c} is marked as {entry['kind'].replace('_', ' ')} in the data "
                              "dictionary, so it can't be a predictor.")
                continue
            at = entry["phase"]
        if at not in TIMING:
            errors.append(f"Predictor {c}: available_at must be one of {list(TIMING)}, "
                          f"not {at!r}.")
        elif pt is not None and TIMING.index(at) > pt:
            errors.append(f"{c} is only known {_label(at)}"
                          + (" (from the data dictionary)" if entry else "")
                          + f", after the prediction time ({_label(p['prediction_time'])}), "
                          "so the model can't use it.")
        else:
            timed.append({**item, "available_at": at} if entry else item)
        cols.append(c)

    # missing data -----------------------------------------------------------
    pct = stats.missing_percentages(dfc)
    missing = p["missing"]
    if not isinstance(missing, dict):
        errors.append("missing must be an object of {column: choice}.")
        missing = {}
    for c, d in missing.items():
        if c not in dfc.columns:
            errors.append(f"Missing-data choice for {c!r}, which is not a column.")
        elif d not in stats.MISSING_DECISIONS:
            errors.append(f"Missing-data choice for {c} must be one of "
                          f"{list(stats.MISSING_DECISIONS)}, not {d!r}.")
    if outcome in missing and missing[outcome] != "include":
        errors.append(f"The outcome {outcome} can't be filled in: an imputed outcome is made "
                      "up, not observed. Leave its missing-data choice as include.")
    for c in cols:
        d, miss = missing.get(c), pct.get(c, 0.0)
        if d == "remove":
            errors.append(f"{c} is a predictor, so its missing-data choice can't be remove.")
        elif d == "zero":
            errors.append(f"Fill 0 for {c} is only for counts where a blank means none. "
                          "Choose it on the Data Upload tab if that is the case.")
        elif d == "include" and miss:
            warnings.append(f"{c} is missing for {miss:.0f}% of patients and left as is; "
                            "the model pipeline fills the gaps with the training median "
                            "or most frequent value.")
        if miss > MAX_MISSING_PREDICTOR and d not in PREDICTOR_MISSING:
            errors.append(f"{c} is missing for {miss:.0f}% of patients. Choose impute or "
                          f"impute_indicator for it, or drop it from the predictors.")
        elif miss >= HIGH_MISSING_NOTE:
            warnings.append(f"{c} is missing for {miss:.0f}% of patients. If whether it was "
                            "measured says something about the patient, impute_indicator "
                            "adds a 0/1 flag for the missing values.")
    facts["missing_pct"] = {c: pct[c] for c in cols if c in pct}

    # split, models, scoring, threshold ---------------------------------------
    sp = p["split"]
    if sp["method"] not in SPLIT_METHODS:
        errors.append(f"split.method must be one of {list(SPLIT_METHODS)}.")
    r = sp["ratios"]
    if not (isinstance(r, list) and len(r) == 3 and all(x and x > 0 for x in r)):
        errors.append("split.ratios must be three shares above zero, such as [0.7, 0.15, 0.15].")
    else:
        sp["ratios"] = [round(x / sum(r), 4) for x in r]
    if task == "continuous" and sp["method"] == "stratified":
        sp["method"] = "random"
        warnings.append("A continuous outcome can't be used to stratify the split, "
                        "so the split is random.")

    catalogue = ml.model_catalogue(task)
    bad = [m for m in p["models"] if m not in catalogue]
    if bad:
        errors.append(f"Unknown model(s) for a {task} outcome: {bad}. "
                      f"Use any of {list(catalogue)}.")
    kind = "continuous" if task == "continuous" else "classification"
    if not p["scoring"]:
        p["scoring"] = "r2" if kind == "continuous" else "roc"
    if p["scoring"] not in SCORING[kind]:
        errors.append(f"scoring for a {task} outcome must be one of {list(SCORING[kind])}.")

    if task == "binary":
        m, t = p["threshold_method"], p["threshold_target"]
        if m not in THRESHOLD_METHODS:
            errors.append(f"threshold_method must be one of {list(THRESHOLD_METHODS)}.")
        elif m in ("fixed", "sensitivity", "specificity") and t is None:
            errors.append(f"The {m} threshold method needs a threshold_target.")
        elif m == "fixed" and not 0 < t < 1:
            errors.append("A fixed threshold must be between 0 and 1.")
        elif m in ("sensitivity", "specificity") and not 0 < t <= 1:
            errors.append(f"A {m} target must be above 0 and at most 1.")
    else:
        p["threshold_method"], p["threshold_target"] = None, None

    sc = p["success_criteria"]
    if sc["min_auroc"] is not None and not 0.5 < sc["min_auroc"] < 1:
        errors.append("success_criteria.min_auroc must be between 0.5 and 1.")
    if sc["calibration_slope"] is not None:
        lo, hi = sc["calibration_slope"]
        if lo is None or hi is None or not lo < hi:
            errors.append("success_criteria.calibration_slope must be [low, high] with low < high.")

    # sample size (Riley et al. 2020) for a binary outcome ------------------------
    if task == "binary" and cols and not errors and events:
        try:
            k = ml.count_parameters(dfc, cols, types)
            n_train = int(round(n_outcome * sp["ratios"][0]))
            e_train = int(round(events * sp["ratios"][0]))
            cstat = sc["min_auroc"] or DEFAULT_CSTAT
            need = samplesize.binary_sample_size(events / max(n_outcome, 1), k, cstatistic=cstat)
            facts.update({"n_parameters": int(k), "training_patients": n_train,
                          "training_events": e_train,
                          "events_per_parameter": round(e_train / max(k, 1), 1),
                          "riley_min_patients": int(need["min_n"]),
                          "riley_c_statistic_assumed": cstat})
            if n_train < need["min_n"]:
                warnings.append(
                    f"The training set (about {n_train} patients, {e_train} events) is smaller "
                    f"than the minimum of {int(need['min_n'])} patients for {k} parameters "
                    f"(Riley et al. 2020, assuming a C-statistic of {cstat}). Expect overfitting; "
                    "fewer predictors would help.")
        except Exception as e:      # sample size is advice, never a blocker
            facts["sample_size_note"] = f"Sample size not computed: {e}"

    # one column that predicts the outcome almost perfectly usually leaks it
    leaks = []
    if cols and not errors:
        leaks = [(row["column"], row["value"]) for row in column_signal(dfc, outcome, cols)
                 if row["value"] is not None and row["measure"] == "AUROC"
                 and row["value"] >= LEAK_AUROC]

    # what the question names, leaks, unsure timing, names that sound like follow-up
    more_warnings, added = _auto_checks(p, dfc, types, timed, leaks, request, dictionary)
    warnings.extend(more_warnings)

    # decisions -------------------------------------------------------------
    if sum(not d["id"].startswith(CHECK_PREFIX) for d in p["decisions"]) > MAX_DECISIONS:
        errors.append(f"Keep the open questions to {MAX_DECISIONS} or fewer.")
    ids = set()
    for d in p["decisions"]:
        if not d["id"] or d["id"] in ids:
            errors.append("Every decision needs its own id.")
        ids.add(d["id"])
        if not d["question"]:
            errors.append(f"Decision {d['id']!r} needs a question.")
        opts = d["options"]
        if not 2 <= len(opts) <= MAX_OPTIONS:
            errors.append(f"Decision {d['id']!r} needs 2 to {MAX_OPTIONS} options.")
        oids = [o["id"] for o in opts]
        if len(set(oids)) != len(oids) or not all(oids):
            errors.append(f"Decision {d['id']!r}: every option needs its own id.")
        if d["recommended"] not in oids:
            errors.append(f"Decision {d['id']!r}: recommended must be one of the option ids.")
        for o in opts:
            if not o["label"]:
                errors.append(f"Decision {d['id']!r}: option {o['id']!r} needs a label.")
            if not o["edits"]:
                # picking it would change nothing, whatever its label says
                errors.append(f"Decision {d['id']!r}: option {o['id']!r} has no edits. Give the "
                              "edits that make the change, or [{\"op\": \"keep\"}] if it "
                              "changes nothing.")
            try:
                apply_edits(p, o["edits"], dfc.columns)
            except PlanError as e:
                errors.extend(f"Decision {d['id']!r}, option {o['id']!r}: {m}" for m in e.errors)
    return {"errors": errors, "warnings": warnings, "facts": facts, "decisions": added}


# ---------------------------------------------------------------------------
# edits (decision options)
# ---------------------------------------------------------------------------
def apply_edits(p, edits, columns=None):
    """A copy of plan p with the edits applied, in order. columns: the data's
    column names, to catch edits naming a column that doesn't exist."""
    q = copy.deepcopy(p)
    for e in edits or []:
        if not isinstance(e, dict) or e.get("op") not in EDIT_OPS:
            raise PlanError([f"Each edit needs an op from {list(EDIT_OPS)}."])
        op = e["op"]
        col = _str(e.get("column"))
        if op in ("drop_predictor", "add_predictor", "set_missing"):
            if not col:
                raise PlanError([f"The {op} edit needs a column."])
            if columns is not None and col not in columns:
                raise PlanError([f"The {op} edit names {col!r}, which is not a column."])
        if op == "keep":
            continue
        if op == "drop_predictor":
            q["predictors"] = [x for x in q["predictors"] if x["column"] != col]
            # its missing-data choice goes with it, or the column would still
            # be filled in and reported as part of the analysis
            if isinstance(q["missing"], dict):
                q["missing"].pop(col, None)
        elif op == "add_predictor":
            at = _str(e.get("available_at"))
            if at not in TIMING:
                raise PlanError([f"add_predictor for {col} needs available_at from {list(TIMING)}."])
            q["predictors"] = [x for x in q["predictors"] if x["column"] != col]
            q["predictors"].append({"column": col, "available_at": at,
                                    "reason": _str(e.get("reason"))})
        elif op == "set_missing":
            method = _str(e.get("method"))
            if method not in stats.MISSING_DECISIONS:
                raise PlanError([f"set_missing for {col} needs a method from "
                                 f"{list(stats.MISSING_DECISIONS)}."])
            q["missing"] = dict(q["missing"] or {}, **{col: method})
        elif op == "set_models":
            models = e.get("models")
            if not isinstance(models, list) or not models:
                raise PlanError(["set_models needs a non-empty list of models."])
            q["models"] = [_str(m) for m in models]
        elif op == "set_cohort_filters":
            filters = e.get("filters")
            if not isinstance(filters, list):
                raise PlanError(["set_cohort_filters needs a list of filters."])
            q["cohort_filters"] = filters
        elif op == "add_cohort_filters":
            filters = e.get("filters")
            if not isinstance(filters, list) or not filters:
                raise PlanError(["add_cohort_filters needs a non-empty list of filters."])
            q["cohort_filters"] = list(q["cohort_filters"] or []) + filters
        elif op == "set_split_method":
            method = _str(e.get("method"))
            if method not in SPLIT_METHODS:
                raise PlanError([f"set_split_method needs one of {list(SPLIT_METHODS)}."])
            q["split"]["method"] = method
        elif op == "set_threshold_method":
            method = _str(e.get("method"))
            if method not in THRESHOLD_METHODS:
                raise PlanError([f"set_threshold_method needs one of {list(THRESHOLD_METHODS)}."])
            q["threshold_method"] = method
            q["threshold_target"] = _num(e.get("target"))
        elif op == "set_prediction_time":
            t = _str(e.get("time"))
            if t not in TIMING:
                raise PlanError([f"set_prediction_time needs one of {list(TIMING)}."])
            q["prediction_time"] = t
    return q


def apply_choices(p, choices):
    """The final plan: each decision's chosen option applied in order, then
    the decisions removed. choices: {decision_id: option_id}; a decision the
    user didn't answer takes its recommended option."""
    q = copy.deepcopy(p)
    picked = []
    for d in p["decisions"]:
        oid = (choices or {}).get(d["id"]) or d["recommended"]
        opt = next((o for o in d["options"] if o["id"] == oid), None)
        if opt is None:
            raise PlanError([f"{oid!r} is not an option of decision {d['id']!r}."])
        q = apply_edits(q, opt["edits"])
        picked.append({"decision": d["id"], "question": d["question"],
                       "option": oid, "label": opt["label"],
                       "recommended": oid == d["recommended"]})
    q["decisions"] = []
    return q, picked


def fingerprint(p):
    """sha256 of the plan's canonical JSON: the same plan always gives the
    same fingerprint, and any change gives a different one."""
    body = json.dumps(p, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# storage: runtime/sessions/<sid>/plans.json
# ---------------------------------------------------------------------------
def _path(sid):
    return store.session_path(sid, "plans.json")


def _load(sid):
    try:
        with open(_path(sid), encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {"plans": []}


def _save(sid, data):
    tmp = _path(sid) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=1, default=str)
    store.replace_file(tmp, _path(sid))


def _raw(sid):
    return pd.read_csv(store.session_path(sid, "raw.csv"))


def list_plans(sid):
    return _load(sid)["plans"]


def get(sid, plan_id):
    rec = next((r for r in list_plans(sid) if r["id"] == plan_id), None)
    if rec is None:
        raise PlanError([f"No plan with id {plan_id!r} in this dataset."])
    return rec


def verify_locked(sid, plan_id):
    """Return a locked plan record after confirming its final_plan still
    matches its stored SHA-256 fingerprint (and the plan_locked entry in the
    analysis log, when present). Raises PlanError otherwise."""
    rec = get(sid, plan_id)
    if rec["status"] != "locked":
        raise PlanError([f"Plan {rec['id']} is {rec['status'].replace('_', ' ')} (not locked). "
                         "Only a plan the user has approved on screen can run. Ask the user to "
                         "review it."])
    final = rec.get("final_plan")
    expected = rec.get("fingerprint")
    if not isinstance(final, dict) or not expected or fingerprint(final) != expected:
        raise PlanError([f"Plan {rec['id']} failed its SHA-256 fingerprint check: the stored "
                         "plan no longer matches what was approved. Propose and approve a new plan."])
    logged = next((e for e in reversed(analysis_log.read_log(sid))
                   if e.get("action") == "plan_locked"
                   and (e.get("inputs") or {}).get("plan_id") == rec["id"]), None)
    if logged is not None and (logged.get("outputs") or {}).get("fingerprint") != expected:
        raise PlanError([f"Plan {rec['id']}'s fingerprint does not match the approval recorded "
                         "in the analysis log. Propose and approve a new plan."])
    return rec


def propose(sid, raw, actor=None, request=""):
    """Check a plan and, if it has no errors, store it as waiting for the
    user's approval (any earlier waiting plan is superseded). request: what
    the user asked the assistant, for the cohort check. Returns
    {"ok", "plan_id", "errors", "warnings", "facts", "record"}."""
    p = normalize(raw)
    request = str(request or "")
    dic = dictionary_mod.load(sid)
    notes = []
    if dic is None and p["predictor_groups"]:
        return {"ok": False, "errors": [
            "This dataset has no data dictionary, so predictor_groups can't be used. "
            "List the predictors one by one."], "warnings": [], "facts": {}, "decisions": []}
    if dic is not None:
        p, notes, group_errors = dictionary_mod.expand(p, dic)
        if group_errors:
            return {"ok": False, "errors": group_errors, "warnings": [], "facts": {},
                    "decisions": []}
    result = check(p, _raw(sid), request, dictionary=dic)
    if notes:
        result["facts"]["dictionary"] = notes
        result["warnings"] = [n for n in notes if "left out" in n or "the plan said" in n] \
            + result["warnings"]
    if result["errors"]:
        return {"ok": False, **result}
    # the checks' own open questions go on the card with the assistant's
    p["decisions"] = p["decisions"] + result["decisions"]
    with _LOCK:
        data = _load(sid)
        for r in data["plans"]:
            if r["status"] == "awaiting_approval":
                r["status"] = "superseded"
        rec = {"id": "P" + uuid.uuid4().hex[:6], "status": "awaiting_approval",
               "created": time.time(), "proposed_by": actor or {},
               "plan": p, "warnings": result["warnings"], "facts": result["facts"]}
        if request:
            rec["request"] = request
        data["plans"].append(rec)
        _save(sid, data)
    analysis_log.log_action(sid, "plan_proposed",
                            inputs={"plan_id": rec["id"], "plan": p},
                            outputs={"warnings": result["warnings"],
                                     "facts": result["facts"]}, actor=actor)
    return {"ok": True, "plan_id": rec["id"], "record": rec, **result}


def approve(sid, plan_id, choices, approver=None):
    """The user's approval: apply the chosen options, check the final plan
    again, then lock it with its fingerprint. Raises PlanError (the plan
    stays waiting) when the final plan has errors."""
    with _LOCK:
        data = _load(sid)
        rec = next((r for r in data["plans"] if r["id"] == plan_id), None)
        if rec is None:
            raise PlanError([f"No plan with id {plan_id!r} in this dataset."])
        if rec["status"] != "awaiting_approval":
            raise PlanError([f"Plan {plan_id} is {rec['status'].replace('_', ' ')}, "
                             "so it can't be approved."])
        final, picked = apply_choices(rec["plan"], choices)
        result = check(final, _raw(sid), rec.get("request", ""),
                       dictionary=dictionary_mod.load(sid))
        if result["errors"]:
            raise PlanError(result["errors"])
        rec.update({"status": "locked", "final_plan": final, "choices": picked,
                    "fingerprint": fingerprint(final), "approved_by": approver or {},
                    "approved": time.time(),
                    "warnings": result["warnings"], "facts": result["facts"]})
        _save(sid, data)
    analysis_log.log_action(sid, "plan_locked",
                            inputs={"plan_id": plan_id, "choices": picked},
                            outputs={"fingerprint": rec["fingerprint"], "plan": final},
                            actor=approver)
    return rec


def mark(sid, plan_id, **fields):
    """Record what happened to a locked plan (run, stability, test)."""
    with _LOCK:
        data = _load(sid)
        rec = next((r for r in data["plans"] if r["id"] == plan_id), None)
        if rec is None:
            raise PlanError([f"No plan with id {plan_id!r} in this dataset."])
        rec.update(fields)
        _save(sid, data)
    return rec


def supersede_waiting(sid):
    """Mark every plan still waiting for approval as superseded."""
    with _LOCK:
        data = _load(sid)
        for r in data["plans"]:
            if r["status"] == "awaiting_approval":
                r["status"] = "superseded"
        _save(sid, data)
