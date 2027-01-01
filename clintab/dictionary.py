"""dictionary.py
A data dictionary for a dataset: for each column, when its value becomes
known (phase, one of plan.TIMING), what kind of column it is (kind) and the
group it belongs to (group). With one, ClinTAB-ML knows each column's timing
instead of being told it by the assistant, and the assistant can pick
predictors by group ("Demographics", "Pre-op labs") instead of column by
column.

    column,phase,kind,group
    age,baseline,predictor,Demographics
    length_of_stay,discharge,predictor,Hospital stay
    readmission_30d,follow_up,outcome,Outcomes

Kinds: predictor (may be one), cohort (picks the patients, may also be a
predictor), and outcome, identifier, admin, date, free_text (never
predictors). Stored per session as dictionary.csv. A column the dictionary
doesn't list has an unknown timing, and the plan check asks the user before
using it. The demo data has its own dictionary (demo.DICTIONARY), attached
when the demo file is uploaded.

Pure Python, no Flask.
"""
import csv
import io
import os

from clintab import analysis_log
from clintab import store

FILENAME = "dictionary.csv"
FIELDS = ("column", "phase", "kind", "group")
# when a column's value becomes known; the same words, in the same order, as
# plan.TIMING (plan imports this module, so the tuple is repeated here)
PHASES = ("baseline", "pre_procedure", "intra_procedure", "post_procedure",
          "discharge", "follow_up")
KINDS = ("predictor", "cohort", "outcome", "identifier", "admin", "date", "free_text")
NOT_PREDICTORS = ("outcome", "identifier", "admin", "date", "free_text")
UNGROUPED = "Other"


class DictionaryError(ValueError):
    """A dictionary that can't be used. errors: list of plain messages."""

    def __init__(self, errors):
        self.errors = list(errors)
        super().__init__("; ".join(self.errors))


def parse(text, columns=None):
    """CSV text to ({column: {"phase", "kind", "group"}}, warnings). Raises
    DictionaryError naming every problem. columns: the data's columns; rows
    for other columns are dropped with a warning."""
    reader = csv.DictReader(io.StringIO(str(text or "").lstrip("﻿")))
    header = [h.strip().lower() for h in reader.fieldnames or []]
    if "column" not in header or "phase" not in header:
        raise DictionaryError(["The dictionary needs a header with at least column and phase "
                               f"(and optionally kind and group), not {reader.fieldnames}."])
    entries, errors, warnings = {}, [], []
    for i, raw in enumerate(reader, start=2):
        row = {str(k).strip().lower(): str(v or "").strip() for k, v in raw.items() if k}
        c = row.get("column", "")
        if not c:
            continue
        phase, kind = row.get("phase", ""), row.get("kind", "") or "predictor"
        if phase not in PHASES:
            errors.append(f"Line {i} ({c}): phase must be one of {list(PHASES)}, not {phase!r}.")
        if kind not in KINDS:
            errors.append(f"Line {i} ({c}): kind must be one of {list(KINDS)}, not {kind!r}.")
        if c in entries:
            errors.append(f"Line {i}: {c} is listed twice.")
        entries[c] = {"phase": phase, "kind": kind, "group": row.get("group", "") or UNGROUPED}
    if errors:
        raise DictionaryError(errors)
    if columns is not None:
        extra = [c for c in entries if c not in set(columns)]
        for c in extra:
            del entries[c]
        if extra:
            warnings.append(f"{len(extra)} dictionary row(s) name columns that aren't in the "
                            f"data and were left out: {', '.join(extra[:10])}.")
    if not entries:
        raise DictionaryError(["The dictionary has no rows for this data's columns."])
    return entries, warnings


def to_csv(entries):
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(FIELDS)
    for c, e in entries.items():
        w.writerow([c, e["phase"], e["kind"], e["group"]])
    return out.getvalue()


def save(sid, entries, source, actor=None):
    """Attach a dictionary to a session (replacing any earlier one) and log it."""
    with open(store.session_path(sid, FILENAME), "w", encoding="utf-8", newline="") as fh:
        fh.write(to_csv(entries))
    analysis_log.log_action(sid, "dictionary_attached",
                            inputs={"source": source},
                            outputs={"n_columns": len(entries),
                                     "groups": sorted({e["group"] for e in entries.values()})},
                            actor=actor)


def load(sid):
    """The session's dictionary as {column: entry}, or None if it has none."""
    path = store.session_path(sid, FILENAME)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        entries, _ = parse(fh.read())
    return entries


def groups(entries):
    """{group: [columns]} in the dictionary's order."""
    out = {}
    for c, e in entries.items():
        out.setdefault(e["group"], []).append(c)
    return out


def for_overview(entries, columns):
    """What the assistant gets about the dictionary with the data overview."""
    listed = [c for c in columns if c in entries]
    return {
        "groups": [{"group": g, "columns": cs,
                    "known": sorted({entries[c]["phase"] for c in cs}, key=PHASES.index),
                    "kinds": sorted({entries[c]["kind"] for c in cs})}
                   for g, cs in groups({c: entries[c] for c in listed}).items()],
        "not_in_dictionary": [c for c in columns if c not in entries],
        "how_to_use": ("This data has a data dictionary: ClinTAB-ML knows when each listed "
                       "column is recorded. Pick predictors by group in predictor_groups; the "
                       "app adds each group's predictor columns that are known by the "
                       "prediction time and leaves out the rest. Columns in "
                       "not_in_dictionary have an unknown timing; leave them out unless the "
                       "user says when they are recorded."),
    }


def expand(p, entries):
    """A plan's predictor_groups turned into predictors: each group's
    columns of kind predictor known by the prediction time, skipping
    columns already listed and the outcome. Every predictor in the
    dictionary also takes the dictionary's phase as its available_at.
    Returns (plan, notes, errors); the plan is changed in place."""
    notes, errors = [], []
    names = groups(entries)
    pt = PHASES.index(p["prediction_time"]) if p.get("prediction_time") in PHASES else None
    for item in p["predictors"]:
        e = entries.get(item["column"])
        if e and item["available_at"] != e["phase"]:
            if item["available_at"]:
                notes.append(f"{item['column']}: the plan said {item['available_at']}, the data "
                             f"dictionary says {e['phase']}.")
            item["available_at"] = e["phase"]
    listed = {item["column"] for item in p["predictors"]}
    for g in p.get("predictor_groups") or []:
        if g not in names:
            errors.append(f"predictor_groups: {g!r} is not a group in the data dictionary. "
                          f"Groups: {list(names)}.")
            continue
        added, later = [], []
        for c in names[g]:
            e = entries[c]
            if c in listed or c == p.get("outcome") or e["kind"] != "predictor":
                continue
            if pt is not None and PHASES.index(e["phase"]) > pt:
                later.append(c)
                continue
            p["predictors"].append({"column": c, "available_at": e["phase"],
                                    "reason": f"From the group {g} in the data dictionary."})
            listed.add(c)
            added.append(c)
        notes.append(f"{g}: added {', '.join(added) or 'nothing'}"
                     + (f"; left out {', '.join(later)} (known after the prediction time)"
                        if later else "") + ".")
    return p, notes, errors
