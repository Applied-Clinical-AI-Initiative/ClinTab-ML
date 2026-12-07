"""numbers.py
The check behind "every number comes from a tool": decimal numbers in an
assistant's reply that match nothing ClinTAB-ML gave it, as given, rounded,
or as a percentage. The agent study counts these per run; the Assistant tab
names them to the user under the reply (a warning, the reply stays).

A dash or minus sign right before a number, and not right after a letter or
digit, makes it negative ("–0.033"); "0.48–0.68" is a range of two numbers.

Standard library only.
"""
import re

_DECIMAL = re.compile(r"(?<![\w.])([-–−]?)(\d+\.\d+)(?!\.?\d)(?![A-Za-z_])")
_ANY = re.compile(r"-?\d+\.\d+|-?\d+")


def numbers_in(obj, acc=None):
    """Every number in obj (nested dicts, lists and text)."""
    acc = [] if acc is None else acc
    if isinstance(obj, bool):
        return acc
    if isinstance(obj, (int, float)):
        acc.append(float(obj))
    elif isinstance(obj, str):
        acc.extend(float(x) for x in _ANY.findall(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            numbers_in(v, acc)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            numbers_in(v, acc)
    return acc


def unsupported(texts, sources):
    """The decimal numbers in texts that match no number in sources, as text."""
    known = numbers_in(sources)
    bad = []
    for t in texts:
        for m in _DECIMAL.finditer(t or ""):
            sign, digits = m.groups()
            s = ("-" if sign else "") + digits
            x, d = float(s), len(digits.split(".")[1])
            tol = 0.5 * 10 ** -d + 1e-9
            if not any(abs(v - x) <= tol or abs(v * 100 - x) <= tol for v in known):
                bad.append(s)
    return bad
