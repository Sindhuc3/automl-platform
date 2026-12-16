"""Plain-language "what the model learned" story for the results page.

For the most influential original columns the trained model is asked
"what if" questions on real training rows: the column is set to each of its
typical values (every other column left exactly as it was) and the model's
average prediction is recorded. The differences are then written as ordinary
sentences, e.g. "Rows where Sex is 'female' have a much higher chance of
Survived = 1 (about 74%) than rows where it is 'male' (about 19%)".

A second pass looks for an interaction: a column whose value changes how
another column matters (e.g. age matters a lot for men but not for women).

Everything here is model-agnostic: it only needs a function that turns a frame
of raw input rows into one number per row (probability of the predicted
outcome for classification, the prediction for regression).
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd

MAX_SAMPLE_ROWS = 250
MAX_LEVELS = 6
MAX_DRIVERS = 4
MIN_SHARE = 0.04
MIN_GROUP_ROWS = 25


# ----------------------------------------------------------------- formatting
def _nice(x: float, integer: bool = False) -> str:
    if integer:
        return f"{int(round(x)):,}"
    ax = abs(x)
    if ax >= 100:
        return f"{x:,.0f}"
    if ax >= 10:
        return f"{x:.1f}".rstrip("0").rstrip(".")
    return f"{x:.2f}".rstrip("0").rstrip(".")


def _pct(v: float) -> str:
    return f"{round(v * 100):d}%"


def _join(items: list[str]) -> str:
    items = [i for i in items if i]
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


# ------------------------------------------------------------------- levels
class _Level:
    __slots__ = ("label", "value", "mask_fn")

    def __init__(self, label: str, value: Any, mask_fn: Callable[[pd.Series], pd.Series]):
        self.label = label
        self.value = value
        self.mask_fn = mask_fn  # which rows *actually* belong to this level


def _levels_for(series: pd.Series) -> tuple[list[_Level], bool] | None:
    """Typical values of one column. Returns (levels, is_numeric_bands)."""
    s = series.dropna()
    if len(s) < 20:
        return None
    nunique = s.nunique()
    numeric = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
    if nunique <= 8:
        counts = s.value_counts()
        keep = [v for v, c in counts.items() if c >= max(5, int(0.02 * len(s)))][:MAX_LEVELS]
        if len(keep) < 2:
            return None
        levels = []
        for v in keep:
            native = v.item() if hasattr(v, "item") else v
            levels.append(_Level(str(native), native, (lambda col, vv=v: col == vv)))
        return levels, False
    if not numeric:
        return None  # free text / identifier-like columns are not narrated
    x = pd.to_numeric(s, errors="coerce").dropna()
    integer = bool(np.all(np.isclose(x, np.round(x))))
    edges = sorted({float(e) for e in x.quantile([0.1, 0.25, 0.5, 0.75, 0.9]).tolist()})
    if not edges:
        return None
    bounds = [-np.inf, *edges, np.inf]
    levels = []
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        in_band = x[(x > lo) & (x <= hi)] if np.isfinite(lo) else x[x <= hi]
        if len(in_band) < 5:
            continue
        if not np.isfinite(lo):
            label = f"up to {_nice(hi, integer)}"
        elif not np.isfinite(hi):
            label = f"above {_nice(lo, integer)}"
        else:
            label = f"between {_nice(lo, integer)} and {_nice(hi, integer)}"
        rep = float(in_band.median())
        if integer:
            rep = float(round(rep))
        levels.append(_Level(label, rep, (lambda col, l=lo, h=hi: (pd.to_numeric(col, errors="coerce") > l) & (pd.to_numeric(col, errors="coerce") <= h))))
    if len(levels) < 2:
        return None
    return levels, True


# ------------------------------------------------------------------- wording
def _strength_word(spread: float, scale: float) -> str:
    r = spread / scale if scale else 0.0
    return "much" if r >= 1.0 else "clearly" if r >= 0.4 else "slightly"


def _fmt_score(v: float, task: str, scale_ref: float) -> str:
    return _pct(v) if task == "classification" else _nice(v)


def _monotonic(values: list[float], tol: float) -> str | None:
    diffs = np.diff(values)
    if np.all(diffs >= -tol) and values[-1] - values[0] > 2 * tol:
        return "up"
    if np.all(diffs <= tol) and values[0] - values[-1] > 2 * tol:
        return "down"
    return None


def build_story(
    *,
    train: pd.DataFrame,
    required_columns: list[str],
    importance: list[dict[str, Any]],
    task: str,
    target: str,
    positive_label: str | None,
    predict_score: Callable[[pd.DataFrame], np.ndarray],
    seed: int = 0,
) -> dict[str, Any] | None:
    """Return the story dict, or None when nothing trustworthy can be said."""
    if train is None or not len(train) or not importance:
        return None
    cols = [c for c in required_columns if c in train.columns]
    if not cols:
        return None
    sample = train[cols].sample(min(MAX_SAMPLE_ROWS, len(train)), random_state=seed).reset_index(drop=True)
    n = len(sample)

    # ---- choose the columns to narrate
    chosen: list[tuple[str, list[_Level], bool, float]] = []
    for item in importance:
        col = item.get("feature")
        share = float(item.get("share", 0) or 0)
        if col not in cols or share < MIN_SHARE:
            continue
        got = _levels_for(train[col])
        if got is None:
            continue
        chosen.append((col, got[0], got[1], share))
        if len(chosen) >= MAX_DRIVERS:
            break
    if not chosen:
        return None

    # ---- one batched set of what-if predictions
    frames = [sample]
    index: list[tuple[str, int]] = []  # (column, level position) per what-if frame
    for col, levels, _, _ in chosen:
        for li, lv in enumerate(levels):
            f = sample.copy()
            f[col] = lv.value
            frames.append(f)
            index.append((col, li))
    big = pd.concat(frames, ignore_index=True)
    scores = np.asarray(predict_score(big), dtype=float)
    if scores.shape[0] != len(big) or not np.all(np.isfinite(scores)):
        return None
    base = scores[:n]
    by_variant: dict[tuple[str, int], np.ndarray] = {
        key: scores[n * (k + 1): n * (k + 2)] for k, key in enumerate(index)
    }
    overall = float(base.mean())
    scale = 0.30 if task == "classification" else float(np.nanstd(pd.to_numeric(train.get(target), errors="coerce"))) or 1.0
    outcome = f"{target} = {positive_label}" if task == "classification" and positive_label is not None else target

    def noun_phrase_higher(word: str, a: str, b: str, col: str, hi: float, lo: float) -> str:
        if task == "classification":
            return (f"Rows where {col} is “{a}” have a {word} higher chance of {outcome} (about {_fmt_score(hi, task, scale)}) "
                    f"than rows where it is “{b}” (about {_fmt_score(lo, task, scale)}).")
        return (f"Rows where {col} is “{a}” have a {word} higher predicted {target} (about {_fmt_score(hi, task, scale)}) "
                f"than rows where it is “{b}” (about {_fmt_score(lo, task, scale)}).")

    # ---- one finding per column
    findings: list[dict[str, Any]] = []
    pd_tables: dict[str, list[tuple[str, float]]] = {}
    for col, levels, is_band, share in chosen:
        table = [(lv.label, float(by_variant[(col, li)].mean())) for li, lv in enumerate(levels)]
        pd_tables[col] = table
        vals = [v for _, v in table]
        spread = max(vals) - min(vals)
        word = _strength_word(spread, scale)
        hi_lab, hi_v = max(table, key=lambda t: t[1])
        lo_lab, lo_v = min(table, key=lambda t: t[1])
        if is_band:
            trend = _monotonic(vals, tol=0.15 * spread)
            if task == "classification":
                if trend == "up":
                    text = (f"The chance of {outcome} rises steadily as {col} goes up: about {_fmt_score(vals[0], task, scale)} "
                            f"when {col} is {table[0][0]}, to about {_fmt_score(vals[-1], task, scale)} when it is {table[-1][0]}.")
                elif trend == "down":
                    text = (f"The chance of {outcome} falls steadily as {col} goes up: about {_fmt_score(vals[0], task, scale)} "
                            f"when {col} is {table[0][0]}, to about {_fmt_score(vals[-1], task, scale)} when it is {table[-1][0]}.")
                else:
                    text = (f"The chance of {outcome} is highest when {col} is {hi_lab} (about {_fmt_score(hi_v, task, scale)}) "
                            f"and lowest when it is {lo_lab} (about {_fmt_score(lo_v, task, scale)}).")
            else:
                if trend in {"up", "down"}:
                    text = (f"Predicted {target} {'rises' if trend == 'up' else 'falls'} steadily as {col} goes up: about {_fmt_score(vals[0], task, scale)} "
                            f"when {col} is {table[0][0]}, to about {_fmt_score(vals[-1], task, scale)} when it is {table[-1][0]}.")
                else:
                    text = (f"Predicted {target} is highest when {col} is {hi_lab} (about {_fmt_score(hi_v, task, scale)}) "
                            f"and lowest when it is {lo_lab} (about {_fmt_score(lo_v, task, scale)}).")
        else:
            text = noun_phrase_higher(word, hi_lab, lo_lab, col, hi_v, lo_v)
            middle = [t for t in sorted(table, key=lambda t: -t[1]) if t[0] not in {hi_lab, lo_lab}][:3]
            if middle:
                text += " In between: " + _join([f"“{lab}” ({_fmt_score(v, task, scale)})" for lab, v in middle]) + "."
        if word == "slightly":
            text += " The difference is small, so treat this as a weak pattern."
        findings.append({
            "feature": col, "share": share, "strength": word, "text": text,
            "items": [{"label": lab, "value": v, "display": _fmt_score(v, task, scale)} for lab, v in table],
        })

    # ---- interaction: does column A change how column B matters?
    # For each group of A, take the shape of B's effect (its what-if profile,
    # centred so only the *pattern* matters) and look for two groups whose
    # patterns differ most.
    interaction = None
    best_gap, best = 0.0, None
    min_rows = max(MIN_GROUP_ROWS, int(0.08 * n))
    for a_col, a_levels, _, _ in chosen:
        a_vals = sample[a_col]
        for b_col, b_levels, _, _ in chosen:
            if a_col == b_col:
                continue
            profiles = []
            for lv in a_levels:
                mask = lv.mask_fn(a_vals).to_numpy()
                if mask.sum() < min_rows:
                    continue
                prof = np.array([float(by_variant[(b_col, bi)][mask].mean()) for bi in range(len(b_levels))])
                profiles.append((lv, mask, prof, prof - prof.mean()))
            for i in range(len(profiles)):
                for j in range(i + 1, len(profiles)):
                    gap = float(np.max(np.abs(profiles[i][3] - profiles[j][3])))
                    if gap > best_gap:
                        best_gap, best = gap, (a_col, b_col, b_levels, profiles[i], profiles[j])
    if best is not None and best_gap >= (0.15 if task == "classification" else 0.30 * scale):
        a_col, b_col, b_levels, g1, g2 = best
        ref = 0.30 if task == "classification" else scale
        groups, sentences = [], []
        for lv, mask, prof, _ in sorted((g1, g2), key=lambda g: -(g[2].max() - g[2].min())):
            gt = [(bl.label, float(prof[bi])) for bi, bl in enumerate(b_levels)]
            groups.append({"group": f"{a_col} = {lv.label}", "items": [{"label": l, "value": v, "display": _fmt_score(v, task, scale)} for l, v in gt]})
            top_l, top_v = max(gt, key=lambda t: t[1])
            bot_l, bot_v = min(gt, key=lambda t: t[1])
            verb = "the chance of " + outcome if task == "classification" else f"predicted {target}"
            if top_v - bot_v < 0.4 * ref:
                sentences.append(f"where {a_col} is “{lv.label}”, {b_col} makes little difference")
            else:
                sentences.append(f"where {a_col} is “{lv.label}”, {verb} is highest when {b_col} is {top_l} "
                                 f"(about {_fmt_score(top_v, task, scale)}) and lowest when it is {bot_l} (about {_fmt_score(bot_v, task, scale)})")
        interaction = {
            "title": f"{a_col} changes how much {b_col} matters",
            "text": f"The effect of {b_col} is not the same for everyone: " + "; ".join(sentences) + ".",
            "groups": groups,
        }

    # ---- one-paragraph summary
    lead = [f["feature"] for f in findings[:3]]
    first = findings[0]
    summary = (f"The model leans mostly on {_join(lead)}. "
               f"{first['feature']} matters most: {first['text'][0].lower() + first['text'][1:] if first['text'].startswith('Rows') else first['text']}")
    if interaction:
        summary += f" It also found that {interaction['title']}."
    return {
        "summary": summary,
        "findings": findings,
        "interaction": interaction,
        "baseline": {"display": _fmt_score(overall, task, scale),
                     "label": (f"average chance of {outcome} across the rows checked" if task == "classification" else f"average predicted {target} across the rows checked")},
        "rows_checked": n,
        "note": ("These figures come from asking the trained model “what if only this one input were different?” on real rows from your data. "
                 "They describe how the model behaves and patterns in your data; they do not prove that one thing causes another."),
    }
