"""Builds user-facing, dataset-specific explanations for every pipeline stage.

The functions here never invent evidence: every sentence is derived from the
records persisted by M3-M8 for the specific run. Output is a small, typed
"block" structure that the React UI renders as cards, tables and charts, so no
raw JSON or CSV ever reaches the user.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.database.mongodb import (
    automl_runs_collection, datasets_collection, preprocessing_runs_collection,
    feature_engineering_runs_collection, model_screening_runs_collection,
    model_hpo_runs_collection, model_selection_runs_collection,
    final_model_runs_collection, model_evaluation_runs_collection,
)
from . import catalog as C


# ----------------------------------------------------------------- utilities

def pct(x, digits=1):
    try:
        return f"{float(x) * 100:.{digits}f}%"
    except (TypeError, ValueError):
        return "—"


def num(x, digits=3):
    if x is None:
        return "—"
    try:
        x = float(x)
    except (TypeError, ValueError):
        return str(x)
    if abs(x) >= 1000:
        return f"{x:,.0f}"
    if abs(x) >= 100:
        return f"{x:.1f}"
    return f"{x:.{digits}f}"


ERROR_METRICS = {"rmse", "mae"}


def disp(metric, v):
    """Stored CV scores are higher-is-better, so RMSE/MAE are kept negated.
    Convert back to the natural (positive error) value for people."""
    if v is None:
        return None
    return -float(v) if metric in ERROR_METRICS else v


def plural(n, word, plural_word=None):
    n = int(n or 0)
    return f"{n:,} {word if n == 1 else (plural_word or word + 's')}"


def join_list(items, limit=6):
    items = [str(i) for i in items]
    if not items:
        return "none"
    if len(items) <= limit:
        return ", ".join(items[:-1]) + (" and " if len(items) > 1 else "") + items[-1]
    return ", ".join(items[:limit]) + f" and {len(items) - limit} more"


def _stage_status(run, stage):
    return ((run.get("stages") or {}).get(stage) or {}).get("status", "pending")


class Context:
    """All persisted evidence for one run, loaded once."""

    def __init__(self, run_id: str):
        self.run = automl_runs_collection.find_one({"run_id": run_id}, {"_id": 0})
        if not self.run:
            raise ValueError("RUN_NOT_FOUND: Run not found.")
        out = self.run.get("outputs") or {}
        ds = self.run.get("dataset_id")
        self.dataset = datasets_collection.find_one({"dataset_id": ds}, {"_id": 0}) or {}
        self.pre = preprocessing_runs_collection.find_one({"run_id": out.get("preprocessing_run_id")}, {"_id": 0}) if out.get("preprocessing_run_id") else None
        self.fe = feature_engineering_runs_collection.find_one({"run_id": out.get("feature_engineering_run_id")}, {"_id": 0}) if out.get("feature_engineering_run_id") else None
        self.m5 = model_screening_runs_collection.find_one({"screening_id": out.get("screening_id")}, {"_id": 0}) if out.get("screening_id") else None
        self.m6 = model_hpo_runs_collection.find_one({"hpo_id": out.get("hpo_id")}, {"_id": 0}) if out.get("hpo_id") else None
        self.m65 = model_selection_runs_collection.find_one({"selection_id": out.get("selection_id")}, {"_id": 0}) if out.get("selection_id") else None
        self.m7 = final_model_runs_collection.find_one({"run_id": run_id}, {"_id": 0})
        m8 = model_evaluation_runs_collection.find_one({"run_id": run_id}, {"_id": 0})
        self.m8 = (m8 or {}).get("report")
        self.m8_paths = (m8 or {}).get("artifact_paths") or {}
        self.run_id = run_id

    # convenient accessors ---------------------------------------------------
    @property
    def pre_report(self):
        return (self.pre or {}).get("report") or {}

    @property
    def fe_report(self):
        return (self.fe or {}).get("report") or {}

    @property
    def task(self):
        return str(((self.pre or {}).get("inputs") or {}).get("problem_type") or (self.m8 or {}).get("task") or "").lower()

    @property
    def target(self):
        return ((self.pre or {}).get("inputs") or {}).get("target_column") or ""

    @property
    def dataset_name(self):
        return self.dataset.get("original_filename") or "your dataset"

    @property
    def selected(self):
        return (self.m65 or {}).get("selected") or {}

    def raw_frame(self):
        path = self.dataset.get("validated_storage_path")
        if not path or not Path(path).exists():
            return None
        return pd.read_csv(path)

    def train_raw(self):
        raw = self.raw_frame()
        if raw is None:
            return None
        try:
            split = json.loads(Path((self.pre.get("artifact_paths") or {}).get("split_row_ids", "")).read_text(encoding="utf-8"))
            ids = split.get("train", [])
            train = raw.loc[raw.index.isin(ids)]
            if len(train):
                return train
        except Exception:
            pass
        return raw

    def positive_label(self):
        mapping = self.pre_report.get("target_mapping") or {}
        if not mapping:
            return None
        return str(max(mapping.items(), key=lambda kv: kv[1])[0])

    def final_features(self):
        sel = self.fe_report.get("final_selection") or {}
        # For a fold-local selector, M7's fitted model feature names are the
        # authoritative list. M4's candidate input list is only an upper bound.
        if sel.get("selected_model_features"):
            return list(sel["selected_model_features"])
        if sel.get("features"):
            return list(sel["features"])
        sets = self.fe_report.get("feature_sets") or []
        sid = self.selected.get("feature_set_id")
        for s in sets:
            if str(s.get("set_id")) == str(sid):
                return list(s.get("features") or [])
        return []


# ------------------------------------------------------------ block builders

def B_text(title, paragraphs):
    return {"type": "text", "title": title, "paragraphs": [p for p in paragraphs if p]}


def B_callout(tone, title, body):
    return {"type": "callout", "tone": tone, "title": title, "body": body}


def B_table(title, columns, rows, note=None):
    return {"type": "table", "title": title, "columns": columns, "rows": rows, "note": note}


def B_cards(title, items, subtitle=None):
    return {"type": "cards", "title": title, "subtitle": subtitle, "items": items}


def B_bars(title, items, note=None):
    return {"type": "bars", "title": title, "items": items, "note": note}


def B_kv(title, items):
    return {"type": "kv", "title": title, "items": items}


def badge(text, tone="neutral"):
    return {"text": text, "tone": tone}


def stat(label, value, hint=None):
    return {"label": label, "value": value, "hint": hint}


def view(stage, title, headline, stats, sections, downloads=None, subtitle=None, ctx=None):
    guided = _guided_summary(ctx) if ctx else None
    intro = plain_intro(stage, ctx) if ctx else None
    if intro:
        sections = [B_callout("info", "In plain words", intro)] + list(sections)
    return {
        "stage": stage, "title": title, "subtitle": subtitle, "headline": headline,
        "stats": stats, "sections": sections, "downloads": downloads or [],
        "guided_changes": guided,
    }


def _dl(ctx, key, label, description):
    return {"label": label, "description": description, "url": f"/api/runs/{ctx.run_id}/download/{key}"}


# ----------------------------------------------------- guided changes summary

def _guided_summary(ctx):
    if not ctx or ctx.run.get("mode") != "guided":
        return None
    cfg = ctx.run.get("configuration") or {}
    lines = []
    pre = cfg.get("preprocessing_overrides") or {}
    for col, o in (pre.get("columns") or {}).items():
        parts = []
        if o.get("action"):
            parts.append("included" if o["action"] == "include" else "excluded")
        if o.get("imputation"):
            parts.append(f"missing values → {o['imputation'].replace('constant:__MISSING__', 'a “Missing” category').replace('_', ' ')}")
        if o.get("encoding"):
            parts.append(f"encoding → {o['encoding'].replace('_', ' ')}")
        if o.get("outlier"):
            parts.append(f"outliers → {o['outlier'].replace('_', ' ')}")
        if parts:
            lines.append(f"Column “{col}”: " + "; ".join(parts))
    if pre.get("scaling_profile"):
        lines.append(f"Scaling: {pre['scaling_profile']} data representation")
    if (pre.get("split") or {}).get("test_size"):
        lines.append(f"Train/test split: {pct(pre['split']['test_size'], 0)} of rows held out for testing")
    fe = cfg.get("feature_engineering_overrides") or {}
    if fe.get("selected_features"):
        lines.append(f"Features chosen by you: {join_list(fe['selected_features'], 8)}")
    if fe.get("excluded_features"):
        lines.append(f"Features excluded by you: {join_list(fe['excluded_features'], 8)}")
    for nf in fe.get("new_features") or []:
        parents = nf.get("features") or nf.get("parents") or []
        lines.append(f"New feature “{nf.get('name')}” = {nf.get('operation')} of {join_list(parents)}")
    if cfg.get("algorithm_ids"):
        lines.append(f"Algorithms tested: {join_list([C.algo_name(a) for a in cfg['algorithm_ids']], 8)}")
    for alg, h in (cfg.get("guided_hpo") or {}).items():
        if h.get("fixed"):
            lines.append(f"{C.algo_name(alg)} settings fixed: " + ", ".join(f"{k}={v}" for k, v in h["fixed"].items()))
        if h.get("search_space"):
            lines.append(f"{C.algo_name(alg)} search values: " + "; ".join(f"{k} ∈ {v}" for k, v in h["search_space"].items()))
    return {"parent_run_id": ctx.run.get("parent_run_id"), "changes": lines or ["No overrides — this run repeats the automatic choices."]}


# =============================================================== M3 view

def _m3_card(d, outliers, train_rows):
    col = d.get("column")
    action = d.get("action")
    ex = d.get("explanation") or {}
    facts = []
    obs = d.get("observed") or {}
    if d.get("data_type"):
        facts.append({"label": "Detected as", "value": str(d["data_type"]).replace("_", " ")})
    miss = d.get("missing_plan") or {}
    mc = obs.get("missing_count", miss.get("missing_count"))
    if mc is not None:
        mp = obs.get("missing_percent", d.get("missing_ratio", 0) * 100 if d.get("missing_ratio") is not None else None)
        facts.append({"label": "Missing values", "value": f"{int(mc):,}" + (f" ({float(mp):.1f}%)" if mp is not None else "")})
    if obs.get("unique_count") is not None:
        facts.append({"label": "Distinct values", "value": f"{int(obs['unique_count']):,}"})
    if action == "use":
        if miss.get("action") == "impute":
            method = str(miss.get("method") or "").replace("_", " ")
            facts.append({"label": "Missing-value fix", "value": f"Filled using {method}" + (" (and a flag marks which rows were filled)" if miss.get("indicator") else "")})
        elif miss:
            facts.append({"label": "Missing-value fix", "value": "Not needed"})
        enc = d.get("encoding_plan") or {}
        if enc.get("method"):
            facts.append({"label": "Turned into numbers by", "value": {"OneHotEncoder": "separate yes/no columns", "OrdinalEncoder": "ordered numbers (1, 2, 3…)", "FrequencyEncoder": "how common each value is"}.get(enc["method"], enc["method"].replace("Encoder", " encoding"))})
        o = outliers.get(col)
        if o:
            facts.append({"label": "Outliers", "value": f"{o.get('train_values_capped', 0)} capped to [{num(o.get('lower'))}, {num(o.get('upper'))}]"})
        elif d.get("outlier_treatment") is None and d.get("data_type") == "numeric":
            facts.append({"label": "Outliers", "value": "None needing treatment"})
        tone, text = "success", "Used"
    elif d.get("category") == "target":
        tone, text = "info", "Target"
    else:
        tone, text = "muted", "Excluded"
    paras = [ex.get("why"), ex.get("what_changed")]
    if ex.get("modeling_effect") and action == "use":
        paras.append(f"Effect on modelling: {ex['modeling_effect']}")
    return {"title": col, "badge": badge(text, tone), "facts": facts, "paragraphs": [p for p in paras if p]}


def build_m3(ctx: Context):
    r = ctx.pre_report
    if not ctx.pre:
        return _not_ready("M3")
    s = r.get("summary") or {}
    ov = r.get("dataset_overview") or {}
    decisions = r.get("column_decisions") or []
    outliers = r.get("outliers") or {}
    used = [d for d in decisions if d.get("action") == "use"]
    excluded = [d for d in decisions if d.get("action") == "exclude" and d.get("category") != "target"]
    imputed = [d for d in used if (d.get("missing_plan") or {}).get("action") == "impute"]
    encoded = [d for d in used if d.get("encoding_plan")]
    stats = [
        stat("Rows", f"{s.get('original_rows', ov.get('total_rows', 0)):,}", "in the original file"),
        stat("Columns", f"{ov.get('total_columns', len(decisions)):,}", f"{len(used)} used as inputs"),
        stat("Missing cells", f"{ov.get('missing_cells', 0):,}", f"{len(imputed)} column(s) repaired"),
        stat("Outlier columns", f"{s.get('outlier_columns_treated', 0)}", f"{s.get('outlier_values_capped_train', 0)} values capped"),
        stat("Train / test rows", f"{s.get('train_rows', 0):,} / {s.get('test_rows', 0):,}", pct((r.get('split') or {}).get('test_size'), 0) + " held out"),
    ]
    headline = (
        f"Of the {plural(len(decisions), 'column')} in {ctx.dataset_name}, {len(used)} were prepared as model inputs, "
        f"{len(excluded)} were left out and “{ctx.target}” was kept aside as the target."
    )
    sections = []
    # overall narrative
    paras = [
        f"Before any model can learn, the data has to be clean and numeric. Starting from {plural(s.get('original_rows', 0), 'row')}, "
        f"{plural(s.get('missing_target_rows_removed', 0), 'row')} had no target value and {plural(s.get('duplicate_rows_removed', 0), 'duplicate row')} "
        f"{'was' if s.get('duplicate_rows_removed', 0) == 1 else 'were'} removed, leaving {plural(s.get('after_cleaning', 0), 'row')}.",
        f"The data was then split into {plural(s.get('train_rows', 0), 'training row')} (used to learn) and {plural(s.get('test_rows', 0), 'test row')} "
        f"(kept sealed until the final evaluation). Anything the system had to work out from the data (for example the typical value used to fill a gap) was calculated from the training rows only. That keeps the test rows a fair, untouched exam.",
    ]
    if imputed:
        paras.append(f"Missing values were found in {join_list([d['column'] for d in imputed])}; each was repaired using a method chosen for that column (see the column cards below).")
    else:
        paras.append("No input column had missing values that needed repairing.")
    sections.append(B_text("What happened in this stage", paras))
    if r.get("warnings"):
        sections.append(B_callout("warn", "Things to be aware of", " ".join(w.get("message", "") for w in r["warnings"])))
    # column cards
    cards = [_m3_card(d, outliers, None) for d in decisions if d.get("category") != "target"]
    target_d = next((d for d in decisions if d.get("category") == "target"), None)
    if target_d:
        cards.insert(0, _m3_card(target_d, outliers, None))
    sections.append(B_cards("Column-by-column decisions", cards,
                            "Each card explains what was done to one column and why."))
    # outlier general description
    if outliers:
        rows = [{"column": k, "lower": num(v.get("lower")), "upper": num(v.get("upper")),
                 "train": f"{v.get('train_values_capped', 0):,}", "test": f"{v.get('test_values_capped', 0):,}"} for k, v in outliers.items()]
        sections.append(B_table("Outlier handling", [
            {"key": "column", "label": "Column"}, {"key": "lower", "label": "Lower limit"}, {"key": "upper", "label": "Upper limit"},
            {"key": "train", "label": "Training values capped"}, {"key": "test", "label": "Test values capped"}], rows,
            note="Extreme values were pulled back to a sensible limit instead of deleting the row, so no rows were lost. The limits come from the middle half of the training values, stretched by 1.5 times its width."))
    else:
        sections.append(B_callout("info", "Outliers", "No column had extreme values that needed capping."))
    tr = r.get("transformations") or {}
    method_rows = []
    if tr.get("missing_values"):
        mv = tr["missing_values"]
        method_rows.append({"area": "Missing numbers", "rule": "Gaps in number columns are filled with a typical value: the average, or the middle value when a few extreme numbers would distort the average."})
        method_rows.append({"area": "Missing categories", "rule": "Gaps in text columns are filled with the most common value when only a few are missing; otherwise “Missing” becomes its own category."})
    if tr.get("encoding"):
        method_rows.append({"area": "Text columns", "rule": "Categories with no natural order (like city names) become separate yes/no columns. Ordered ones (like low / medium / high) become numbers 1, 2, 3. Columns with very many different values are replaced by how common each value is."})
    if tr.get("scaling"):
        method_rows.append({"area": "Scaling", "rule": "Two versions of the numbers are prepared (original and put on a common scale). Some models work better when every column has a similar range, so each model later uses the version it prefers."})
    sections.append(B_table("Techniques used in this stage", [{"key": "area", "label": "Area"}, {"key": "rule", "label": "Rule applied"}], method_rows))
    downloads = [
        _dl(ctx, "pre_log", "Preprocessing log", "A readable record of every decision made in this stage."),
        _dl(ctx, "pre_dataset", "Preprocessed dataset", "The cleaned, encoded dataset the next stages receive."),
    ]
    return view("M3", "Data preprocessing", headline, stats, sections, downloads,
                "Cleaning and preparing the data", ctx)


# =============================================================== M4 view

def _heatmap(ctx: Context, limit=10):
    try:
        path = (ctx.pre.get("artifact_paths") or {}).get("processed_train_plain")
        df = pd.read_csv(path)
        df = df.drop(columns=[c for c in ["__target__"] if c in df.columns])
        num_df = df.select_dtypes(include="number")
        num_df = num_df.loc[:, num_df.nunique() > 1]
        if num_df.shape[1] < 2:
            return None
        keep = list(num_df.var().sort_values(ascending=False).index[:limit]) if False else list(num_df.columns[:limit])
        corr = num_df[keep].corr().round(2).fillna(0)
        return {"type": "heatmap", "title": "How the prepared features relate to each other",
                "labels": list(corr.columns), "matrix": corr.values.tolist(),
                "note": "Each box shows how alike two columns are. Close to 1 or −1 means they say almost the same thing; close to 0 means they are unrelated. Columns that are too alike are candidates for removal."}
    except Exception:
        return None


def build_m4(ctx: Context):
    if not ctx.fe:
        return _not_ready("M4")
    r = ctx.fe_report
    s = r.get("summary") or {}
    expl = r.get("feature_explanations") or []
    final_feats = ctx.final_features()
    final_sel = r.get("final_selection") or {}
    sets = r.get("feature_sets") or []
    created = (r.get("engineering") or {}).get("created") or []
    kept = [e for e in expl if str(e.get("decision", "")).upper() not in {"EXCLUDE", "DROP"}]
    dropped = [e for e in expl if str(e.get("decision", "")).upper() in {"EXCLUDE", "DROP"}]
    stats = [
        stat("Usable columns", str(len(kept)), "passed the checks"),
        stat("Excluded", str(len(dropped)), "columns left out"),
        stat("New features", str(len(created)), "created from existing columns"),
        stat("Column shortlists", str(len(sets)), "tested against each other"),
        stat("Final features", str(len(final_feats)) if final_feats else "—", "used by the final model"),
    ]
    headline = (f"{len(final_feats)} features were used in the final model: {join_list(final_feats, 8)}." if final_feats
                else f"{len(kept)} features passed the safety checks and {len(created)} new feature(s) were created.")
    sections = []
    set_name = final_sel.get("set_name") or next((x.get("name") for x in sets if str(x.get("set_id")) == str(ctx.selected.get("feature_set_id"))), None)
    sections.append(B_text("What happened in this stage", [
        f"A model learns better from a few useful columns than from everything. This stage looked at all {len(expl)} columns and set aside the ones that would only confuse a model: columns that never change, ID numbers and near-copies of other columns. "
        f"It then put together {len(sets)} different shortlists of columns. The next stage tested which shortlist works best; the winner was "
        + (f"the “{set_name}” set." if set_name else "chosen from the evidence."),
        "The test rows played no part in these choices."]))
    if final_feats:
        sections.append(B_callout("success", "Final feature set", f"The fitted model uses {plural(len(final_feats), 'feature')}: {', '.join(final_feats)}."
                                  + (f" Selected set: {set_name}." if set_name else "")))
    selected_set_record = next((x for x in sets if str(x.get("set_id")) == str(ctx.selected.get("feature_set_id"))), None)
    if selected_set_record and (selected_set_record.get("selection") or {}).get("enabled"):
        sections.append(B_callout("info", "How feature selection worked", "The shortlist shown is the starting pool. While testing models, the system also trimmed it automatically, keeping columns that tell the most about the target and dropping near-copies. That trimming was redone from scratch inside every test round, so it never peeked at the answers. The columns the final model actually uses are listed in the model training stage."))
    inc_cards = []
    for e in kept:
        w = e.get("why") or {}
        mem = [k for k, v in (e.get("candidate_membership") or {}).items() if v]
        in_final = e.get("feature") in final_feats if final_feats else None
        inc_cards.append({"title": e.get("feature"), "badge": badge("In final model" if in_final else "Candidate", "success" if in_final else "info"),
                          "facts": [{"label": "Found in sets", "value": ", ".join(mem) or "—"}] +
                                   ([{"label": "Distinct values", "value": f"{int((e.get('evidence') or {}).get('unique_count', 0)):,}"}] if (e.get("evidence") or {}).get("unique_count") is not None else []),
                          "paragraphs": [w.get("why") if isinstance(w, dict) else w, w.get("modeling_effect") if isinstance(w, dict) else None]})
    sections.append(B_cards("Included features and why", inc_cards))
    if dropped:
        exc_cards = []
        for e in dropped:
            w = e.get("why") or {}
            exc_cards.append({"title": e.get("feature"), "badge": badge("Excluded", "muted"), "facts": [],
                              "paragraphs": [w.get("why") if isinstance(w, dict) else w]})
        sections.append(B_cards("Excluded features and why", exc_cards))
    if created:
        sections.append(B_table("New features created", [
            {"key": "name", "label": "Feature"}, {"key": "from", "label": "Built from"}, {"key": "how", "label": "How"}, {"key": "why", "label": "Why"}],
            [{"name": c.get("name"), "from": join_list(c.get("parents") or []), "how": str(c.get("transform") or c.get("operation") or "").replace("_", " "),
              "why": c.get("explanation") or ""} for c in created]))
    rel = (r.get("analysis") or {}).get("target_relevance") or []
    if rel:
        top = sorted(rel, key=lambda x: x.get("mutual_information") or 0, reverse=True)[:10]
        mx = max([x.get("mutual_information") or 0 for x in top] + [1e-9])
        sections.append(B_bars("Which features are most related to the target", [
            {"label": x["feature"], "value": (x.get("mutual_information") or 0) / mx, "display": num(x.get("mutual_information"))} for x in top],
            note="A longer bar means knowing this column tells you more about what you are trying to predict. It is a hint only; the final choice is made by actually testing models."))
    hm = _heatmap(ctx)
    if hm:
        sections.append(hm)
    if sets:
        rows = [{"name": x.get("name"), "count": (f"up to {len(x.get('features') or [])}" if (x.get("selection") or {}).get("enabled") else str(len(x.get("features") or []))), "desc": x.get("description") or "",
                 "chosen": badge("Selected", "success") if str(x.get("set_id")) == str(ctx.selected.get("feature_set_id")) else ""} for x in sets]
        sections.append(B_table("Candidate feature sets compared", [
            {"key": "name", "label": "Set"}, {"key": "count", "label": "Features"}, {"key": "desc", "label": "What it contains"}, {"key": "chosen", "label": ""}], rows))
    if r.get("warnings"):
        sections.append(B_callout("info", "Notes", " ".join(w.get("message", "") for w in r["warnings"])))
    downloads = [
        _dl(ctx, "fe_dataset", "Dataset with engineered features", "Training rows with the generated features."),
        _dl(ctx, "fe_report", "Feature engineering report", "Full record of feature decisions."),
    ]
    return view("M4", "Feature engineering & selection", headline, stats, sections, downloads, "Choosing and creating the features the model learns from", ctx)


# =============================================================== M5 view

def _best_per_algorithm(ctx):
    cands = [c for c in (ctx.m5 or {}).get("candidates", []) if c.get("status") == "success" and c.get("mean_primary") is not None]
    minimize = False  # stored scores are higher-is-better (errors are negated)
    best = {}
    for c in cands:
        a = c["algorithm_id"]
        if a not in best or (c["mean_primary"] < best[a]["mean_primary"] if minimize else c["mean_primary"] > best[a]["mean_primary"]):
            best[a] = c
    return best, minimize


def build_m5(ctx: Context):
    m5 = ctx.m5
    if not m5:
        return _not_ready("M5")
    metric = m5.get("primary_metric")
    base = disp(metric, (m5.get("baseline") or {}).get("mean_primary"))
    best, _ = _best_per_algorithm(ctx)
    lower_better = metric in C.LOWER_IS_BETTER
    ordered = sorted(best.values(), key=lambda c: c["mean_primary"], reverse=True)
    skipped = [e for e in (m5.get("eligible_algorithms") or []) if not e.get("eligible")]
    failed = sorted({c["algorithm_id"] for c in m5.get("candidates", []) if c.get("status") != "success"} - set(best))
    sel = ctx.selected
    final_alg = sel.get("algorithm_id")
    promoted = {c["algorithm_id"] for c in m5.get("candidates", []) if c.get("eligible_for_hpo")}
    stats = [
        stat("Algorithms tested", str(len(best)), f"of {len(best) + len(skipped) + len(failed)} considered"),
        stat("Evaluation metric", C.metric_label(metric), "chosen from your target"),
        stat("Best test score", num(disp(metric, ordered[0]["mean_primary"])) if ordered else "—", C.algo_name(ordered[0]["algorithm_id"]) if ordered else None),
        stat("Do-nothing baseline", num(base), "a model with no learning"),
        stat("Final algorithm", C.algo_name(final_alg) if final_alg else "—", "selected after tuning"),
    ]
    headline = (f"{len(best)} kinds of model were tried on your data and scored the same way. "
                f"{C.algo_name(final_alg)} was chosen." if final_alg else f"{len(best)} kinds of model were tried.")
    sections = [B_text("What happened in this stage", [
        f"Different models suit different data, so instead of guessing, every suitable model was tried. Each one was tested the same way: the training rows are split into {m5.get('cv_plan', {}).get('n_splits', 5) if isinstance(m5.get('cv_plan'), dict) else 5} parts, the model studies all but one part and is scored on the part it has not seen, and this repeats until every part has been the “exam” once. Averaging those scores gives an honest idea of how the model will do on new rows.",
        f"Models are ranked by {C.metric_label(metric)}: {C.metric_about(metric).rstrip('.')}. "
        f"A “do-nothing” model that just guesses scores {num(base)}, so a model only counts if it clearly beats that.",
    ])]
    if ordered:
        vals = [disp(metric, c["mean_primary"]) for c in ordered]
        mx, mn = max(abs(v) for v in vals) or 1, min(abs(v) for v in vals) or 1
        sections.append(B_bars("Test score by algorithm", [
            {"label": C.algo_name(c["algorithm_id"]), "value": (mn / abs(disp(metric, c["mean_primary"])) if lower_better else abs(c["mean_primary"]) / mx), "display": num(disp(metric, c["mean_primary"])),
             "sub": ("Selected" if c["algorithm_id"] == final_alg else "Tuned in next stage" if c["algorithm_id"] in promoted else None)} for c in ordered],
            note=("Lower is better for this metric; the longest bar is the best algorithm." if lower_better else "Higher is better.")))
        rows = []
        for i, c in enumerate(ordered, 1):
            be = c.get("baseline_evidence") or {}
            rows.append({"rank": str(i), "algo": C.algo_name(c["algorithm_id"]), "family": C.algo_family(c["algorithm_id"]),
                         "score": f"{num(disp(metric, c['mean_primary']))} ± {num(c.get('corrected_se'))}",
                         "vs": badge("Beats baseline", "success") if be.get("beats_baseline") else badge("Not clearly better", "warn"),
                         "next": badge("Selected", "success") if c["algorithm_id"] == final_alg else badge("Tuned", "info") if c["algorithm_id"] in promoted else ""})
        sections.append(B_table("Algorithm results", [
            {"key": "rank", "label": "#"}, {"key": "algo", "label": "Algorithm"}, {"key": "family", "label": "Type"},
            {"key": "score", "label": f"{C.metric_label(metric)} (± uncertainty)"}, {"key": "vs", "label": "Vs baseline"}, {"key": "next", "label": "Outcome"}], rows,
            note="Scores are each model's best result across the column shortlists. The ± number shows how much the score moved between test rounds; if two models are within each other's ± range, the gap between them could just be luck."))
    selector_candidates = [c for c in (m5.get("candidates") or []) if c.get("feature_selection_evidence")]
    if selector_candidates:
        selector_rows = []
        for c in sorted(selector_candidates, key=lambda x: (x.get("rank") or 999, x.get("algorithm_id", ""))):
            ev = c.get("feature_selection_evidence") or {}
            selector_rows.append({
                "algorithm": C.algo_name(c.get("algorithm_id")),
                "folds": str(ev.get("successful_folds", 0)),
                "input": str(ev.get("n_input_features", "—")),
                "selected": (f"{ev.get('mean_selected_features')} average" if ev.get("mean_selected_features") is not None else "—"),
                "frequent": ", ".join(
                    f"{item.get('feature')} ({round(float(item.get('selection_frequency', 0)) * 100)}%)"
                    for item in (ev.get("selected_feature_frequency") or [])[:8]
                ) or "—",
                "reduced": badge("Yes", "success") if ev.get("selection_reduced_features") else badge("No", "warn"),
            })
        sections.append(B_table("Feature selection evidence", [
            {"key": "algorithm", "label": "Algorithm"}, {"key": "folds", "label": "Successful folds"},
            {"key": "input", "label": "Input features"}, {"key": "selected", "label": "Features selected"},
            {"key": "frequent", "label": "Most consistently selected"}, {"key": "reduced", "label": "Reduced?"}], selector_rows,
            note="The selector is fitted using each CV training fold only. The number shown is averaged across folds; the final Module 7 model refits the selected recipe on the full training partition."))
    if skipped or failed:
        items = [f"{C.algo_name(e['algorithm_id'])}: {' '.join(e.get('reasons') or [])}" for e in skipped] + [f"{C.algo_name(a)}: could not be fitted on this data." for a in failed]
        sections.append(B_callout("info", "Algorithms not used", " • ".join(items)))
    if final_alg:
        basis = sel.get("selection_basis") or {}
        why = [f"{C.algo_name(final_alg)} — {C.algo_about(final_alg)}"]
        cv_txt = f"After tuning, its {C.metric_label(metric)} in testing was {num(disp(metric, sel.get('cv_score')))}."
        zone = basis.get("tie_zone") or []
        if zone:
            if len(zone) > 1:
                z_rows = []
                for z in zone:
                    z_rows.append({
                        "algo": C.algo_name(z.get("algorithm_id")),
                        "score": f"{num(disp(metric, z.get('cv_score')))} ± {num(z.get('corrected_se'))}",
                        "tier": f"{z.get('complexity_tier')}",
                        "feats": "—" if z.get("n_features") is None else str(z.get("n_features")),
                        "fit": "—" if z.get("fit_seconds_per_fold") is None else f"{z.get('fit_seconds_per_fold'):g}s",
                        "role": badge("Selected", "success") if z.get("is_selected") else (badge("Best score", "info") if z.get("is_best_score") else badge("Tied", "neutral")),
                    })
                sections.append(B_table("Finalists treated as tied", [
                    {"key": "algo", "label": "Algorithm"}, {"key": "score", "label": f"{C.metric_label(metric)} (± uncertainty)"},
                    {"key": "tier", "label": "Complexity tier"}, {"key": "feats", "label": "Input features"},
                    {"key": "fit", "label": "Training time / fold"}, {"key": "role", "label": "Role"}], z_rows,
                    note=(f"The best score was {num(disp(metric, basis.get('best_cv_score')))} ± {num(basis.get('best_corrected_se'))}. Any model scoring {num(disp(metric, basis.get('tie_band_edge')))} or better is within the normal wobble of that score, "
                          "so the system treats these models as tied. “Complexity tier” is a rough rating of how complicated a model is (1 = simplest); models in the same tier are separated by the next rule.")))
            if basis.get("selected_is_best_cv_score"):
                why.append(cv_txt + " That was the highest score among the finalists, so no tie-break was needed.")
            else:
                steps = basis.get("tie_break_steps") or []
                decisive = next((st for st in steps if st.get("decisive")), None)
                reason = {
                    "model complexity tier": "it is a simpler type of model than the others",
                    "number of input features": "the tied models are equally complex, so the one that needs fewer input columns was preferred",
                    "training time per fold": "the tied models are equally complex and use the same number of columns, so the faster one was preferred",
                }.get(decisive.get("criterion") if decisive else "", "everything else was equal, so a fixed alphabetical order decided")
                why.append(cv_txt + " It was not the top scorer. A higher-scoring model exists, but the gap is smaller than the normal wobble in scores, so they count as tied, "
                           f"and {C.algo_name(final_alg)} was chosen because {reason}.")
        else:
            why.append(cv_txt + " " + ("When several finalists scored within the normal wobble of each other, the simpler model was preferred."
                       if basis.get("within_one_se_of_best") else "It had the strongest evidence among the finalists."))
        sections.append(B_callout("success", f"Final algorithm: {C.algo_name(final_alg)}", " ".join(why)))
    return view("M5", "Algorithm selection", headline, stats, sections, [], "Comparing algorithms fairly", ctx)


# =============================================================== M6 view

def _fmt_val(v):
    if v is None:
        return "None (unlimited)"
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def build_m6(ctx: Context):
    m6 = ctx.m6
    if not m6:
        return _not_ready("M6")
    metric = m6.get("primary_metric")
    sel = ctx.selected
    cands = m6.get("candidates") or []
    g = m6.get("guardrails") or {}
    minimize = False  # stored scores are higher-is-better
    total_trials = len(m6.get("trials") or [])
    improved = [c for c in cands if (c.get("tuned_improvement") or 0) > 1e-4]
    n_alg = len({c["algorithm_id"] for c in cands})
    stats = [
        stat("Algorithms tuned", str(n_alg), "the most promising ones"),
        stat("Settings tried", f"{total_trials:,}", "in total"),
        stat("Final test score", num(disp(metric, sel.get("cv_score"))), C.metric_label(metric)),
        stat("Tuning time", f"{float(g.get('elapsed_seconds', 0)):.0f}s", "within the time budget"),
    ]
    headline = (f"The top {n_alg} models were fine-tuned, like adjusting the dials on a machine; {len({c['algorithm_id'] for c in improved})} got measurably better. "
                f"{C.algo_name(sel.get('algorithm_id'))} finished with a {C.metric_label(metric)} of {num(disp(metric, sel.get('cv_score')))} in testing.")
    sections = [B_text("What happened in this stage", [
        "Every model has settings, like dials, that change how it learns. For the top models the system tried many different dial combinations and kept the best one. “Feature recipe” means which shortlist of columns was used.",
        "Only the training rows were used for this; the test rows were never touched."])]
    # HPO stores a candidate per algorithm AND feature recipe. The arbiter may
    # legitimately select a different recipe within its one-SE tie zone.
    # Display the actual selected recipe rather than tagging the algorithm's
    # best-scoring recipe as selected.
    selected_id = sel.get("candidate_id")
    selected_recipe = sel.get("feature_set_id")
    selected_algo = sel.get("algorithm_id")
    rows = []
    for c in sorted(cands, key=lambda x: x.get("mean_primary") if x.get("mean_primary") is not None else float("-inf"), reverse=True):
        before, after = disp(metric, c.get("m5_mean_primary")), disp(metric, c.get("mean_primary"))
        delta = (after - before) if (after is not None and before is not None) else None
        better = delta is not None and (delta < -1e-4 if metric in C.LOWER_IS_BETTER else delta > 1e-4)
        is_selected = (c.get("candidate_id") == selected_id) if selected_id else (
            c.get("algorithm_id") == selected_algo and c.get("feature_set_id") == selected_recipe
        )
        rows.append({
            "algo": C.algo_name(c.get("algorithm_id")),
            "recipe": str(c.get("feature_set_id") or "Default"),
            "before": num(before), "after": num(after),
            "change": badge(("+" if (delta or 0) >= 0 else "") + num(delta, 4), "success" if better else "neutral"),
            "trials": str(c.get("trials_evaluated", "—")),
            "final": badge("Selected for training", "success") if is_selected else "",
        })
    sections.append(B_table(f"{C.metric_label(metric)} before and after tuning — by feature recipe", [
        {"key": "algo", "label": "Algorithm"}, {"key": "recipe", "label": "Feature recipe"},
        {"key": "before", "label": "Before tuning"}, {"key": "after", "label": "After tuning"},
        {"key": "change", "label": "Change"}, {"key": "trials", "label": "Trials for recipe"},
        {"key": "final", "label": "Final decision"}], rows,
        note=(f"{total_trials} combinations were tried in total, across all column shortlists. "
              "The top-scoring row is not always the one chosen: if several are tied within the normal wobble of the scores, the system prefers the simpler one. "
              "Compare scores only within the same recipe.")))
    sel_c = next((c for c in cands if c.get("candidate_id") == sel.get("candidate_id")), None) or next(
        (c for c in cands if c.get("algorithm_id") == sel.get("algorithm_id") and c.get("feature_set_id") == sel.get("feature_set_id")), None)
    if sel_c is not None and abs(sel_c.get("tuned_improvement") or 0) <= 1e-4 and total_trials > 1:
        sections.append(B_callout("info", f"Why are {C.algo_name(sel.get('algorithm_id'))}'s settings unchanged?",
                                  "The system tried other dial settings for this model, but none scored better than the ready-made starting settings, so those were kept. "
                                  "That is a normal result: it means the starting settings already suited your data."))
    if cands and not improved:
        sections.append(B_callout("info", "Tuning made little difference", "None of the algorithms improved noticeably after tuning. That is common on smaller or simpler datasets and means the defaults were already well suited."))
    params = sel.get("hyperparameters") or {}
    if params:
        sections.append(B_table(f"Final settings for {C.algo_name(sel.get('algorithm_id'))}", [
            {"key": "name", "label": "Setting"}, {"key": "value", "label": "Value"}, {"key": "meaning", "label": "What it controls"}],
            [{"name": k.replace("_", " "), "value": _fmt_val(v), "meaning": C.PARAMETERS.get(k, "")} for k, v in params.items()],
            note="These are the settings the final model was trained with."))
    return view("M6", "Hyperparameter optimisation", headline, stats, sections, [], "Tuning the settings of the best algorithms", ctx)


# =============================================================== M7 view

def build_m7(ctx: Context):
    m7 = ctx.m7
    if not m7:
        return _not_ready("M7")
    s = ctx.pre_report.get("summary") or {}
    feats = ctx.final_features()
    sel = ctx.selected
    stats = [
        stat("Training rows", f"{m7.get('n_training_rows', 0):,}", "the model learned from these"),
        stat("Test rows", f"{s.get('test_rows', 0):,}", "kept sealed until evaluation"),
        stat("Algorithm", C.algo_name(m7.get("algorithm_id"))),
        stat("Inputs to the model", str(len(m7.get("feature_names") or [])), "after preparing the columns"),
    ]
    headline = (f"{C.algo_name(m7.get('algorithm_id'))} was trained on {plural(m7.get('n_training_rows', 0), 'training row')} "
                f"using {plural(len(feats), 'feature')}.")
    sections = [
        B_text("What happened in this stage", [
            f"The chosen algorithm, feature set and tuned settings were combined into one final model. It was fitted on the {plural(m7.get('n_training_rows', 0), 'training row')} "
            f"({pct(1 - (ctx.pre_report.get('split') or {}).get('test_size', 0.2), 0)} of the data). The remaining {plural(s.get('test_rows', 0), 'row')} were not used in any way.",
            f"The cleaning and column-preparation steps from the earlier stages were saved together with the model, so any new data you predict on is prepared in exactly the same way."]),
        B_kv("Final model", [
            {"label": "Algorithm", "value": C.algo_name(m7.get("algorithm_id")), "hint": C.algo_about(m7.get("algorithm_id"))},
            {"label": "Features used", "value": join_list(feats, 10)},
            {"label": "Score during testing", "value": f"{num(disp(m7.get('primary_metric'), m7.get('cv_score')))} ({C.metric_label(m7.get('primary_metric'))})"},
            {"label": "Data preparation", "value": "Scaled data" if m7.get("profile") == "scaled" else "Unscaled data"}]),
        B_table("Settings used", [{"key": "name", "label": "Setting"}, {"key": "value", "label": "Value"}, {"key": "meaning", "label": "What it controls"}],
                [{"name": k.replace("_", " "), "value": _fmt_val(v), "meaning": C.PARAMETERS.get(k, "")} for k, v in (m7.get("hyperparameters") or {}).items()]),
    ]
    downloads = [_dl(ctx, "model", "Download trained model", "The fitted model and its preparation steps, with usage notes.")]
    return view("M7", "Model training", headline, stats, sections, downloads, "Training the final model", ctx)


# =============================================================== M8 view

def metric_meaning(task, key, test_val, n_test, ctx=None):
    if test_val is None:
        return ""
    if key == "accuracy":
        return f"About {int(round(test_val * 100))} of every 100 unseen rows were predicted correctly."
    if key == "precision":
        return f"When the model predicted “{ctx.positive_label() if ctx and ctx.positive_label() else 'positive'}”, it was right {pct(test_val, 0)} of the time."
    if key == "recall":
        return f"It found {pct(test_val, 0)} of all real “{ctx.positive_label() if ctx and ctx.positive_label() else 'positive'}” cases."
    if key == "roc_auc":
        return f"Given one positive and one negative case, the model ranks the positive higher {pct(test_val, 0)} of the time."
    if key == "r2":
        return f"The model explains about {pct(max(test_val, 0), 0)} of the variation in the target."
    return C.metric_about(key)


def _generalisation_sentence(task, metric, train_v, test_v):
    if train_v is None or test_v is None:
        return None
    lower = metric in C.LOWER_IS_BETTER
    gap = (test_v - train_v) if lower else (train_v - test_v)
    rel = abs(gap)
    if gap <= 0.02 + 0.0 * rel:
        return ("Performance on unseen rows is about the same as on the training rows, so the model generalises well and is not simply memorising the training data.")
    if gap <= 0.08:
        return ("Performance on unseen rows is slightly lower than on the training rows. This small gap is normal and not a concern.")
    return ("Performance on unseen rows is noticeably lower than on the training rows. The model may be over-fitting (memorising details of the training data), so treat the test scores as the realistic expectation.")


def build_m8(ctx: Context):
    r = ctx.m8
    if not r:
        return _not_ready("M8")
    task = ctx.task
    tm, trm = r.get("test_metrics") or {}, r.get("train_metrics") or {}
    n_test = (r.get("model") or {}).get("n_test_rows")
    primary = (r.get("model") or {}).get("primary_metric")
    cv = (r.get("model") or {}).get("cv_score")
    keys = [k for k in (["accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc", "average_precision", "log_loss"] if task == "classification"
                        else ["r2", "rmse", "mae"]) if k in tm] + [k for k in tm if k not in (["accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc", "average_precision", "log_loss"] if task == "classification" else ["r2", "rmse", "mae"])]
    rows = []
    for k in keys:
        rows.append({"metric": C.metric_label(k), "train": num(trm.get(k)), "cv": num(disp(primary, cv)) if k == primary else "—", "test": num(tm.get(k)),
                     "meaning": metric_meaning(task, k, tm.get(k), n_test, ctx)})
    hero_key = "accuracy" if task == "classification" and "accuracy" in tm else ("r2" if "r2" in tm else (keys[0] if keys else None))
    stats = [stat("Unseen test rows", f"{n_test:,}" if n_test else "—", "never used for training or selection")]
    if hero_key:
        stats.insert(0, stat(C.metric_label(hero_key), pct(tm[hero_key]) if hero_key in {"accuracy", "r2"} and hero_key == "accuracy" else num(tm[hero_key]), "on the test rows"))
    if primary and primary in tm and primary != hero_key:
        stats.append(stat(C.metric_label(primary), num(tm[primary]), "main ranking metric"))
    headline = (f"On {plural(n_test, 'row')} the model had never seen, it reached {C.metric_label(hero_key)} of "
                f"{pct(tm[hero_key]) if hero_key == 'accuracy' else num(tm[hero_key])}." if hero_key else "Final evaluation completed.")
    sections = [B_text("What happened in this stage", [
        f"The final model was scored once on {plural(n_test, 'row')} that were locked away at the very start. They played no part in cleaning, choosing columns, choosing the model or tuning it, so the result is an honest estimate of how it will behave on new data.",
        _generalisation_sentence(task, primary, trm.get(primary), tm.get(primary))])]
    sections.append(B_table("Performance", [
        {"key": "metric", "label": "Measure"}, {"key": "train", "label": "Training rows"}, {"key": "cv", "label": "During testing"},
        {"key": "test", "label": "Unseen test rows"}, {"key": "meaning", "label": "In plain words"}], rows,
        note="Training scores show how well the model learned; the “during testing” score is what was used to choose it; the unseen-rows score is the realistic expectation."))
    cm = r.get("confusion_matrix")
    if cm and task == "classification":
        labels = r.get("class_labels") or [str(i) for i in range(len(cm))]
        correct = sum(cm[i][i] for i in range(len(cm)))
        total = sum(sum(x) for x in cm)
        sections.append({"type": "confusion", "title": "Where the model was right and wrong", "labels": labels, "matrix": cm,
                         "note": f"Rows are the real classes and columns are the model's predictions. {correct} of {total} test rows (the diagonal) were predicted correctly."})
    if task == "regression" and r.get("residual_summary"):
        rs = r["residual_summary"]
        sections.append(B_callout("info", "Size of the errors", f"On average the predictions were off by {num(abs(rs.get('mean')))} with a spread of ±{num(rs.get('std'))}; the largest miss was {num(max(abs(rs.get('minimum', 0)), abs(rs.get('maximum', 0))))}."))
    downloads = [
        _dl(ctx, "report_txt", "Evaluation report (text)", "A readable summary of the evaluation."),
    ]
    return view("M8", "Evaluation", headline, stats, sections, downloads, "Measuring the final model on unseen data", ctx)


# ============================================================ pipeline overview

def _not_ready(stage):
    return {"stage": stage, "title": dict((s[0], s[1]) for s in C.STAGES).get(stage, stage), "subtitle": None,
            "headline": "This stage has not produced results yet.", "stats": [], "sections": [
                B_callout("info", "Not available yet", "Results for this stage will appear once the run reaches it.")], "downloads": [], "guided_changes": None}


BUILDERS = {"M3": build_m3, "M4": build_m4, "M5": build_m5, "M6": build_m6, "M7": build_m7, "M8": build_m8}


def stage_view(run_id: str, stage: str):
    stage = stage.upper().replace("M6.5", "M6")
    if stage not in BUILDERS:
        raise ValueError("STAGE_UNKNOWN: Unknown pipeline stage.")
    return BUILDERS[stage](Context(run_id))


def _card_summary(stage, ctx: Context):
    try:
        if stage == "M3":
            s = ctx.pre_report.get("summary") or {}
            used = int(s.get("used_features", 0) or 0)
            total = int(s.get("input_features", 0) or 0)
            missing = int(s.get("missing_values_handled", 0) or 0)
            capped = int(s.get("outlier_values_capped_train", 0) or 0)
            return (f"{used} of {total} input columns were retained. M3 imputed {missing:,} missing cells "
                    f"and capped {capped:,} training-partition outlier values (counts are preprocessing operations, not unique rows).")
        if stage == "M4":
            f = ctx.final_features()
            created = (ctx.fe_report.get("engineering") or {}).get("created") or []
            n_new = len(created)
            model_cols = len(f)
            engineered = plural(n_new, "source feature")
            return (f"The final model uses {plural(model_cols, 'transformed input column')} after encoding/selection; "
                    f"M4 created {engineered} through feature engineering. Encoded columns are not counted as newly engineered source features.")
        if stage == "M5":
            best, _ = _best_per_algorithm(ctx)
            count = len(best)
            return f"{plural(count, 'algorithm')} compared; {C.algo_name(ctx.selected.get('algorithm_id'))} selected."
        if stage == "M6":
            count = len({c['algorithm_id'] for c in ((ctx.m6 or {}).get('candidates') or [])})
            trials = len((ctx.m6 or {}).get('trials') or [])
            return f"{plural(count, 'algorithm')} tuned across {plural(trials, 'setting combination')}."
        if stage == "M7":
            return f"{C.algo_name((ctx.m7 or {}).get('algorithm_id'))} trained on {(ctx.m7 or {}).get('n_training_rows', 0):,} rows."
        if stage == "M8":
            tm = (ctx.m8 or {}).get("test_metrics") or {}
            k = "accuracy" if "accuracy" in tm else "r2" if "r2" in tm else None
            return f"{C.metric_label(k)} {pct(tm[k]) if k == 'accuracy' else num(tm[k])} on unseen data." if k else "Evaluated on unseen data."
    except Exception:
        pass
    return None


def pipeline_overview(run_id: str):
    ctx = Context(run_id)
    cards = []
    for sid, title, about in C.STAGES:
        status = _stage_status(ctx.run, sid)
        cards.append({"stage": sid, "title": title, "about": about, "status": status,
                      "summary": _card_summary(sid, ctx) if status == "completed" else None})
    return {"run_id": run_id, "mode": ctx.run.get("mode"), "status": ctx.run.get("status"),
            "dataset_name": ctx.dataset_name, "dataset_id": ctx.run.get("dataset_id"), "target": ctx.target,
            "cards": cards, "guided_changes": _guided_summary(ctx), "parent_run_id": ctx.run.get("parent_run_id")}



# ============================================================ plain-words intros

def plain_intro(stage, ctx):
    """Two or three everyday sentences that say what a stage did, from this run's evidence."""
    try:
        if stage == "M3" and ctx.pre:
            s = ctx.pre_report.get("summary") or {}
            decisions = ctx.pre_report.get("column_decisions") or []
            used = [d for d in decisions if d.get("action") == "use"]
            imputed = [d for d in used if (d.get("missing_plan") or {}).get("action") == "impute"]
            parts = [f"Your table was tidied so a model can read it. {len(used)} columns were kept as inputs"]
            parts[0] += f" and “{ctx.target}” was set aside as the thing to predict."
            if imputed:
                parts.append(f"Gaps in {join_list([d['column'] for d in imputed], 4)} were filled with sensible values.")
            parts.append(f"Text was turned into numbers, extreme values were softened, and about {pct((ctx.pre_report.get('split') or {}).get('test_size'), 0)} of the rows were locked away as a final exam the model never sees until the end.")
            return " ".join(parts)
        if stage == "M4" and ctx.fe:
            feats = ctx.final_features()
            created = (ctx.fe_report.get("engineering") or {}).get("created") or []
            txt = "The system chose which columns to give the model, because a few useful columns beat a crowd of unhelpful ones."
            if feats:
                txt += f" The final model uses {plural(len(feats), 'column')}: {join_list(feats, 6)}."
            if created:
                txt += f" {plural(len(created), 'new column')} {'was' if len(created) == 1 else 'were'} also built from existing ones."
            return txt
        if stage == "M5" and ctx.m5:
            best, _ = _best_per_algorithm(ctx)
            ordered = sorted(best.values(), key=lambda c: c["mean_primary"], reverse=True)
            final_alg = ctx.selected.get("algorithm_id")
            basis = ctx.selected.get("selection_basis") or {}
            if not ordered:
                return None
            txt = f"{plural(len(best), 'kind')} of model {'was' if len(best) == 1 else 'were'} tried and each was scored the same way, like students sitting the same exam."
            top_alg = ordered[0]["algorithm_id"]
            if final_alg and final_alg == top_alg:
                txt += f" {C.algo_name(final_alg)} scored highest and was chosen."
            elif final_alg:
                txt += (f" {C.algo_name(top_alg)} scored a little higher, but the gap was smaller than the normal wobble in scores, so it was treated as a tie and "
                        f"{C.algo_name(final_alg)} was chosen using the tie-break rules explained below." if basis.get("within_one_se_of_best") else f" {C.algo_name(final_alg)} was chosen.")
            return txt
        if stage == "M6" and ctx.m6:
            sel = ctx.selected
            return (f"The best models were fine-tuned by trying many combinations of their settings. {C.algo_name(sel.get('algorithm_id'))} ended up as the final choice. "
                    "If its settings did not change, that simply means nothing beat the ready-made settings.")
        if stage == "M7" and ctx.m7:
            return (f"The chosen model was trained for real on {plural((ctx.m7 or {}).get('n_training_rows', 0), 'row')}. "
                    "The cleaning steps were saved with it so new data can be handled the same way.")
        if stage == "M8" and ctx.m8:
            tm = ctx.m8.get("test_metrics") or {}
            n_test = (ctx.m8.get("model") or {}).get("n_test_rows")
            if "accuracy" in tm:
                return f"The model was tested on {plural(n_test, 'row')} it had never seen. It got about {int(round(tm['accuracy'] * 100))} out of every 100 right."
            if "r2" in tm:
                return (f"The model was tested on {plural(n_test, 'row')} it had never seen. It can explain about {pct(max(tm['r2'], 0), 0)} of the ups and downs in “{ctx.target}”; "
                        "the rest comes from things the data does not capture.")
    except Exception:
        return None
    return None

# ================================================================== results

def _effect_sentence(ctx: Context, feature: str, train: pd.DataFrame, positive):
    """Evidence-based description of how one original column relates to the target."""
    target = ctx.target
    if train is None or feature not in train.columns or target not in train.columns:
        return None
    s = train[feature]
    y = train[target]
    task = ctx.task
    try:
        low_card = s.nunique(dropna=True) <= 8
        numeric = pd.api.types.is_numeric_dtype(s)
        if task == "classification":
            multi = y.nunique(dropna=True) > 2
            if multi:
                return None
            pos = positive if positive is not None else str(sorted(y.dropna().astype(str).unique())[-1])
            ypos = (y.astype(str) == str(pos)).astype(int)
            if low_card:
                g = pd.DataFrame({"g": s.astype(str), "y": ypos}).groupby("g")["y"].agg(["mean", "count"]).reset_index()
                g = g[g["count"] >= max(5, int(0.02 * len(train)))].sort_values("mean")
                if len(g) < 2:
                    return None
                lo, hi = g.iloc[0], g.iloc[-1]
                return (f"Among training rows with {feature} = “{hi['g']}”, {pct(hi['mean'])} had {target} = “{pos}” ({int(hi['count']):,} rows), "
                        f"compared with {pct(lo['mean'])} of rows with {feature} = “{lo['g']}” ({int(lo['count']):,} rows).")
            if numeric:
                numeric_values = pd.to_numeric(s, errors="coerce")
                q = pd.qcut(numeric_values, q=4, duplicates="drop")
                grouped = pd.DataFrame({"g": q, "y": ypos}).dropna(subset=["g"])
                g = grouped.groupby("g", observed=True)["y"].agg(["mean", "count"]).reset_index()
                if len(g) < 2:
                    return None
                first, last = g.iloc[0], g.iloc[-1]
                lo_edge, hi_edge = first["g"].right, last["g"].left
                missing_mask = numeric_values.isna()
                missing_rate = ypos[missing_mask].mean() if missing_mask.any() else None
                text = (f"Among training rows in the lowest Age quartile (values up to {num(lo_edge, 2)}), "
                        f"{pct(first['mean'])} had {target} = “{pos}”; in the highest quartile (above {num(hi_edge, 2)}), "
                        f"{pct(last['mean'])} did.")
                if missing_rate is not None:
                    text += f" Rows with missing {feature} had an observed rate of {pct(missing_rate)}."
                return text.replace("Age quartile", f"{feature} quartile")
        else:
            yn = pd.to_numeric(y, errors="coerce")
            if numeric and not low_card:
                pair = pd.DataFrame({"x": pd.to_numeric(s, errors="coerce"), "y": yn}).dropna()
                if len(pair) > 10:
                    corr = pair["x"].corr(pair["y"])
                    if np.isfinite(corr):
                        direction = "higher" if corr > 0 else "lower"
                        strength = "strongly" if abs(corr) >= 0.6 else "moderately" if abs(corr) >= 0.3 else "weakly"
                        return f"In the training data, higher {feature} values are {strength} associated with {direction} {target} values (correlation {corr:.2f})."
            elif low_card:
                g = pd.DataFrame({"g": s.astype(str), "y": yn}).dropna().groupby("g")["y"].agg(["mean", "count"]).reset_index()
                g = g[g["count"] >= max(5, int(0.02 * len(train)))].sort_values("mean")
                if len(g) >= 2:
                    return (f"In the training data, the average {target} was {num(g.iloc[-1]['mean'])} for {feature} = “{g.iloc[-1]['g']}” "
                            f"versus {num(g.iloc[0]['mean'])} for “{g.iloc[0]['g']}”.")
    except Exception:
        return None
    return None


_STORY_CACHE: dict = {}


def _model_story(ctx: Context, run_id: str, drivers: list):
    """Plain-language story of what the model learned (None if it cannot be built)."""
    if run_id in _STORY_CACHE:
        return _STORY_CACHE[run_id]
    story = _model_story_uncached(ctx, run_id, drivers)
    if story is not None:
        _STORY_CACHE[run_id] = story
    return story


def _model_story_uncached(ctx: Context, run_id: str, drivers: list):
    try:
        if ctx.task not in {"classification", "regression"} or not drivers:
            return None
        from app.services.final_model_service import get_prediction_schema, predict_new_data
        from app.explain.story import build_story
        classes = (ctx.m8 or {}).get("class_labels") or []
        if ctx.task == "classification" and len(classes) != 2:
            return None  # multi-class: the per-feature descriptions above still apply
        train = ctx.train_raw()
        required = list(get_prediction_schema(run_id).get("required_columns") or [])
        if train is None or any(c not in train.columns for c in required):
            return None
        positive = ctx.positive_label()

        def predict_score(frame):
            out = predict_new_data(run_id, frame)["predictions"]
            if ctx.task == "regression":
                return np.array([float(r["prediction"]) for r in out])
            vals = []
            for r in out:
                probs = r.get("probabilities")
                if probs:
                    key = positive if positive in probs else sorted(probs)[-1]
                    vals.append(float(probs[key]))
                else:
                    vals.append(1.0 if str(r["prediction"]) == str(positive) else 0.0)
            return np.array(vals)

        return build_story(train=train, required_columns=required,
                           importance=[{"feature": d["feature"], "share": d["share"]} for d in drivers],
                           task=ctx.task, target=ctx.target, positive_label=positive, predict_score=predict_score)
    except Exception:
        return None


def results_view(run_id: str):
    ctx = Context(run_id)
    r = ctx.m8
    if not r or not ctx.m7:
        raise ValueError("RESULTS_NOT_READY: Final results are not ready.")
    task = ctx.task
    model = r.get("model") or {}
    alg = model.get("algorithm_id")
    tm, trm = r.get("test_metrics") or {}, r.get("train_metrics") or {}
    primary = model.get("primary_metric")
    n_test = model.get("n_test_rows")
    feats = ctx.final_features()
    train = ctx.train_raw()
    positive = ctx.positive_label()

    hero_key = "accuracy" if task == "classification" and "accuracy" in tm else ("r2" if "r2" in tm else primary)
    hero_val = tm.get(hero_key)
    headline = (f"{C.algo_name(alg)} predicts “{ctx.target}” with {pct(hero_val)} accuracy on rows it had never seen." if hero_key == "accuracy"
                else f"{C.algo_name(alg)} predicts “{ctx.target}” with an {C.metric_label(hero_key)} of {num(hero_val)} on rows it had never seen.")

    metrics = []
    for k in (["accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc", "average_precision", "log_loss"] if task == "classification" else ["r2", "rmse", "mae"]):
        if k in tm:
            metrics.append({"key": k, "label": C.metric_label(k), "train": trm.get(k), "test": tm.get(k), "meaning": metric_meaning(task, k, tm.get(k), n_test, ctx),
                            "lower_is_better": k in C.LOWER_IS_BETTER})
    # drivers
    imp = (r.get("importance") or {})
    shap_items = ((r.get("shap") or {}).get("feature_importance") or [])
    drivers = []
    for item in (imp.get("by_source") or [])[:8]:
        share = item.get("share", 0)
        drivers.append({"feature": item["feature"], "share": share,
                        "effect": _effect_sentence(ctx, item["feature"], train, positive) if share >= 0.03 else
                                  "Little influence on the model's predictions in this dataset."})
    top = drivers[0]["feature"] if drivers else None
    driver_summary = None
    if drivers:
        lead = [d for d in drivers if d["share"] >= 0.15][:3] or drivers[:1]
        driver_summary = (f"{join_list([d['feature'] for d in lead])} {'was' if len(lead) == 1 else 'were'} the most influential feature{'s' if len(lead) > 1 else ''} in this model — "
                          f"together responsible for {pct(sum(d['share'] for d in lead), 0)} of the measured influence.")
    # reading of performance
    reading = [_generalisation_sentence(task, primary, trm.get(primary), tm.get(primary))]
    if task == "classification" and ctx.pre_report.get("target_distribution"):
        classes = (ctx.pre_report["target_distribution"] or {}).get("classes") or []
        if classes:
            major = max(classes, key=lambda c: c.get("percent", 0))
            reading.append(f"For context, always guessing the most common outcome ({ctx.target} = “{major['label']}”, {major['percent']:.1f}% of rows) would be right {major['percent']:.1f}% of the time"
                           + (f"; the model reached {pct(tm.get('accuracy'))}." if "accuracy" in tm else "."))
    if task == "regression" and ctx.raw_frame() is not None:
        y = pd.to_numeric(ctx.raw_frame()[ctx.target], errors="coerce")
        if "rmse" in tm and y.std() > 0:
            reading.append(f"The target has a typical spread (standard deviation) of {num(y.std())}; the model's typical error of {num(tm['rmse'])} is {pct(tm['rmse'] / y.std(), 0)} of that spread.")
    cm = r.get("confusion_matrix")
    params = [{"name": k.replace("_", " "), "value": _fmt_val(v), "meaning": C.PARAMETERS.get(k, "")} for k, v in (model.get("hyperparameters") or {}).items()]
    insights = []
    for ins in (r.get("insights") or []):
        if ins.get("kind") == "dataset":
            insights.append({"title": ins.get("title"), "finding": ins.get("finding"), "caveat": ins.get("interpretation")})
    pipeline = [{"stage": c["stage"], "title": c["title"], "summary": c["summary"]} for c in pipeline_overview(run_id)["cards"] if c.get("summary")]
    return {
        "run_id": run_id, "mode": ctx.run.get("mode"), "parent_run_id": ctx.run.get("parent_run_id"),
        "dataset_name": ctx.dataset_name, "dataset_id": ctx.run.get("dataset_id"), "target": ctx.target, "task": task,
        "task_label": ("Classification" if task == "classification" else "Regression") + (" (two classes)" if task == "classification" and len((r.get("class_labels") or [])) == 2 else ""),
        "headline": headline,
        "model": {"name": C.algo_name(alg), "family": C.algo_family(alg), "about": C.algo_about(alg), "features": feats, "n_features": len(feats),
                  "parameters": params, "profile": ctx.m7.get("profile")},
        "hero": {"label": C.metric_label(hero_key), "value": hero_val, "display": pct(hero_val) if hero_key == "accuracy" else num(hero_val),
                 "meaning": metric_meaning(task, hero_key, hero_val, n_test, ctx)},
        "split": r.get("split") or {"n_test": n_test},
        "metrics": metrics, "performance_reading": [x for x in reading if x],
        "confusion": {"labels": r.get("class_labels"), "matrix": cm} if cm else None,
        "drivers": {"method": "Permutation importance on unseen rows" if imp.get("status") == "completed" else None, "summary": driver_summary, "items": drivers,
                    "note": "Influence describes how much the model relies on a feature. It shows association in this dataset, not that the feature causes the outcome."},
        "insights": insights, "pipeline": pipeline,
        "story": _model_story(ctx, run_id, drivers),
        "guided_changes": _guided_summary(ctx),
        "limitations": [
            "Influence and group differences are patterns in this dataset; they do not prove cause and effect.",
            f"Test scores are estimates from {plural(n_test, 'held-out row')} and may differ on future data.",
            "The model is only reliable for data that looks like the data it was trained on."],
    }


def comparison_view(run_id: str):
    """Compare a Guided run with its parent Automatic run (or siblings)."""
    run = automl_runs_collection.find_one({"run_id": run_id}, {"_id": 0})
    if not run:
        raise ValueError("RUN_NOT_FOUND: Run not found.")
    base_id = run.get("parent_run_id") or run_id
    family = list(automl_runs_collection.find({"$or": [{"run_id": base_id}, {"parent_run_id": base_id}]}, {"_id": 0}).sort("created_at", 1))
    rows, metric_keys = [], []
    for fr in family:
        try:
            ctx = Context(fr["run_id"])
        except ValueError:
            continue
        r = ctx.m8 or {}
        tm = r.get("test_metrics") or {}
        for k in tm:
            if k not in metric_keys:
                metric_keys.append(k)
        rows.append({"run_id": fr["run_id"], "mode": fr.get("mode"), "status": fr.get("status"), "created_at": str(fr.get("created_at")),
                     "algorithm": C.algo_name((r.get("model") or {}).get("algorithm_id")) if r else None,
                     "n_features": len(ctx.final_features()) if r else None,
                     "cv_score": disp((r.get("model") or {}).get("primary_metric"), (r.get("model") or {}).get("cv_score")), "primary_metric": (r.get("model") or {}).get("primary_metric"),
                     "test_metrics": tm, "n_test": (r.get("model") or {}).get("n_test_rows"),
                     "changes": (_guided_summary(ctx) or {}).get("changes") if fr.get("mode") == "guided" else ["Automatic choices"]})
    order = [k for k in ["accuracy", "balanced_accuracy", "f1", "roc_auc", "precision", "recall", "r2", "rmse", "mae"] if k in metric_keys] + [k for k in metric_keys if k not in ["accuracy", "balanced_accuracy", "f1", "roc_auc", "precision", "recall", "r2", "rmse", "mae"]]
    labelled = [{"key": k, "label": C.metric_label(k), "lower_is_better": k in C.LOWER_IS_BETTER} for k in order]
    return {"base_run_id": base_id, "focus_run_id": run_id, "metrics": labelled, "runs": rows}
