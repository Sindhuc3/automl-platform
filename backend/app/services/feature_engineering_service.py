from __future__ import annotations
import hashlib, json, uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict
import numpy as np
import pandas as pd
from app.database.mongodb import datasets_collection, preprocessing_runs_collection, feature_engineering_runs_collection
from app.feature_engineering.analysis import feature_statistics, redundancy_pairs, target_relevance
from app.feature_engineering.filtering import safe_filter
from app.feature_engineering.engineering import engineer_features
from app.feature_engineering.selection import selector_capability_report, build_compact_spec
from app.feature_engineering.constants import RANDOM_SEED, MAX_GENERATED_FEATURES, CORRELATION_FLAG, CORRELATION_PRUNE


def _now(): return datetime.now(timezone.utc)
def _safe(x): return json.loads(json.dumps(x, default=str))
def _hash_file(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()

def _artifact(folder,name,value):
    p=folder/name; p.write_text(json.dumps(_safe(value),indent=2),encoding="utf-8"); return p

def _load_module3(dataset_id, preprocessing_run_id=None):
    q={"dataset_id":dataset_id}
    if preprocessing_run_id: q["run_id"]=preprocessing_run_id
    else:
        docs=list(preprocessing_runs_collection.find(q,{"_id":0}).sort("created_at",-1).limit(1))
        if not docs: raise ValueError("M4_PREPROCESSING_NOT_FOUND: Run Module 3 preprocessing first.")
        return docs[0]
    doc=preprocessing_runs_collection.find_one(q,{"_id":0})
    if not doc: raise ValueError("M4_PREPROCESSING_NOT_FOUND: Module 3 run not found.")
    return doc

def _load_train_frame(dataset, pre):
    path=Path(dataset["validated_storage_path"])
    if not path.exists(): raise ValueError("M4_DATASET_MISSING: Validated dataset file not found.")
    df=pd.read_csv(path)
    split_path=Path((pre.get("artifact_paths") or {}).get("split_row_ids", ""))
    if not split_path.exists(): raise ValueError("M4_SPLIT_MISSING: Module 3 split artifact is missing.")
    split=json.loads(split_path.read_text(encoding="utf-8"))
    train_ids=split.get("train",[])
    train=df.loc[df.index.isin(train_ids)].copy()
    if train.empty: raise ValueError("M4_EMPTY_TRAIN: Module 3 training partition is empty.")
    target=pre["inputs"]["target_column"]
    if target not in train.columns: raise ValueError("M4_TARGET_MISSING: Target is missing from training data.")
    # Reconstruct Module 3's safe feature input, but retain datetime/high-cardinality source columns as engineering parents.
    report=(pre.get("report") or {})
    decisions=report.get("column_decisions") or []
    excluded={d.get("column") for d in decisions if d.get("action")=="exclude" and d.get("category")!="target"}
    safe=[d.get("column") for d in decisions if d.get("action")=="use" and d.get("column") in train.columns]
    source_cols=[]
    for c in train.columns:
        if c==target: continue
        d=next((x for x in decisions if x.get("column")==c),None)
        # Datetime and high-cardinality columns may be useful as parents for safe derived features.
        if c in safe or (d and d.get("reason_code") in {"EXCL_HIGH_CARDINALITY","EXCL_DATETIME"}):
            source_cols.append(c)
    # Module 3's missing-target/duplicate cleaning is reflected in split IDs.
    return train[source_cols + [target]].copy(), target, decisions

def _lineage_sources(source_cols, generated):
    registry=[]
    for i,c in enumerate(source_cols,1):
        registry.append({"feature_id":f"src_{i:04d}","name":c,"origin":"source","parents":[],"transform":"identity","status":"available"})
    registry.extend(generated)
    return registry

def _build_feature_explanations(train: pd.DataFrame, target: str, module3_decisions: list[dict], m4_decisions: list[dict], generated: list[dict], feature_sets: list[dict]):
    """Build one user-facing explanation record for every source feature plus generated features."""
    m4_by_feature = {}
    for item in m4_decisions or []:
        feature = item.get("feature") or item.get("name")
        if feature:
            # Prefer the most specific exclusion/creation/redundancy record.
            current = m4_by_feature.get(feature)
            if current is None or item.get("decision") in {"EXCLUDE", "CREATE", "FLAG"}:
                m4_by_feature[feature] = item

    explanations = []
    selected_membership = {s.get("set_id"): set(s.get("features") or []) for s in feature_sets}
    for decision in module3_decisions or []:
        col = decision.get("column")
        if not col or col == target:
            continue
        detail = m4_by_feature.get(col)
        action = decision.get("action")
        if detail:
            status = detail.get("decision", "REVIEW")
            why = detail.get("explanation") or detail.get("reason") or "Module 4 recorded an evidence-based feature decision."
            what = detail.get("what_happens_next") or detail.get("effect", {})
            evidence = detail.get("evidence") or decision.get("observed") or {}
        elif action == "exclude":
            status = "EXCLUDE"
            why = decision.get("explanation") or f"{col} was excluded by the earlier validation/preprocessing decision because it was classified as {decision.get('reason_code', 'not suitable for direct modelling')}."
            what = decision.get("display_action") or "Excluded from the modelling feature space."
            evidence = decision.get("observed") or {}
        else:
            status = "KEEP"
            why = decision.get("explanation") or f"{col} passed Module 3 validation and remained available for Module 4 feature analysis and candidate-set construction."
            what = decision.get("display_action") or "Retained for candidate feature evaluation."
            evidence = decision.get("observed") or {}
        explanations.append({
            "feature": col,
            "decision": status,
            "detected_type": decision.get("data_type"),
            "semantic_role": decision.get("semantic_role") or decision.get("reason_code"),
            "why": why,
            "what_we_did": what,
            "evidence": evidence,
            "candidate_membership": {k: (col in v) for k, v in selected_membership.items()},
            "source": "Module 3 + Module 4",
        })

    for item in generated or []:
        name = item.get("name")
        if not name:
            continue
        explanations.append({
            "feature": name,
            "decision": "CREATE",
            "detected_type": "engineered",
            "semantic_role": "derived_feature",
            "why": item.get("explanation", "A dataset-driven derived feature was created because its source columns matched an interpretable engineering rule."),
            "what_we_did": item.get("operation") or item.get("transform"),
            "evidence": {"parents": item.get("parents", [])},
            "candidate_membership": {"Baseline": False, "Engineered": True, "Compact": True},
            "source": "Module 4",
            "parents": item.get("parents", []),
        })
    return explanations


def run_feature_engineering(dataset_id: str, mode="automatic", version=1, preprocessing_run_id=None, overrides=None):
    overrides=overrides or {}
    if mode not in {"automatic","guided"}: raise ValueError("M4_INVALID_MODE: mode must be automatic or guided.")
    dataset=datasets_collection.find_one({"dataset_id":dataset_id},{"_id":0})
    if not dataset: raise ValueError("M4_DATASET_NOT_FOUND: Dataset not found.")
    pre=_load_module3(dataset_id,preprocessing_run_id)
    if pre.get("status")!="completed": raise ValueError("M4_PREPROCESSING_NOT_COMPLETE: Module 3 has not completed successfully.")
    path=Path(dataset["validated_storage_path"])
    if _hash_file(path)!=(pre.get("inputs") or {}).get("validated_dataset_fingerprint"):
        raise ValueError("M4_DATASET_CHANGED: Validated dataset fingerprint no longer matches Module 3.")
    train,target,decisions=_load_train_frame(dataset,pre)
    problem=(pre.get("inputs") or {}).get("problem_type","").lower()
    y=train[target]
    X=train.drop(columns=[target])
    # Basic statistics are target-blind; relevance is a diagnostic on TRAIN only.
    stats=feature_statistics(X)
    relevance=target_relevance(X,y,problem,RANDOM_SEED)
    corr_pairs=redundancy_pairs(X,float(overrides.get("correlation_flag_threshold",CORRELATION_FLAG)))
    safe_df, filter_log, redundant=safe_filter(X,relevance,float(overrides.get("correlation_prune_threshold",CORRELATION_PRUNE)))
    engineered_df, generated=engineer_features(safe_df,stats,int(overrides.get("max_generated_features",MAX_GENERATED_FEATURES)))

    # Guided Mode: execute explicit two-column numeric feature combinations.
    # These are materialized on the training semantic frame only; downstream
    # model evaluation still uses the same frozen CV protocol.
    guided_created = []
    if mode == "guided":
        available = set(engineered_df.columns)
        for item in (overrides.get("new_features") or []):
            name = str(item.get("name") or "").strip()
            parents = list(item.get("features") or item.get("parents") or [])
            operation = str(item.get("operation") or "").lower()
            if not name or len(parents) != 2:
                raise ValueError("M4_GUIDED_INVALID_FEATURE: name and exactly two parent features are required.")
            if name in engineered_df.columns:
                raise ValueError(f"M4_GUIDED_DUPLICATE_FEATURE: '{name}' already exists.")
            if any(p not in available for p in parents):
                missing = [p for p in parents if p not in available]
                raise ValueError(f"M4_GUIDED_PARENT_NOT_FOUND: {missing}")
            if not all(pd.api.types.is_numeric_dtype(engineered_df[p]) for p in parents):
                raise ValueError(f"M4_GUIDED_NUMERIC_REQUIRED: '{name}' requires numeric parent features.")
            a = pd.to_numeric(engineered_df[parents[0]], errors="coerce")
            b = pd.to_numeric(engineered_df[parents[1]], errors="coerce")
            if operation in {"add"}: values = a + b
            elif operation in {"subtract", "difference"}: values = a - b
            elif operation in {"multiply", "product"}: values = a * b
            elif operation in {"divide", "ratio"}: values = a / b.replace(0, np.nan)
            else: raise ValueError(f"M4_GUIDED_INVALID_OPERATION: {operation}")
            values = values.replace([np.inf, -np.inf], np.nan)
            if values.nunique(dropna=True) <= 1:
                raise ValueError(f"M4_GUIDED_CONSTANT_FEATURE: '{name}' would be constant.")
            engineered_df[name] = values
            record = {
                "feature_id": f"guided_{len(guided_created)+1:04d}",
                "name": name, "origin": "guided", "parents": parents,
                "transform": operation, "decision": "CREATE", "mode": "GUIDED",
                "operation": operation, "effect": {"added": [name], "parents": parents},
                "fit_scope": {"learned_from": "training_data_only", "n_rows_used": len(engineered_df), "sampled": False, "seed": RANDOM_SEED},
                "explanation": f"The user explicitly created {name} by applying {operation} to {parents[0]} and {parents[1]}.",
                "what_happens_next": "The new feature is available to the Guided feature set and is evaluated by Module 5.",
                "candidate_sets": {"Automatic": "not part of automatic baseline", "Guided": "added"},
                "reversible": True,
            }
            guided_created.append(record)
            available.add(name)
        generated.extend(guided_created)

    generated_names=[g["name"] for g in generated]
    generated_sanity=[]
    for g in generated:
        s=engineered_df[g["name"]]
        if not np.isfinite(pd.to_numeric(s,errors="coerce").fillna(0)).all() or s.nunique(dropna=True)<=1:
            generated_sanity.append({"feature":g["name"],"decision":"EXCLUDE","rule_id":"GENERATED_SANITY","explanation":"Generated feature contained invalid or constant values and was removed."})
            engineered_df=engineered_df.drop(columns=[g["name"]])
    generated=[g for g in generated if g["name"] in engineered_df.columns]
    baseline_cols=list(safe_df.columns)
    # The Engineered candidate must contain every surviving generated feature.
    # Keep this explicit rather than relying only on DataFrame column order so
    # Guided-created features can never be reported as CREATED while silently
    # disappearing from the candidate set.
    engineered_cols=list(engineered_df.columns)
    generated_feature_names=[g["name"] for g in generated]
    for generated_name in generated_feature_names:
        if generated_name not in engineered_cols:
            raise ValueError(f"M4_INTERNAL_GENERATED_FEATURE_MISSING: '{generated_name}' was created but is absent from the engineered frame.")

    guided_automatic_set = overrides.get("automatic_feature_set") if mode == "guided" else None
    guided_preserve_automatic = bool(mode == "guided" and guided_automatic_set and not overrides.get("selected_features") and not overrides.get("excluded_features") and not overrides.get("new_features"))
    if mode == "guided":
        excluded = set(overrides.get("excluded_features") or [])
        selected = overrides.get("selected_features")
        automatic_features = overrides.get("automatic_final_features")
        if selected is None and automatic_features is not None and not excluded:
            selected = list(dict.fromkeys(automatic_features))
        if selected is not None:
            selected = list(dict.fromkeys(selected))
            unknown = [c for c in selected if c not in engineered_cols]
            if unknown:
                raise ValueError(f"M4_GUIDED_FEATURE_NOT_FOUND: {unknown}")
            engineered_cols = selected
        if excluded:
            unknown = [c for c in excluded if c not in engineered_cols]
            if unknown:
                raise ValueError(f"M4_GUIDED_EXCLUDE_NOT_FOUND: {unknown}")
            engineered_cols = [c for c in engineered_cols if c not in excluded]
        if not engineered_cols:
            raise ValueError("M4_GUIDED_NO_FEATURES: At least one feature must remain selected.")
    compact_base=engineered_df.copy()
    compact_cols=[c for c in compact_base.columns if c not in {x["feature"] for x in filter_log if x.get("rule_id")=="REDUNDANT_CORRELATION"}]
    compact_spec=build_compact_spec(compact_cols,len(train))
    warnings=[]
    if len(train)<200: warnings.append({"code":"M4_SMALL_DATASET","message":"Supervised feature selection can be unstable on small training sets; candidate generation continues without relying on model-dependent selection."})
    if len(engineered_cols)>len(baseline_cols): warnings.append({"code":"M4_ENGINEERED_FEATURES_ADDED","message":f"Created {len(generated)} dataset-driven companion features; Module 5 will evaluate whether they improve model performance."})
    if len(X.columns)>len(train): warnings.append({"code":"M4_WIDE_FEATURE_SPACE","message":"The feature space is wider than the available training rows; Compact selection is available as a cross-validation recipe."})
    run_id=f"FE-{_now().strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:8].upper()}"
    folder=Path(dataset["validated_storage_path"]).parent/"feature_engineering"/run_id
    folder.mkdir(parents=True,exist_ok=True)
    if mode == "guided":
        # Guided starts from the complete surviving engineered candidate.
        # Explicit selected_features/excluded_features are then applied above.
        # Therefore every user-created feature that survives sanity checks is
        # actually available to Module 5.
        guided_features=list(engineered_cols)
        feature_sets=[
            {"set_id":"G","name":"Guided","description":"User-configured feature set. Automatic decisions are retained unless explicitly overridden.","is_baseline":False,"features":guided_features,"selection":(guided_automatic_set or {}).get("selection") if guided_preserve_automatic else None,"mode":"guided","based_on_feature_set_id":(guided_automatic_set or {}).get("set_id") if guided_preserve_automatic else None},
        ]
    else:
        feature_sets=[
            {"set_id":"A","name":"Baseline","description":"Module 3 usable features after target-blind safety filtering.","is_baseline":True,"features":baseline_cols,"selection":None},
            {"set_id":"B","name":"Engineered","description":"Baseline plus safe dataset-driven engineered features that survive sanity checks.","is_baseline":False,"features":engineered_cols,"selection":None},
        ]
    if mode != "guided":
        if compact_spec["enabled"]:
            feature_sets.append({"set_id":"C","name":"Selected","description":"A supervised feature-selection candidate. The actual selected columns are learned independently inside each Module 5 CV training fold; full-feature candidates remain available for comparison.","is_baseline":False,"features":compact_cols,"selection":compact_spec})
        else:
            warnings.append({"code":"M4_COMPACT_SKIPPED","message":compact_spec["reason"]})
    lineage=_lineage_sources(list(X.columns),generated)
    feature_explanations = _build_feature_explanations(train, target, decisions, filter_log + generated + generated_sanity, generated, feature_sets)
    report={
        "summary":{"training_rows":len(train),"input_features":len(X.columns),"safe_features":len(baseline_cols),"engineered_features_added":len(generated),"engineered_feature_count":len(engineered_cols),"candidate_sets":len(feature_sets),"redundant_pairs":len(corr_pairs)},
        "analysis":{"feature_statistics":stats,"redundancy_pairs":corr_pairs,"target_relevance":relevance},
        "filtering":{"decisions":filter_log,"generated_sanity":generated_sanity},
        "engineering":{"created":generated,"max_generated_features":int(overrides.get("max_generated_features",MAX_GENERATED_FEATURES))},
        "feature_explanations": feature_explanations,
        "guided_configuration": {"mode": mode, "overrides": overrides if mode == "guided" else {}},
        "feature_sets":feature_sets,
        "selector_capabilities":selector_capability_report(),
        "decision_log":filter_log+generated+generated_sanity,
        "lineage":lineage,
        "warnings":warnings,
        "reproducibility":{"run_id":run_id,"module3_run_id":pre.get("run_id"),"dataset_fingerprint":pre.get("inputs",{}).get("validated_dataset_fingerprint"),"random_seed":RANDOM_SEED,"ruleset_version":"m4-1.0","correlation_flag_threshold":float(overrides.get("correlation_flag_threshold",CORRELATION_FLAG)),"correlation_prune_threshold":float(overrides.get("correlation_prune_threshold",CORRELATION_PRUNE))},
        "boundary":{"test_partition_used":False,"supervised_selection_execution":"Module 5 cross-validation","final_feature_set_decided_by":"Module 5"},
    }
    _artifact(folder,"feature_engineering_report.json",report)
    _artifact(folder,"feature_registry.json",lineage)
    _artifact(folder,"candidate_feature_sets.json",feature_sets)
    # Store a human-readable CSV for the training semantic frame used by Module 4 diagnostics.
    engineered_df.to_csv(folder/"engineered_training_features.csv",index=False)
    # Persist original dataset row IDs in the exact order of the M4 artifact.
    # Downstream modules must join by ID, never assume row-position alignment.
    row_ids_path = folder/"engineered_training_row_ids.json"
    row_ids_path.write_text(json.dumps([_safe(v) for v in engineered_df.index.tolist()], indent=2), encoding="utf-8")
    result={"run_id":run_id,"dataset_id":dataset_id,"version":version,"mode":mode,"status":"completed","inputs":{"target_column":target,"problem_type":problem,"module3_run_id":pre.get("run_id")},"report":report,"artifact_paths":{"report":str(folder/"feature_engineering_report.json"),"feature_registry":str(folder/"feature_registry.json"),"candidate_feature_sets":str(folder/"candidate_feature_sets.json"),"engineered_training_features":str(folder/"engineered_training_features.csv"),"engineered_training_row_ids":str(row_ids_path)},"created_at":_now()}
    feature_engineering_runs_collection.insert_one(_safe(result))
    return _safe(result)

def get_feature_engineering(dataset_id,run_id=None):
    q={"dataset_id":dataset_id}
    if run_id:
        q["run_id"]=run_id
        return feature_engineering_runs_collection.find_one(q,{"_id":0})
    return list(feature_engineering_runs_collection.find(q,{"_id":0}).sort("created_at",-1).limit(20))
