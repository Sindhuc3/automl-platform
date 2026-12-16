from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field


class GuidedColumnOverride(BaseModel):
    """Editable preprocessing choices for one feature column."""

    model_config = ConfigDict(extra="allow")

    imputation: Optional[str] = Field(
        default=None,
        description="Missing-value strategy. Numeric: mean or median. Categorical: most_frequent or constant:__MISSING__.",
        examples=["median"],
    )
    encoding: Optional[str] = Field(
        default=None,
        description="Categorical encoding override: one_hot, ordinal, frequency, or boolean.",
        examples=["one_hot"],
    )
    categories: Optional[List[Any]] = Field(
        default=None,
        description="Optional explicit category order when ordinal encoding is selected.",
    )
    outlier: Optional[str] = Field(
        default=None,
        description="Outlier handling override: automatic, iqr_cap, or none.",
        examples=["automatic"],
    )
    action: Optional[str] = Field(
        default=None,
        description="Feature action: include or exclude. Keep Automatic by omitting this field.",
        examples=["exclude"],
    )


class GuidedPreprocessingConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    columns: Dict[str, GuidedColumnOverride] = Field(
        default_factory=dict,
        description="Per-column preprocessing overrides. Omitted columns keep Automatic behavior.",
        examples=[{"Age": {"imputation": "median"}}],
    )
    scaling_profile: Optional[str] = Field(
        default=None,
        description="Optional scaling profile override used by model screening.",
        examples=["plain"],
    )


class GuidedNewFeature(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: str = Field(description="Name of the new engineered feature.", examples=["FamilySize"])
    features: Optional[List[str]] = Field(
        default=None,
        description="Exactly two parent numeric feature names.",
        examples=[["SibSp", "Parch"]],
    )
    parents: Optional[List[str]] = Field(
        default=None,
        description="Alias for features; exactly two parent numeric feature names.",
    )
    operation: str = Field(
        description="Operation: add, subtract, multiply, divide, ratio, difference, or product.",
        examples=["add"],
    )


class GuidedFeatureEngineeringConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    selected_features: Optional[List[str]] = Field(
        default=None,
        description="Explicit feature list. Omit to preserve the automatic final feature set.",
    )
    excluded_features: List[str] = Field(
        default_factory=list,
        description="Features to exclude from the Guided candidate set.",
    )
    new_features: List[GuidedNewFeature] = Field(
        default_factory=list,
        description="New two-column numeric features to create in Guided Mode.",
    )
    feature_set_id: Optional[str] = Field(
        default=None,
        description="Optional feature-set identifier for model screening.",
    )
    automatic_final_features: Optional[List[str]] = Field(default=None, description="Internal baseline preservation field.")
    automatic_final_feature_set_id: Optional[str] = Field(default=None, description="Internal baseline feature-set identifier.")


class GuidedHPOAlgorithmConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    fixed: Dict[str, Any] = Field(
        default_factory=dict,
        description="Fixed hyperparameter values for this algorithm.",
        examples=[{"n_estimators": 200, "max_depth": 3}],
    )
    search_space: Dict[str, List[Any]] = Field(
        default_factory=dict,
        description="Optional deterministic search values for selected hyperparameters.",
        examples=[{"max_depth": [2, 3, 4]}],
    )


class GuidedModelSelectionConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    algorithms: Optional[List[str]] = Field(
        default=None,
        description="Algorithms to screen. Omit to keep the automatic algorithm set.",
        examples=[["logistic_regression", "random_forest", "gradient_boosting"]],
    )
    arbiter: Dict[str, Any] = Field(
        default_factory=dict,
        description="Optional final-selection/arbiter overrides.",
    )


class GuidedHPOConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    algorithms: Dict[str, GuidedHPOAlgorithmConfig] = Field(
        default_factory=dict,
        description="Per-algorithm HPO controls. Omit an algorithm to keep its automatic HPO behavior.",
        examples=[
            {
                "gradient_boosting": {
                    "fixed": {"n_estimators": 200, "learning_rate": 0.1, "max_depth": 2}
                }
            }
        ],
    )


class GuidedRunConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    preprocessing: GuidedPreprocessingConfig = Field(
        default_factory=GuidedPreprocessingConfig,
        description="Guided preprocessing overrides.",
    )
    feature_engineering: GuidedFeatureEngineeringConfig = Field(
        default_factory=GuidedFeatureEngineeringConfig,
        description="Guided feature engineering and feature selection overrides.",
    )
    model_selection: GuidedModelSelectionConfig = Field(
        default_factory=GuidedModelSelectionConfig,
        description="Guided model-selection overrides.",
    )
    hyperparameter_optimization: GuidedHPOConfig = Field(
        default_factory=GuidedHPOConfig,
        description="Guided hyperparameter optimization overrides.",
    )


class GuidedRunRequest(BaseModel):
    """Request body for executing a Guided Mode rerun."""

    model_config = ConfigDict(extra="allow")

    config: GuidedRunConfig = Field(
        default_factory=GuidedRunConfig,
        description="Guided overrides. Omitted settings retain Automatic behavior.",
    )
