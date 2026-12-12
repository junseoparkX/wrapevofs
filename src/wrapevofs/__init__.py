"""Public API for wrapevofs."""

from wrapevofs._version import (
    ARTIFACT_SCHEMA_VERSION,
    CONFIG_SCHEMA_VERSION,
    __version__,
)

from wrapevofs.config import (
    BorutaRFWrapperConfig,
    FirstStageConfig,
    GAConfig,
    LockingConfig,
    PipelineConfig,
    PreprocessingConfig,
    RFECVConfig,
    ScoringConfig,
    SplitConfig,
    SVML1WrapperConfig,
    XGBoostWrapperConfig,
)
from wrapevofs.pipeline import WrapEvoPipeline, PipelineResult, PreparedData
from wrapevofs.locking import (
    LockingCandidate,
    LockingResult,
    lock_representative_run,
    score_candidate_feature_sets,
)
from wrapevofs.preprocessing import TabularPreprocessor
from wrapevofs.calibration import ToleranceCalibrationResult, calibrate_tolerance
from wrapevofs.validation import validate_locking_artifact_directory
from wrapevofs.selectors.genetic_rf import GASolution, GeneticRFResult, run_genetic_rf
from wrapevofs.selectors.stability import StabilityProfile, estimate_stability
from wrapevofs.pareto import ParetoCandidate, ParetoConfig, ParetoResult, run_pareto_search
from wrapevofs.consensus import ConsensusConfig, ConsensusResult, run_consensus_search
from wrapevofs.swap import SwapConfig, SwapResult, run_swap_search
from wrapevofs.group_search import GroupConfig, GroupSearchResult, run_group_search
from wrapevofs.adaptive import AdaptiveConfig, AdaptiveResult, run_adaptive_search
from wrapevofs.selectors.grouping import CorrelationGroups, correlation_groups, paired_group_jaccard
from wrapevofs.split import parse_split_ratio, train_test_split_frame

__all__ = [
    "GroupConfig", "GroupSearchResult", "run_group_search",
    "AdaptiveConfig", "AdaptiveResult", "run_adaptive_search",
    "CorrelationGroups", "correlation_groups", "paired_group_jaccard",
    "ARTIFACT_SCHEMA_VERSION",
    "BorutaRFWrapperConfig",
    "CONFIG_SCHEMA_VERSION",
    "ConsensusConfig",
    "ConsensusResult",
    "run_consensus_search",
    "SwapConfig",
    "SwapResult",
    "run_swap_search",
    "FirstStageConfig",
    "GAConfig",
    "LockingConfig",
    "LockingCandidate",
    "LockingResult",
    "GASolution",
    "WrapEvoPipeline",
    "GeneticRFResult",
    "PipelineConfig",
    "ParetoCandidate",
    "ParetoConfig",
    "ParetoResult",
    "run_pareto_search",
    "PipelineResult",
    "PreparedData",
    "PreprocessingConfig",
    "RFECVConfig",
    "ScoringConfig",
    "SVML1WrapperConfig",
    "SplitConfig",
    "StabilityProfile",
    "estimate_stability",
    "TabularPreprocessor",
    "ToleranceCalibrationResult",
    "calibrate_tolerance",
    "XGBoostWrapperConfig",
    "parse_split_ratio",
    "train_test_split_frame",
    "validate_locking_artifact_directory",
    "run_genetic_rf",
    "lock_representative_run",
    "score_candidate_feature_sets",
    "__version__",
]
