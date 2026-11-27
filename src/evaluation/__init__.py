"""Phase 4A golden evaluation dataset models and offline verification."""

from src.evaluation.dataset import (
    compute_file_sha256,
    load_evaluation_dataset,
    verify_cross_split_isolation,
    verify_dataset_evidence,
)
from src.evaluation.metric_models import (
    AggregateMetricSummary,
    CategoryBehaviorSummary,
    CountMetricStats,
    EvaluationMetricsReport,
    LatencyStats,
    OperationalMetricsSummary,
    QuestionMetrics,
)
from src.evaluation.metrics import evaluate_run, score_question
from src.evaluation.models import (
    INGESTED_DOCUMENT_IDS,
    DatasetSplit,
    EvaluationDataset,
    EvaluationError,
    EvaluationQuestion,
    EvidencePassage,
    ExpectedBehavior,
    QuestionCategory,
    normalize_question_text,
)
from src.evaluation.results import (
    EvaluatedChunkRecord,
    EvaluationOutcomeStatus,
    EvaluationRunConfigSnapshot,
    EvaluationRunResult,
    QuestionEvaluationRecord,
    SystemEvaluationOutput,
    SystemId,
)
from src.evaluation.runner import (
    BaselineSystemAdapter,
    EvaluatedSystem,
    EvaluationRunner,
)

__all__ = [
    "INGESTED_DOCUMENT_IDS",
    "AggregateMetricSummary",
    "BaselineSystemAdapter",
    "CategoryBehaviorSummary",
    "CountMetricStats",
    "DatasetSplit",
    "EvaluatedChunkRecord",
    "EvaluatedSystem",
    "EvaluationDataset",
    "EvaluationError",
    "EvaluationMetricsReport",
    "EvaluationOutcomeStatus",
    "EvaluationQuestion",
    "EvaluationRunConfigSnapshot",
    "EvaluationRunResult",
    "EvaluationRunner",
    "EvidencePassage",
    "ExpectedBehavior",
    "LatencyStats",
    "OperationalMetricsSummary",
    "QuestionCategory",
    "QuestionEvaluationRecord",
    "QuestionMetrics",
    "SystemEvaluationOutput",
    "SystemId",
    "compute_file_sha256",
    "evaluate_run",
    "load_evaluation_dataset",
    "normalize_question_text",
    "score_question",
    "verify_cross_split_isolation",
    "verify_dataset_evidence",
]
