"""Phase 4A golden evaluation dataset models and offline verification."""

from src.evaluation.dataset import (
    compute_file_sha256,
    load_evaluation_dataset,
    verify_cross_split_isolation,
    verify_dataset_evidence,
)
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
    "BaselineSystemAdapter",
    "DatasetSplit",
    "EvaluatedChunkRecord",
    "EvaluatedSystem",
    "EvaluationDataset",
    "EvaluationError",
    "EvaluationOutcomeStatus",
    "EvaluationQuestion",
    "EvaluationRunConfigSnapshot",
    "EvaluationRunResult",
    "EvaluationRunner",
    "EvidencePassage",
    "ExpectedBehavior",
    "QuestionCategory",
    "QuestionEvaluationRecord",
    "SystemEvaluationOutput",
    "SystemId",
    "compute_file_sha256",
    "load_evaluation_dataset",
    "normalize_question_text",
    "verify_cross_split_isolation",
    "verify_dataset_evidence",
]
