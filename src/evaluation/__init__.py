"""Phase 4A golden evaluation dataset models and offline verification."""

from src.evaluation.dataset import (
    compute_file_sha256,
    load_evaluation_dataset,
    verify_cross_split_isolation,
    verify_dataset_evidence,
)
from src.evaluation.judge import SemanticJudge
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
from src.evaluation.ragas_adapter import (
    BudgetedEvalGateway,
    EvalBudgetExhaustedError,
    RagasMetricRunner,
)
from src.evaluation.reporting import (
    EvaluationArtifactPaths,
    EvaluationRunMetadata,
    build_run_metadata,
    generate_run_id,
    inspect_git_state,
    render_markdown_summary,
    write_evaluation_artifacts,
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
from src.evaluation.semantic_evaluator import SemanticEvaluator
from src.evaluation.semantic_models import (
    JudgeOutput,
    QuestionSemanticEvaluation,
    SemanticAggregateSummary,
    SemanticEvaluationReport,
    SemanticMetricConfig,
    SemanticMetricName,
    SemanticMetricResult,
    SemanticMetricStatus,
)

__all__ = [
    "INGESTED_DOCUMENT_IDS",
    "AggregateMetricSummary",
    "BaselineSystemAdapter",
    "BudgetedEvalGateway",
    "CategoryBehaviorSummary",
    "CountMetricStats",
    "DatasetSplit",
    "EvalBudgetExhaustedError",
    "EvaluatedChunkRecord",
    "EvaluatedSystem",
    "EvaluationArtifactPaths",
    "EvaluationDataset",
    "EvaluationError",
    "EvaluationMetricsReport",
    "EvaluationOutcomeStatus",
    "EvaluationQuestion",
    "EvaluationRunConfigSnapshot",
    "EvaluationRunMetadata",
    "EvaluationRunResult",
    "EvaluationRunner",
    "EvidencePassage",
    "ExpectedBehavior",
    "JudgeOutput",
    "LatencyStats",
    "OperationalMetricsSummary",
    "QuestionCategory",
    "QuestionEvaluationRecord",
    "QuestionMetrics",
    "QuestionSemanticEvaluation",
    "RagasMetricRunner",
    "SemanticAggregateSummary",
    "SemanticEvaluationReport",
    "SemanticEvaluator",
    "SemanticJudge",
    "SemanticMetricConfig",
    "SemanticMetricName",
    "SemanticMetricResult",
    "SemanticMetricStatus",
    "SystemEvaluationOutput",
    "SystemId",
    "build_run_metadata",
    "generate_run_id",
    "inspect_git_state",
    "render_markdown_summary",
    "write_evaluation_artifacts",
    "compute_file_sha256",
    "evaluate_run",
    "load_evaluation_dataset",
    "normalize_question_text",
    "score_question",
    "verify_cross_split_isolation",
    "verify_dataset_evidence",
]
