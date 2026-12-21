"""DataProbe : auditeur intelligent de jeux de données de classification."""
from .audit import AuditParams, AuditResult, run_audit
from .cleaning import CleaningResult, apply_cleaning
from .errors import DataProbeError
from .evaluation import detection_report, evaluate_cleaning
from .injection import inject_problems
from .preprocess import load_csv, validate_dataset
from .report import build_report

__version__ = "1.0.0"
__all__ = [
    "AuditParams",
    "AuditResult",
    "CleaningResult",
    "DataProbeError",
    "apply_cleaning",
    "build_report",
    "detection_report",
    "evaluate_cleaning",
    "inject_problems",
    "load_csv",
    "run_audit",
    "validate_dataset",
]
