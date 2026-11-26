"""Typed domain exception hierarchy for NeuroForge."""


class NeuroForgeError(Exception):
    """Base exception for all domain and execution errors in NeuroForge."""


class ConfigValidationError(NeuroForgeError):
    """Raised when a run configuration fails schema or policy validation."""


class DatasetValidationError(NeuroForgeError):
    """Raised when an input dataset violates schema, target, or resource guardrails."""


class SplitError(NeuroForgeError):
    """Raised when dataset splitting cannot satisfy strategy or class-count constraints."""


class TrainingError(NeuroForgeError):
    """Raised when model training or prediction fails."""


class ArtifactIntegrityError(NeuroForgeError):
    """Raised when a persisted artifact fails manifest or SHA-256 verification."""


class InvalidStateTransitionError(NeuroForgeError):
    """Raised when an experiment attempts an illegal lifecycle transition."""


class PersistenceError(NeuroForgeError):
    """Raised when reading or atomically writing experiment records or manifests fails."""
