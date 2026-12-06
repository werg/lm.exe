"""Section 1 Frontier Compositional Futamura, Effectful Specialization,
Self-Hosting T-Diagram Bootstrapping, and Differential Counterexample Verifiers.
"""
from .verifiers import (
    FrontierS1Verifier,
    build_performance_spec,
    check_residual_optimality,
    grade_compositional_specialization,
    grade_differential_counterexample,
    grade_differential_repair,
    grade_effectful_specialization,
    grade_self_hosting_fixpoint,
    materialize_files,
    prepare_impl_target,
)

__all__ = [
    "FrontierS1Verifier",
    "build_performance_spec",
    "check_residual_optimality",
    "grade_compositional_specialization",
    "grade_differential_counterexample",
    "grade_differential_repair",
    "grade_effectful_specialization",
    "grade_self_hosting_fixpoint",
    "materialize_files",
    "prepare_impl_target",
]
