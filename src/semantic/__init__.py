"""Semantic layer: entity, metric, period and scope dimensions.

Import boundary: this package imports only the standard library, yaml, src.preprocess.cleaner,
src.calculation.metric_tree (and what it imports) and src.extraction.templates. It never imports
src.query_paraphrase, src.agent, src.retrieval, src.main or config.settings.
"""
from src.semantic.dimensions import PeriodSupport
from src.semantic.layer import (
    MetricMatch,
    MetricMention,
    MetricTerm,
    SemanticError,
    SemanticLayer,
    default_layer,
)

__all__ = ["MetricMatch", "MetricMention", "MetricTerm", "PeriodSupport", "SemanticError",
           "SemanticLayer", "default_layer"]
