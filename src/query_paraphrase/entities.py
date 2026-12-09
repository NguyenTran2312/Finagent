"""Compatibility re-export: EntityRegistry now lives in src.semantic.entities."""
from src.semantic.entities import CSV_HEADER, FINANCE_ACRONYMS, EntityRegistry

__all__ = ["CSV_HEADER", "EntityRegistry", "FINANCE_ACRONYMS"]
