"""Проверка форматов исследовательского реестра, протокола и манифеста."""

from .validation import load_document, validate_manifest, validate_protocol, validate_registry

__all__ = ["load_document", "validate_registry", "validate_protocol", "validate_manifest"]
