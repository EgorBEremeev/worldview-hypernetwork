"""Локальный проверяемый импорт файлов источников в staging."""

from .runner import ingest, validate_manifest

__all__ = ["ingest", "validate_manifest"]
