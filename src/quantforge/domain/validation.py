"""Actionable domain validation error definitions."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class DomainErrorDetail:
    code: str
    field: str
    message: str


class QuantForgeValidationError(ValueError):
    """Structured validation error carrying machine-readable code and field."""

    def __init__(self, code: str, field: str, message: str) -> None:
        self.detail = DomainErrorDetail(code=code, field=field, message=message)
        super().__init__(f"[{code}] {field}: {message}")
