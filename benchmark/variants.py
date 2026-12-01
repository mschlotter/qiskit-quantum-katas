"""Run variants: the settings that can be swept for a single model.

A variant is one combination of temperature, reasoning effort, injected instructions
and system prompt. Axes that were not requested stay unset, so the model config and the
prompt config decide and the variant contributes nothing to the label.
"""

import hashlib
import itertools
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional, Sequence

from .config import ModelConfig, PromptConfig

NO_INSTRUCTIONS = "none"


@dataclass(frozen=True)
class Instructions:
    """Markdown instructions (AGENTS.md or similar) to inject, or the "none" baseline."""

    name: str
    path: Optional[Path] = None
    text: Optional[str] = None
    sha256: Optional[str] = None


@dataclass(frozen=True)
class Variant:
    temperature: Optional[float] = None
    reasoning_effort: Optional[str] = None
    instructions: Optional[Instructions] = None
    system_prompt: Optional[str] = None

    @property
    def label(self) -> str:
        """Short filename-safe description; empty when no axis was requested."""
        parts = []
        if self.temperature is not None:
            parts.append(f"temp{self.temperature}")
        if self.reasoning_effort is not None:
            parts.append(f"reasoning-{self.reasoning_effort}")
        if self.instructions is not None:
            suffix = f"-{self.instructions.sha256[:8]}" if self.instructions.sha256 else ""
            parts.append(f"instr-{self.instructions.name}{suffix}")
        if self.system_prompt is not None:
            parts.append(f"sys-{self.system_prompt}")
        return "_".join(parts)


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-") or "instructions"


def load_instructions(values: Sequence[str]) -> list[Instructions]:
    """Read instruction files; the literal "none" stands for the no-instructions baseline.

    Raises ValueError for a missing, unreadable or empty file.
    """
    loaded: dict[str, Instructions] = {}
    for value in values:
        if value.lower() == NO_INSTRUCTIONS:
            loaded.setdefault(NO_INSTRUCTIONS, Instructions(name=NO_INSTRUCTIONS))
            continue

        path = Path(value).expanduser()
        if not path.is_file():
            raise ValueError(f"Instructions file not found: {value}")
        try:
            raw = path.read_bytes()
            text = raw.decode("utf-8")
        except (OSError, UnicodeDecodeError) as e:
            raise ValueError(f"Cannot read instructions file {value}: {e}") from e
        if not text.strip():
            raise ValueError(f"Instructions file is empty: {value}")

        key = str(path.resolve())
        loaded.setdefault(key, Instructions(
            name=_safe_name(path.stem),
            path=path,
            text=text,
            sha256=hashlib.sha256(raw).hexdigest(),
        ))

    # Distinct files with the same stem (e.g. two AGENTS.md) need distinct labels.
    items = list(loaded.values())
    counts = {item.name: sum(other.name == item.name for other in items) for item in items}
    return [
        replace(item, name=f"{item.name}-{index}")
        if counts[item.name] > 1 and item.sha256 else item
        for index, item in enumerate(items, start=1)
    ]


def _unique(values: Optional[Sequence]) -> list:
    return list(dict.fromkeys(values)) if values else [None]


def build_variants(
    temperatures: Optional[Sequence[float]] = None,
    reasoning_efforts: Optional[Sequence[str]] = None,
    instructions: Optional[Sequence[Instructions]] = None,
    system_prompts: Optional[Sequence[str]] = None,
) -> list[Variant]:
    """Cross product of the requested axes; an axis that is None or empty is left unset."""
    axes = [
        _unique(temperatures),
        _unique(reasoning_efforts),
        _unique(instructions),
        _unique(system_prompts),
    ]
    return [Variant(*combo) for combo in itertools.product(*axes)]


def apply_variant(
    model_config: ModelConfig, prompt_config: PromptConfig, variant: Variant
) -> tuple[ModelConfig, PromptConfig]:
    """Return copies of the configs with the variant applied; the inputs are not modified."""
    model_updates = {}
    if variant.temperature is not None:
        model_updates["temperature"] = variant.temperature
    if variant.reasoning_effort is not None:
        model_updates["reasoning_effort"] = variant.reasoning_effort

    prompt_updates = {}
    if variant.system_prompt is not None:
        prompt_updates["system_prompt"] = variant.system_prompt
    if variant.instructions is not None:
        prompt_updates["instructions"] = variant.instructions.text
        prompt_updates["instructions_source"] = (
            variant.instructions.path.name if variant.instructions.path else None
        )

    return replace(model_config, **model_updates), replace(prompt_config, **prompt_updates)
