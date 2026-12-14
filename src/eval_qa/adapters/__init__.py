"""Built-in benchmark adapters mapping native layouts into eval-qa's canonical models."""

from __future__ import annotations

from eval_qa.adapters import generic, harbor, phenobench
from eval_qa.config import AuditConfig

ADAPTERS = {
    "generic": generic.load,
    "harbor": harbor.load,
    "phenobench": phenobench.load,
}


def load_target(config: AuditConfig):
    """Return dict with optional keys: dataset, scorers, runs, sandbox."""
    if config.adapter not in ADAPTERS:
        raise ValueError(
            f"Unknown adapter {config.adapter!r}; available: {', '.join(sorted(ADAPTERS))}"
        )
    return ADAPTERS[config.adapter](config)
