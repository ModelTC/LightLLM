from dataclasses import dataclass


@dataclass(frozen=True)
class QSAAttConfig:
    """QSA calls share one implementation; the per-layer cache views live on the layer."""
