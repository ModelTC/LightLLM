from dataclasses import dataclass


@dataclass(frozen=True)
class QSALayerConfig:
    """QSA layers share one implementation; the per-layer cache views live on the layer."""
