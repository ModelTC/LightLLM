__all__ = ["DeepseekV4DSparkModel"]


def __getattr__(name: str):
    if name == "DeepseekV4DSparkModel":
        from lightllm.models.deepseek_v4_dspark.model import DeepseekV4DSparkModel

        return DeepseekV4DSparkModel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
