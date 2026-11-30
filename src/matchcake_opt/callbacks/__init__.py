"""
Lightning callbacks of the language-model pipeline.
"""

from .sampling import DEFAULT_PROMPTS, SamplingCallback

__all__ = ["DEFAULT_PROMPTS", "SamplingCallback"]
