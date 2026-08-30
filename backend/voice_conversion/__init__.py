"""Voice-conversion domain, intentionally independent from TTS backends."""

from .seedvc_client import get_seedvc_client

__all__ = ["get_seedvc_client"]
