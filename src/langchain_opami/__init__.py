"""Opami Protect middleware for LangChain agents."""

from langchain_opami._split import OpamiProtectError
from langchain_opami.middleware import OpamiProtectMiddleware

__all__ = ["OpamiProtectError", "OpamiProtectMiddleware"]
__version__ = "0.1.0"
