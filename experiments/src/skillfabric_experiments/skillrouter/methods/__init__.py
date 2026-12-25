"""Public routing-method protocol, registry, and installed adapters."""

from skillfabric_experiments.skillrouter.methods.base import MethodContext, RouteMethod
from skillfabric_experiments.skillrouter.methods.registry import (
    create_method,
    list_methods,
    registrations,
)
from skillfabric_experiments.skillrouter.methods.skillfabric import SkillFabricMethod
from skillfabric_experiments.skillrouter.methods.skillsvote import SkillsVoteMethod

__all__ = [
    "MethodContext",
    "RouteMethod",
    "SkillFabricMethod",
    "SkillsVoteMethod",
    "create_method",
    "list_methods",
    "registrations",
]
