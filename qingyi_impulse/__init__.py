# SPDX-License-Identifier: Apache-2.0
"""Research inference and offline experiments for Qingyi-Impulse-2027."""

from importlib import import_module

from .impulse_example import demo_archive
from .impulse_study import StudyController, StudyResult

_COMPONENTS = {
    "QingyiImpulseForCausalLM": "modeling_qingyi",
    "ImpulseAnswer": "modeling_qingyi",
    "EventMemory": "impulse_memory",
    "SelectiveMemoryRead": "impulse_memory",
    "Unavailable": "impulse_memory",
    "Event": "impulse_state",
    "Session": "impulse_state",
    "Snapshot": "impulse_state",
}
__all__ = ["StudyController", "StudyResult", "demo_archive", *_COMPONENTS]


def __getattr__(name):
    if name not in _COMPONENTS:
        raise AttributeError(name)
    return getattr(import_module("." + _COMPONENTS[name], __name__), name)
