"""Multimodal multi-turn visual-feedback tool loop runtime for Stage 17 RL & evals."""

from .visual_tool_wire import (
    TOOL_CALL_CLOSE,
    TOOL_CALL_OPEN,
    format_tool_call,
    parse_tool_call,
)


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from . import visual_loop

    value = getattr(visual_loop, name)
    globals()[name] = value
    return value


__all__ = [
    "TOOL_CALL_CLOSE",
    "TOOL_CALL_OPEN",
    "VISUAL_TOOL_SPECS",
    "VisualLoopEnv",
    "VisualStepResult",
    "format_tool_call",
    "format_tool_contract",
    "make_comparison_png",
    "make_multiview_comparison_png",
    "parse_tool_call",
    "render_3d",
    "render_html",
    "render_pose",
    "render_svg",
    "tool_name_for_row",
    "verify_final_answer",
]
