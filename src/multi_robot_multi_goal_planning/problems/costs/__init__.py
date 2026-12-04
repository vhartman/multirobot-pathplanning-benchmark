"""Construct an objective from experiment configuration."""

from .joint_space import JointSpaceLength, JointNormGeometry
from .base import MotionCost, configuration, coordinates, endpoint_pairs


def serialize_cost(cost: MotionCost) -> dict:
    if isinstance(cost, JointSpaceLength):
        out = {
            "type": "joint",
            "metric": cost.metric,
            "reduction": cost.reduction,
            "sum_weight": float(cost.sum_weight),
        }
        if cost.joint_scales is not None:
            out["joint_scales"] = list(cost.joint_scales)
        return out
    from .workspace import WorkspaceLength

    if isinstance(cost, WorkspaceLength):
        if cost.frame_names is None:
            raise TypeError(
                "WorkspaceLength without frame_names cannot be serialized; "
                "construct it via workspace_cost(env, frame_names, ...)"
            )
        return {
            "type": "workspace",
            "frames": list(cost.frame_names),
            "reduction": cost.reduction,
            "sum_weight": float(cost.sum_weight),
            "resolution": float(cost.resolution),
            "cache_size": int(cost.cache_size),
        }
    raise TypeError(f"Unsupported motion cost for serialization: {type(cost).__name__}")


def make_cost(env, settings):
    options = dict(settings)
    kind = options.pop("type", "joint")
    if kind == "joint":
        return JointSpaceLength(**options)
    if kind == "workspace":
        from .workspace import workspace_cost
        frames = options.pop("frames", None)
        if frames is None:
            raise ValueError("Workspace cost requires explicit frame names")
        return workspace_cost(env, frames, **options)
    raise ValueError(f"Unknown motion cost: {kind}")
