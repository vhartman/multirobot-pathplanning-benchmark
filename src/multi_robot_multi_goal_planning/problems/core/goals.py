import numpy as np

from typing import List, Dict, Optional, Any, Tuple
from numpy.typing import NDArray

from abc import ABC, abstractmethod


class Goal(ABC):
    def __init__(self):
        pass

    # TODO: this should be a coficturaiotn not an ndarray
    @abstractmethod
    def satisfies_constraints(self, q: NDArray, mode: "Mode", tolerance: float) -> bool:
        pass

    @abstractmethod
    def sample(self, mode: "Mode") -> NDArray:
        pass

    @abstractmethod
    def serialize(self) -> List:
        pass

    @classmethod
    @abstractmethod
    def from_data(cls, data):
        pass

# Goal to enable general constraints, e.g. on end effector
class NonlinearGoal(Goal):
    def __init__(self, fun, sampler):
        # should take q, mode as argument, return True/False
        self.fun = fun
        self.sampler = sampler

    def satisfies_constraints(self, q, mode: "Mode", tolerance: float) -> bool:
        return self.fun(q, mode)

    def sample(self, mode: "Mode") -> NDArray:
        return self.sampler(mode)

    def serialize(self) -> List:
        raise NotImplementedError(
            "NonlinearGoal holds arbitrary Python callables and cannot be serialized to JSON"
        )

    @classmethod
    def from_data(cls, data):
        raise NotImplementedError(
            "NonlinearGoal holds arbitrary Python callables and cannot be deserialized from JSON"
        )


# class DummyGoal(ABC):
#     def __init__(self):
#         pass

#     def satisfies_constraints(self, q, tolerance):
#         return True

#     def sample(self, mode: "Mode"):
#         pass


class GoalRegion(Goal):
    def __init__(self, limits: NDArray):
        self.limits = limits

    def satisfies_constraints(self, q: NDArray, mode: "Mode", tolerance: float) -> bool:
        if np.all(q > self.limits[0, :]) and np.all(q < self.limits[1, :]):
            return True

        return False

    def sample(self, mode: "Mode") -> NDArray:
        q = (
            np.random.rand(len(self.limits[0, :]))
            * (self.limits[1, :] - self.limits[0, :])
            + self.limits[0, :]
        )
        return q

    def serialize(self) -> List:
        return self.limits.tolist()

    @classmethod
    def from_data(cls, data):
        return GoalRegion(np.array(data))


class ConditionalGoal(Goal):
    def __init__(self, conditions, goals, robot_idx: int = 0):
        self.conditions = [np.asarray(c, dtype=float).reshape(-1) for c in conditions]
        self.goals = [np.asarray(g, dtype=float).reshape(-1) for g in goals]
        self.robot_idx = int(robot_idx)
        self._cond_mat = np.ascontiguousarray(np.vstack(self.conditions)) if self.conditions else None
        self._match_cache: Dict[Tuple[int, float], Optional[int]] = {}

    def _entry_q(self, mode: "Mode") -> Optional[NDArray]:
        """Configuration of ``self.robot_idx`` when this robot entered its current task."""
        if mode is None:
            return None
        tid = mode.task_ids[self.robot_idx]
        cur = mode
        while cur.prev_mode is not None and cur.prev_mode.task_ids[self.robot_idx] == tid:
            cur = cur.prev_mode
        if cur.entry_configuration is None:
            return None
        return np.asarray(cur.entry_configuration[self.robot_idx], dtype=float).reshape(-1)

    def matched_index(self, mode: "Mode", tolerance: float = 1e-6) -> Optional[int]:
        if mode is None or self._cond_mat is None:
            return None
        key = (mode.id, float(tolerance))
        if key in self._match_cache:
            return self._match_cache[key]
        entry_q = self._entry_q(mode)
        if entry_q is None:
            return None
        diff = self._cond_mat - entry_q
        d2 = np.einsum("ij,ij->i", diff, diff)
        best_idx = int(np.argmin(d2))
        res = best_idx if float(d2[best_idx]) < float(tolerance) * float(tolerance) else None
        if len(self._match_cache) >= 8192:
            self._match_cache.clear()
        self._match_cache[key] = res
        return res

    def satisfies_constraints(self, q: NDArray, mode: "Mode", tolerance: float) -> bool:
        idx = self.matched_index(mode, tolerance=max(float(tolerance), 1e-6))
        if idx is None:
            return False
        diff = self.goals[idx] - q
        return bool(float(np.dot(diff, diff)) < float(tolerance) * float(tolerance))

    def sample(self, mode: "Mode") -> NDArray:
        idx = self.matched_index(mode, tolerance=1e-6)
        if idx is not None:
            return self.goals[idx]
        raise ValueError("No feasible goal in mode")

    def serialize(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "conditions": [np.asarray(c, dtype=float).tolist() for c in self.conditions],
            "goals": [np.asarray(g, dtype=float).tolist() for g in self.goals],
        }
        if self.robot_idx != 0:
            payload["robot_idx"] = self.robot_idx
        return payload

    @classmethod
    def from_data(cls, data):
        return cls(
            [np.asarray(c, dtype=float) for c in data["conditions"]],
            [np.asarray(g, dtype=float) for g in data["goals"]],
            robot_idx=int(data.get("robot_idx", 0)),
        )


class GoalSet(Goal):
    def __init__(self, goals):
        self.goals = goals
        self._goals_mat = (
            np.ascontiguousarray(
                np.vstack([np.asarray(g, dtype=float).reshape(-1) for g in goals])
            )
            if len(goals) > 0
            else None
        )

    def satisfies_constraints(self, q: NDArray, mode: "Mode", tolerance: float) -> bool:
        if self._goals_mat is not None and len(self._goals_mat) == len(self.goals):
            diff = self._goals_mat - q
            d2 = np.einsum("ij,ij->i", diff, diff)
            return bool(float(np.min(d2)) < float(tolerance) * float(tolerance))
        for g in self.goals:
            if np.linalg.norm(g - q) < tolerance:
                return True

        return False

    def sample(self, mode: "Mode") -> NDArray:
        rnd = np.random.randint(0, len(self.goals))
        return self.goals[rnd]

    def serialize(self) -> List:
        return [goal.tolist() for goal in self.goals]

    @classmethod
    def from_data(cls, data):
        return GoalSet([np.array(goal) for goal in data])


class SingleGoal(Goal):
    def __init__(self, goal: NDArray):
        self.goal = goal

    def satisfies_constraints(self, q, mode: "Mode", tolerance: float) -> bool:
        if np.linalg.norm(self.goal - q) < tolerance:
            return True

        return False

    def sample(self, mode: "Mode") -> NDArray:
        return self.goal

    def serialize(self) -> List:
        return self.goal.tolist()

    @classmethod
    def from_data(cls, data):
        return SingleGoal(np.array(data))


GOAL_REGISTRY: Dict[str, type[Goal]] = {
    "SingleGoal": SingleGoal,
    "GoalSet": GoalSet,
    "GoalRegion": GoalRegion,
    "ConditionalGoal": ConditionalGoal,
}


def serialize_goal(goal: Goal) -> Dict[str, Any]:
    name = type(goal).__name__
    if name not in GOAL_REGISTRY:
        raise TypeError(f"Goal type {name!r} is not serializable")
    return {"type": name, "data": goal.serialize()}


def deserialize_goal(payload: Dict[str, Any]) -> Goal:
    name = payload["type"]
    if name not in GOAL_REGISTRY:
        raise ValueError(f"Unsupported goal type: {name!r}")
    return GOAL_REGISTRY[name].from_data(payload["data"])
