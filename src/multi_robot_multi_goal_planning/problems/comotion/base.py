"""Collision-query infrastructure for static CoMotion planning environments."""
import copy
import numpy as np

from ..planning_env import BaseProblem
from ..core.configuration import NpConfiguration, compute_linf_dist_1d


class CoMotionEnvironment(BaseProblem):
    has_fast_batch_collision = True

    def __deepcopy__(self, memo):
        result = type(self).__new__(type(self))
        memo[id(self)] = result
        for key, value in self.__dict__.items():
            if key not in ("_uniform_sampler", "C"):
                setattr(result, key, copy.deepcopy(value, memo))
        if result.backend == "vamp":
            result._collision_scene.kernel.set_optimized(result._collision_optimized)
        result._uniform_sampler = result._make_uniform_sampler()
        return result

    @staticmethod
    def _flat(q):
        if type(q) is NpConfiguration:
            return q.q
        arr = q.state() if hasattr(q, "state") else q
        if isinstance(arr, np.ndarray) and arr.dtype == np.float64:
            return arr
        return np.asarray(arr, dtype=np.float64)

    def get_scenegraph_info_for_mode(self, mode, is_start_mode=False):
        return {}

    def set_to_mode(self, mode):
        # All modes have the same geometry; only their goal constraints change.
        pass

    def is_collision_free(self, q, mode=None, collision_tolerance=None):
        arr = q.q if type(q) is NpConfiguration else self._flat(q)
        scene = self._collision_scene
        if collision_tolerance is None:
            return scene._state_valid(arr)
        return scene._state_valid(arr, scene._initial, scene._empty_group, collision_tolerance)

    def is_collision_free_for_robot(self, r, q, m=None, collision_tolerance=None, set_mode=True):
        scene = self._collision_scene
        if isinstance(r, str):
            group = [scene._robot_index[r]]
        else:
            group = [scene._robot_index[name] for name in r]
            if not group:
                return True
        arr = q.q if type(q) is NpConfiguration else self._flat(q)
        return scene._state_valid(
            arr, scene._initial, group,
            0.0 if collision_tolerance is None else collision_tolerance)

    def batch_is_collision_free(self, qs, mode=None, collision_tolerance=None):
        scene = self._collision_scene
        if isinstance(qs, np.ndarray):
            arr = qs if qs.dtype == np.float64 else np.asarray(qs, dtype=np.float64)
            if arr.size == 0:
                arr = np.empty((0, scene._dim), dtype=np.float64)
            elif arr.ndim == 1:
                arr = arr.reshape(1, -1)
        else:
            arr = np.asarray([self._flat(q) for q in qs], dtype=np.float64).reshape(-1, scene._dim)
        return scene._batch_valid(
            arr, scene._initial, scene._empty_group, True,
            0.0 if collision_tolerance is None else collision_tolerance)

    def set_collision_optimizations(self, enabled=True, *, edge_kernel=None):
        if self.backend != "vamp":
            raise ValueError("Cached SIMD validation is available for the VAMP backend only")
        if edge_kernel is not None:
            raise ValueError("Explicit-grid edge checks use the common native kernel; legacy motion kernels are available through RobotScene")
        self._collision_scene.kernel.set_optimized(bool(enabled))
        self._collision_optimized = bool(enabled)

    def is_edge_collision_free(self, q1, q2, mode=None, resolution=None, tolerance=None,
                               include_endpoints=False, N_start=0, N_max=None, N=None):
        resolution = self.collision_resolution if resolution is None else resolution
        if not np.isfinite(resolution) or resolution <= 0:
            raise ValueError('Invalid collision resolution')
        a = q1.q if type(q1) is NpConfiguration else self._flat(q1)
        b = q2.q if type(q2) is NpConfiguration else self._flat(q2)
        n = max(2, int(compute_linf_dist_1d(a, b) / resolution) + 1) if N is None else N
        stop = n if N_max is None else min(n, N_max)
        if n < 2 or not 0 <= N_start <= stop <= n:
            raise ValueError('Invalid edge sample range')
        return self._collision_scene.edge_valid(
            a, b, mode, n, N_start, stop, include_endpoints, tolerance)

    def batch_is_edge_collision_free(self, edges, *, include_endpoints=False, resolution=None, tolerance=None):
        if not edges:
            return np.empty(0, dtype=bool)
        resolution = self.collision_resolution if resolution is None else resolution
        if not np.isfinite(resolution) or resolution <= 0:
            raise ValueError('Invalid collision resolution')
        starts = np.empty((len(edges), self._collision_scene._dim), dtype=np.float64)
        ends = np.empty_like(starts)
        counts = np.empty(len(edges), dtype=np.int32)
        inv_res = 1.0 / resolution
        for i, edge in enumerate(edges):
            a = edge[0].q if type(edge[0]) is NpConfiguration else self._flat(edge[0])
            b = edge[1].q if type(edge[1]) is NpConfiguration else self._flat(edge[1])
            starts[i] = a
            ends[i] = b
            n = int(compute_linf_dist_1d(a, b) * inv_res) + 1
            counts[i] = 2 if n < 2 else n
        return self._collision_scene.batch_edge_valid(
            starts, ends, None, counts, include_endpoints=include_endpoints, tolerance=tolerance
        )

    def display_path(self, path, **kwargs):
        raise NotImplementedError('No viewer is installed for CoMotion robot scenes')

    def show(self, blocking=False):
        return self.show_config(self.start_pos, blocking=blocking)

    def show_config(self, q, blocking=False):
        raise NotImplementedError('No viewer is installed for CoMotion robot scenes')
