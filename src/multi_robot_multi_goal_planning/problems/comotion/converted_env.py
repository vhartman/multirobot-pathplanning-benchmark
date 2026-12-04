"""Independent fixed-goal planning on exported articulated primitive scenes."""
import copy
import json
from dataclasses import asdict, fields
from pathlib import Path
import numpy as np
from ..core.configuration import config_dist, NpConfiguration, compute_linf_dist_1d
from ..costs.joint_space import JointSpaceLength
from ..core.goals import SingleGoal, GoalSet, ConditionalGoal
from .scene import CoMotionScene
from ..core.registry import register
from ..planning_env import (
    BaseProblem,
    BaseModeLogic,
    SequenceMixin,
    DependencyGraphMixin,
    DynamicsType,
    generate_binary_search_indices,
)


class ConvertedPrimitiveEnvironment(BaseProblem):
    has_fast_batch_collision = True

    def __init__(self, source):
        if getattr(source, 'constraints', []) or any(t.constraints for t in source.tasks):
            raise NotImplementedError('Path constraints need a native constraint implementation')
        if source.spec.dynamics != DynamicsType.GEOMETRIC:
            raise NotImplementedError('Only geometric problems are converted')
        if type(source.cost) is not JointSpaceLength:
            raise NotImplementedError('Only joint-space costs are currently exported')
        if any(type(t.goal) not in (SingleGoal, GoalSet, ConditionalGoal) for t in source.tasks):
            raise NotImplementedError('Only fixed goals/goal sets/conditional goals are exported')
        from .from_rai import export_rai_scene
        self.scene = CoMotionScene(export_rai_scene(source))
        for name in ['robots','robot_idx','robot_dims','robot_joints','limits','start_pos','tasks','spec','cost',
                     'collision_resolution','collision_tolerance','manipulating_env','sequence','graph','safe_pose']:
            if hasattr(source, name):
                setattr(self, name, copy.deepcopy(getattr(source, name)))
        self.constraints = []
        BaseProblem.__init__(self)
        BaseModeLogic.__init__(self)

    def __deepcopy__(self, memo):
        result = type(self).__new__(type(self))
        memo[id(self)] = result
        for name, value in self.__dict__.items():
            if name != '_uniform_sampler':
                setattr(result, name, copy.deepcopy(value, memo))
        result._uniform_sampler = result._make_uniform_sampler()
        return result

    def save(self, path):
        """Freeze the geometry, fixed goals and planning metadata as portable JSON."""
        data = dict(format='comotion-primitive-problem-v1', scene=self.scene.definition,
                    robots=self.robots, robot_idx={r: np.asarray(v).tolist() for r,v in self.robot_idx.items()},
                    robot_dims=self.robot_dims, robot_joints=self.robot_joints,
                    limits=self.limits.tolist(), start=self.start_pos.state().tolist(),
                    slices=self.start_pos._array_slice.tolist(), cost=asdict(self.cost),
                    spec={f.name: getattr(self.spec, f.name).value for f in fields(self.spec)},
                    collision_resolution=self.collision_resolution,
                    collision_tolerance=self.collision_tolerance, manipulating_env=self.manipulating_env,
                    tasks=[dict(name=t.name, robots=t.robots, goal_type=type(t.goal).__name__,
                                goal=t.goal.serialize(), type=t.type, frames=t.frames, side_effect=t.side_effect,
                                side_effect_data=None if t.side_effect_data is None else np.asarray(t.side_effect_data).tolist())
                           for t in self.tasks])
        if isinstance(self, SequenceMixin):
            data['sequence'] = self.sequence
        elif isinstance(self, DependencyGraphMixin):
            data['dependencies'] = {k: sorted(v) for k,v in self.graph.dependencies.items()}
        else:
            raise NotImplementedError('Unsupported mode logic')
        if hasattr(self, 'safe_pose'):
            data['safe_pose'] = {r: np.asarray(v).tolist() for r,v in self.safe_pose.items()}
        Path(path).write_text(json.dumps(data, indent=2) + '\n')

    @classmethod
    def load(cls, path):
        """Load a frozen problem without constructing a RAI scene or recomputing goals."""
        from ..planning_env import Task, ProblemSpec
        from ..core.dependency_graph import DependencyGraph
        data = json.loads(Path(path).read_text())
        if data.get('format') != 'comotion-primitive-problem-v1':
            raise ValueError('Unsupported primitive problem format')
        if ('sequence' in data) == ('dependencies' in data):
            raise ValueError('Expected one mode-logic specification')
        typ = ConvertedSequenceEnvironment if 'sequence' in data else ConvertedDependencyEnvironment
        env = typ.__new__(typ)
        env.scene = CoMotionScene(data['scene'])
        for name in ('robots', 'robot_dims', 'robot_joints', 'collision_resolution',
                     'collision_tolerance', 'manipulating_env'):
            setattr(env, name, data[name])
        env.robot_idx = {r: np.array(v, dtype=int) for r,v in data['robot_idx'].items()}
        env.limits = np.array(data['limits'])
        env.start_pos = NpConfiguration(np.array(data['start']), data['slices'])
        env.cost = JointSpaceLength(**data['cost'])
        env.spec = ProblemSpec(**{f.name: f.type(data['spec'][f.name]) for f in fields(ProblemSpec)})
        goal_types = {'SingleGoal': SingleGoal, 'GoalSet': GoalSet, 'ConditionalGoal': ConditionalGoal}
        env.tasks = []
        for saved in data['tasks']:
            record = saved.copy()
            record['goal'] = goal_types[record.pop('goal_type')].from_data(record['goal'])
            if record['side_effect_data'] is not None:
                record['side_effect_data'] = np.asarray(record['side_effect_data'])
            env.tasks.append(Task(**record))
        if 'sequence' in data:
            env.sequence = data['sequence']
        else:
            env.graph = DependencyGraph()
            for name in data['dependencies']:
                env.graph.add_node(name)
            for name, dependencies in data['dependencies'].items():
                for dependency in dependencies:
                    env.graph.add_dependency(name, dependency)
        if 'safe_pose' in data:
            env.safe_pose = {r: np.asarray(v) for r,v in data['safe_pose'].items()}
        env.constraints = []
        BaseProblem.__init__(env)
        BaseModeLogic.__init__(env)
        return env

    def get_kinematic_chain(self, mode, frame_name):
        return self.scene.get_kinematic_chain(mode, frame_name)

    def get_scenegraph_info_for_mode(self, mode, is_start_mode=False):
        if not self.manipulating_env:
            return {}
        return self.scene.scenegraph_info(mode)

    def set_to_mode(self, mode):
        self.scene.set_mode(mode)
        self.prev_mode = mode

    def is_collision_free(self, q=None, mode=None, collision_tolerance=None):
        return self.scene.valid(q, mode, collision_tolerance)

    def is_collision_free_np(self, q=None, m=None, collision_tolerance=None, set_mode=True):
        return self.scene.valid(q, m, collision_tolerance, set_mode=set_mode)

    def is_collision_free_for_robot(self, r, q, m=None, collision_tolerance=None, set_mode=True):
        return self.scene.valid(q, m, collision_tolerance, set_mode=set_mode, robots=r)

    def is_edge_collision_free(self, q1, q2, m, resolution=None, tolerance=None,
                               include_endpoints=False, N_start=0, N_max=None, N=None):
        resolution = self.collision_resolution if resolution is None else resolution
        if not np.isfinite(resolution) or resolution <= 0:
            raise ValueError('Invalid collision resolution')
        a = q1.q if type(q1) is NpConfiguration else q1.state()
        b = q2.q if type(q2) is NpConfiguration else q2.state()
        N = max(2, int(compute_linf_dist_1d(a, b) / resolution) + 1) if N is None else N
        N_max = N if N_max is None else min(N, N_max)
        if N < 2 or not 0 <= N_start <= N_max <= N:
            raise ValueError('Invalid edge sample range')
        return self.scene.edge_valid(a, b, m, N, N_start,
                                     N_max, include_endpoints, tolerance)

    def batch_is_collision_free(self, qs, mode=None, collision_tolerance=None):
        return self.scene.batch_valid(qs, mode, collision_tolerance)

    def batch_is_edge_collision_free(self, edges, *, include_endpoints=False, resolution=None, tolerance=None):
        """Batch same-mode edges directly through CoMotion's native C++ batch_edge_valid.

        Consecutive mode groups retain attachment-update order and check the exact
        same binary lattice as is_edge_collision_free.
        """
        resolution = self.collision_resolution if resolution is None else resolution
        if not np.isfinite(resolution) or resolution <= 0:
            raise ValueError('Invalid collision resolution')
        if not edges:
            return np.empty(0, dtype=bool)
        free = np.empty(len(edges), dtype=bool)
        dim = self.scene._dim
        inv_res = 1.0 / resolution
        begin = 0
        while begin < len(edges):
            mode = edges[begin][2]
            end = begin + 1
            while end < len(edges) and edges[end][2] is mode:
                end += 1
            count = end - begin
            starts = np.empty((count, dim), dtype=np.float64)
            ends = np.empty((count, dim), dtype=np.float64)
            counts = np.empty(count, dtype=np.int32)
            for k, (a_cfg, b_cfg, _) in enumerate(edges[begin:end]):
                a = a_cfg.q if type(a_cfg) is NpConfiguration else (a_cfg.state() if hasattr(a_cfg, 'state') else np.asarray(a_cfg, dtype=np.float64))
                b = b_cfg.q if type(b_cfg) is NpConfiguration else (b_cfg.state() if hasattr(b_cfg, 'state') else np.asarray(b_cfg, dtype=np.float64))
                starts[k] = a
                ends[k] = b
                n = int(compute_linf_dist_1d(a, b) * inv_res) + 1
                counts[k] = 2 if n < 2 else n
            free[begin:end] = self.scene.batch_edge_valid(
                starts, ends, mode, counts,
                include_endpoints=include_endpoints,
                tolerance=tolerance,
            )
            begin = end
        return free

    def show(self, blocking=True):
        raise NotImplementedError('Replay saved paths with the original scene viewer')

    def show_config(self, q, blocking=True):
        raise NotImplementedError('Replay saved paths with the original scene viewer')

    def display_path(self, path, **kwargs):
        raise NotImplementedError('Replay saved paths with the original scene viewer')


class ConvertedSequenceEnvironment(SequenceMixin, ConvertedPrimitiveEnvironment):
    def __init__(self, source):
        ConvertedPrimitiveEnvironment.__init__(self, source)


class ConvertedDependencyEnvironment(DependencyGraphMixin, ConvertedPrimitiveEnvironment):
    def __init__(self, source):
        ConvertedPrimitiveEnvironment.__init__(self, source)




def load_comotion_problem(path):
    return ConvertedPrimitiveEnvironment.load(path)
