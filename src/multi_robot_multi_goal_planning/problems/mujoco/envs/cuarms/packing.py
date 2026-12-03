"""Registered cuArms-inspired and cuArms-compatible tabletop problems."""
from multi_robot_multi_goal_planning.problems.core.registry import register
from multi_robot_multi_goal_planning.problems.mujoco.envs.roboballet.env import make_roboballet_environment

register([
    # Existing cuArms-inspired packing presets (unchanged defaults; pass variant="cuarms" for exact cuArms layout)
    ('cuarms.pack', {'kind': 'pack'}),
    ('cuarms.unpack', {'kind': 'unpack'}),
    ('cuarms.pack_sequence', {'kind': 'pack', 'task_order': 'random-sequence'}),
    ('cuarms.unpack_sequence', {'kind': 'unpack', 'task_order': 'random-sequence'}),
    # Additional NVlabs/cuarms tabletop benchmarks
    ('cuarms.stack', {'kind': 'stack'}),
    ('cuarms.stack_sequence', {'kind': 'stack', 'task_order': 'random-sequence'}),
    ('cuarms.hold', {'kind': 'hold'}),
    ('cuarms.hold_sequence', {'kind': 'hold', 'task_order': 'random-sequence'}),
    ('cuarms.pick_and_place', {'kind': 'pick_and_place'}),
    ('cuarms.pick_and_place_sequence', {'kind': 'pick_and_place', 'task_order': 'random-sequence'}),
])(make_roboballet_environment)
