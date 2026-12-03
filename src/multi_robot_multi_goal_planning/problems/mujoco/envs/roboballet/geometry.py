"""Collision-geometry alternatives retaining the released visual meshes.

Generic box/capsule fits enclose the fitted convex mesh pieces. The supplied
Panda capsule and sphere models instead replace moving links and use their own
self-collision exclusions; they are not guaranteed mesh enclosures. These Panda
variants retain precise hands, fingers and welding tools. Audit resulting paths
against source geometry and report goal feasibility separately.
"""

import math
import re
import mujoco
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
import trimesh


def default_panda_sphere_model(*, include_weld_tool: bool = True) -> dict:
    """Built-in Panda collision spheres (VAMP, Apache-2.0) and weld-tool spheres (RoboBallet, CC-BY-4.0).

    Link1..link7 centers and radii come from KavrakiLab/vamp (`panda_spherized.urdf`,
    Apache-2.0). Weld-tool spheres cover RoboBallet's `tool/tool_base`, `tool/tool_arm`,
    and `tool/tool_tip` bodies (CC-BY-4.0). `link0` keeps its exact base geometry so it
    never protrudes below a mounting table.
    """
    half_pi = math.pi / 2.0
    joints = {
        "link1": {"position": [0.0, 0.0, 0.333], "rpy": [0.0, 0.0, 0.0]},
        "link2": {"position": [0.0, 0.0, 0.0], "rpy": [-half_pi, 0.0, 0.0]},
        "link3": {"position": [0.0, -0.316, 0.0], "rpy": [half_pi, 0.0, 0.0]},
        "link4": {"position": [0.0825, 0.0, 0.0], "rpy": [half_pi, 0.0, 0.0]},
        "link5": {"position": [-0.0825, 0.384, 0.0], "rpy": [-half_pi, 0.0, 0.0]},
        "link6": {"position": [0.0, 0.0, 0.0], "rpy": [half_pi, 0.0, 0.0]},
        "link7": {"position": [0.088, 0.0, 0.0], "rpy": [half_pi, 0.0, 0.0]},
    }
    links = {
        "link1": [
            {"position": [0.0, -0.08, 0.0], "radius": 0.06},
            {"position": [0.0, -0.03, 0.0], "radius": 0.06},
            {"position": [0.0, 0.0, -0.12], "radius": 0.06},
            {"position": [0.0, 0.0, -0.17], "radius": 0.06},
        ],
        "link2": [
            {"position": [0.0, 0.0, 0.03], "radius": 0.06},
            {"position": [0.0, 0.0, 0.08], "radius": 0.06},
            {"position": [0.0, -0.12, 0.0], "radius": 0.06},
            {"position": [0.0, -0.17, 0.0], "radius": 0.06},
        ],
        "link3": [
            {"position": [0.0, 0.0, -0.1], "radius": 0.06},
            {"position": [0.0, 0.0, -0.06], "radius": 0.05},
            {"position": [0.08, 0.06, 0.0], "radius": 0.055},
            {"position": [0.08, 0.02, 0.0], "radius": 0.055},
        ],
        "link4": [
            {"position": [-0.08, 0.095, 0.0], "radius": 0.06},
            {"position": [0.0, 0.0, 0.02], "radius": 0.055},
            {"position": [0.0, 0.0, 0.06], "radius": 0.055},
            {"position": [-0.08, 0.06, 0.0], "radius": 0.055},
        ],
        "link5": [
            {"position": [0.0, 0.055, 0.0], "radius": 0.06},
            {"position": [0.0, 0.075, 0.0], "radius": 0.06},
            {"position": [0.0, 0.0, -0.22], "radius": 0.06},
            {"position": [0.0, 0.05, -0.18], "radius": 0.05},
            {"position": [0.01, 0.08, -0.14], "radius": 0.025},
            {"position": [0.01, 0.085, -0.11], "radius": 0.025},
            {"position": [0.01, 0.09, -0.08], "radius": 0.025},
            {"position": [0.01, 0.095, -0.05], "radius": 0.025},
            {"position": [-0.01, 0.08, -0.14], "radius": 0.025},
            {"position": [-0.01, 0.085, -0.11], "radius": 0.025},
            {"position": [-0.01, 0.09, -0.08], "radius": 0.025},
            {"position": [-0.01, 0.095, -0.05], "radius": 0.025},
        ],
        "link6": [
            {"position": [0.0, 0.0, 0.0], "radius": 0.05},
            {"position": [0.08, -0.01, 0.0], "radius": 0.05},
            {"position": [0.08, 0.035, 0.0], "radius": 0.052},
        ],
        "link7": [
            {"position": [0.0, 0.0, 0.07], "radius": 0.05},
            {"position": [0.02, 0.04, 0.08], "radius": 0.025},
            {"position": [0.04, 0.02, 0.08], "radius": 0.025},
            {"position": [0.04, 0.06, 0.085], "radius": 0.02},
            {"position": [0.06, 0.04, 0.085], "radius": 0.02},
        ],
    }
    exclusions = [
        ("link0", "link1"),
        ("link0", "link2"),
        ("link1", "link2"),
        ("link1", "link3"),
        ("link1", "link4"),
        ("link2", "link3"),
        ("link2", "link4"),
        ("link3", "link4"),
        ("link3", "link6"),
        ("link4", "link5"),
        ("link4", "link6"),
        ("link4", "link7"),
        ("link5", "link6"),
        ("link5", "link7"),
        ("link6", "link7"),
        # Hand/finger neighbor exclusions (applied only when those bodies exist).
        ("link5", "hand"),
        ("link6", "hand"),
        ("link7", "hand"),
        ("link7", "left_finger"),
        ("link7", "right_finger"),
        ("hand", "left_finger"),
        ("hand", "right_finger"),
        ("left_finger", "right_finger"),
    ]
    if include_weld_tool:
        links["tool/tool_base"] = [
            {"position": [-0.02800064784528368, -0.005242362407845057, 0.011877221097222215], "radius": 0.01574735399840719},
            {"position": [0.022962622130737905, 0.02751567525310416, 0.01167234859956373], "radius": 0.01567403161778272},
            {"position": [-0.026152552181661643, -0.027361487288495065, 0.011631284183995385], "radius": 0.015631649053334758},
            {"position": [0.027127363004195545, -0.012492411005704432, 0.011781034912323875], "radius": 0.01579189519671039},
            {"position": [-0.0062358148044653755, 0.027966568750061538, 0.01176117857202149], "radius": 0.015763432490907166},
            {"position": [-0.028948370992851725, 0.013333304194864806, 0.010799409633491852], "radius": 0.014799699469182012},
            {"position": [0.00989780269473899, -0.02782380088248023, 0.011782741339705438], "radius": 0.015793107713102224},
            {"position": [-0.0034292759105095934, 0.009993470940345375, 0.012152723415497675], "radius": 0.01615369813001606},
            {"position": [-0.01091853102860669, -0.02848836033978817, 0.012271672275664267], "radius": 0.015268643721830297},
            {"position": [0.02828501720920845, 0.0003448347767259774, 0.011457559158757813], "radius": 0.015459385019043145},
            {"position": [0.011296741580578735, -0.010299140185523099, 0.012074288210630536], "radius": 0.01607565814078918},
            {"position": [0.015291562755622889, 0.01473816886816856, 0.011956639937403108], "radius": 0.015958117080276966},
            {"position": [0.031869313228075236, 0.0310085117672729, 0.007877467362400378], "radius": 0.011879389419008454},
            {"position": [0.029261648961750614, -0.024390937793755826, 0.012777957722532249], "radius": 0.014477352580579174},
            {"position": [-0.015517728703563041, -0.0030024994508532216, 0.012065661614749222], "radius": 0.016066311900425255},
            {"position": [0.028943314375334983, 0.016376653428733873, 0.012649207714294045], "radius": 0.014795687166994807},
            {"position": [-0.014631388210627226, 0.0253033227631871, 0.011803582517165704], "radius": 0.01580425659046731},
            {"position": [0.004508905114701972, 0.03180344925482444, 0.007925371674631454], "radius": 0.011926559434903268},
            {"position": [-0.03388907710163164, 0.024846989826798654, 0.00585997099659878], "radius": 0.009860128235815113},
            {"position": [-0.027588615620415133, -0.017768069405883172, 0.01172260539803389], "radius": 0.0157317607707582},
            {"position": [-0.003208370765260667, -0.018495022921091422, 0.011980786128482405], "radius": 0.015990637287465297},
            {"position": [0.000686220513543969, 0.00013255530645259726, 0.032986177792717654], "radius": 0.011307941566744056},
        ]
        links["tool/tool_arm"] = [
            {"position": [-0.00021799247516355886, 0.00021681937199354451, 0.007530834534936716], "radius": 0.012049976865923778},
            {"position": [2.095509404283322e-06, 3.4078066300704396e-06, 0.02435110187686544], "radius": 0.01199016473738131},
            {"position": [7.315916550003701e-05, -9.434676666454297e-05, 0.08331767534312332], "radius": 0.010723603451468338},
            {"position": [-2.7633007936447287e-05, -3.5226525639645706e-05, 0.06758968461237208], "radius": 0.01109991247085709},
            {"position": [0.00035770014749655476, -3.171784652782322e-05, 0.04606517269869943], "radius": 0.011206257015042406},
            {"position": [-0.0007034402898954948, -0.001189345983080999, 0.05938353314299402], "radius": 0.009954358118540948},
            {"position": [0.0004991223818799776, 0.00023170571590178828, 0.03649958198813774], "radius": 0.01122323864809079},
            {"position": [0.0012482089677397653, -0.002106819526797331, 0.003928943601698863], "radius": 0.009969594360612292},
            {"position": [-0.0010819383493786642, 0.0020295744380833085, 0.0877662220840276], "radius": 0.00845466545774334},
            {"position": [-0.001963172596753938, 0.003734217971322921, 0.0021951872786367347], "radius": 0.00823582982512657},
            {"position": [-0.0013199426133851501, -0.0035154063749022624, 0.08926052869829527], "radius": 0.006960358843475666},
            {"position": [-0.0034927182315787004, -0.001218482077679702, 0.0027600573242675236], "radius": 0.008800991968414489},
            {"position": [0.0033614387843592993, -0.0010406172789456582, 0.089030186113785], "radius": 0.007190701427985927},
            {"position": [0.004569550062494332, 0.0030749345917725096, 0.0009459825400378841], "radius": 0.006986665675493282},
        ]
        links["tool/tool_tip"] = [
            {"position": [9.21096791202088e-05, -4.7386572087082524e-07, 0.016287530892900633], "radius": 0.008156240131523163},
            {"position": [0.0014466390946071051, -0.000561053155678524, 0.023991695758435957], "radius": 0.005892754247633227},
            {"position": [-1.9407025870903224e-05, -0.0001523622953409024, 0.01566267510052736], "radius": 0.008172697629631544},
            {"position": [0.0002208714360835615, -0.0005310879666985107, 0.003886970807798207], "radius": 0.00993258801382035},
            {"position": [-0.0009322129246383544, 0.0005045039546600297, 0.00371545776616709], "radius": 0.009761074972189233},
            {"position": [0.0010754175291674993, 0.0006762459923124373, 0.003660674328711258], "radius": 0.00971162514940498},
            {"position": [-0.000866889115143367, -0.0028080887236938135, 0.002551550423978705], "radius": 0.008597197264181563},
        ]
        exclusions.extend([
            ("link6", "tool/tool_base"),
            ("link6", "tool/tool_arm"),
            ("link6", "tool/tool_tip"),
            ("link7", "tool/tool_base"),
            ("link7", "tool/tool_arm"),
            ("link7", "tool/tool_tip"),
            ("tool/tool_base", "tool/tool_arm"),
            ("tool/tool_base", "tool/tool_tip"),
            ("tool/tool_arm", "tool/tool_tip"),
        ])
    return {"joints": joints, "links": links, "exclusions": exclusions}


def fit_primitive(vertices, allow_capsule=True):
    points = np.unique(np.asarray(vertices, dtype=float), axis=0)
    hull = ConvexHull(points)
    points = points[hull.vertices]
    transform, spans = trimesh.bounds.oriented_bounds(points)
    pose = np.linalg.inv(transform)
    spans = np.maximum(spans, 1e-7) + 2e-7
    local = (points - pose[:3, 3]) @ pose[:3, :3]
    if np.max(np.abs(local) - spans / 2) > 1e-8:
        raise ValueError("Box fit does not contain collision vertices")
    box = dict(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=spans / 2,
        pos=pose[:3, 3],
        rotation=pose[:3, :3],
        volume=np.prod(spans),
    )
    if not allow_capsule:
        return box
    # Try all OBB axes; retain the smallest containing capsule.
    best = box
    for axis in range(3):
        z = pose[:3, axis]
        x = pose[:3, (axis + 1) % 3]
        y = np.cross(z, x)
        R = np.column_stack([x, y, z])
        center = points.mean(axis=0)
        q = (points - center) @ R
        radius = float(np.max(np.linalg.norm(q[:, :2], axis=1))) + 1e-7
        reach = np.sqrt(np.maximum(0, radius**2 - np.sum(q[:, :2] ** 2, axis=1)))
        low = float(np.min(q[:, 2] + reach))
        high = float(np.max(q[:, 2] - reach))
        if low > high:
            low = high = (low + high) / 2
        length = high - low
        pos = center + z * (low + high) / 2
        volume = math.pi * radius**2 * length + 4 / 3 * math.pi * radius**3
        if volume < best["volume"]:
            best = dict(
                type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                size=np.array([radius, length / 2, 0.0]),
                pos=pos,
                rotation=R,
                volume=volume,
            )
    return best


def partition_hull(points, count):
    """Split a convex solid; include cut-plane vertices, not just input samples."""
    parts = [np.unique(points, axis=0)]
    while len(parts) < count:
        scores = []
        for p in parts:
            hull = ConvexHull(p)
            _, spans = trimesh.bounds.oriented_bounds(p[hull.vertices])
            scores.append(max(0.0, np.prod(spans) - hull.volume))
        i = int(np.argmax(scores))
        if scores[i] < 1e-10:
            break
        p = parts.pop(i)
        hull = ConvexHull(p)
        T, spans = trimesh.bounds.oriented_bounds(p[hull.vertices])
        axis = T[int(np.argmax(spans)), :3]
        d = p @ axis
        cut = (d.min() + d.max()) / 2
        edges = set()
        for tri in hull.simplices:
            for j in range(3):
                edges.add(tuple(sorted((int(tri[j]), int(tri[(j + 1) % 3])))))
        intersections = []
        for a, b in edges:
            if (d[a] - cut) * (d[b] - cut) < 0:
                intersections.append(
                    p[a] + (p[b] - p[a]) * (cut - d[a]) / (d[b] - d[a])
                )
        cross = np.asarray(intersections).reshape(-1, 3)
        parts.extend(
            [
                np.unique(np.vstack([p[d <= cut], cross]), axis=0),
                np.unique(np.vstack([p[d >= cut], cross]), axis=0),
            ]
        )
    return parts


def compile_geometry(spec, geometry="source", sphere_model=None, preserve_meshes=()):
    if geometry not in ("source", "primitives", "panda_capsules", "panda_spheres"):
        raise ValueError("Unknown collision geometry variant")
    if geometry == "source":
        return spec.compile()
    # Stable names let us map compiled mesh coordinates back to their spec.
    for i, g in enumerate(spec.geoms):
        if not g.name:
            g.name = f"primitive_source_{i}"
    # Keep handles: adding geoms invalidates name-to-index lookup in MuJoCo 3.3.5.
    model = spec.compile()
    cache = {}
    source_geoms = {g.name: g for g in spec.geoms}
    capsule_bodies = {}
    sphere_bodies = {}
    if geometry == "panda_spheres":
        if sphere_model is None:
            sphere_model = default_panda_sphere_model()
        body_names = {model.body(b).name for b in range(model.nbody)}
        for b in range(model.nbody):
            match = re.fullmatch(r"(panda\d+)/(.+)", model.body(b).name)
            if not match:
                continue
            robot, link = match.groups()
            if link not in sphere_model["links"]:
                continue
            if link in sphere_model.get("joints", {}):
                joint = sphere_model["joints"][link]
                expected = Rotation.from_euler("xyz", joint["rpy"]).as_matrix()
                actual = Rotation.from_quat(np.roll(model.body_quat[b], -1)).as_matrix()
                if not np.allclose(
                    model.body_pos[b], joint["position"], atol=1e-5
                ) or not np.allclose(actual, expected, atol=1e-5):
                    raise ValueError(f"Sphere-model frame mismatch for {robot}/{link}")
            sphere_bodies[b] = (robot, link)
    if geometry == "panda_capsules":
        # Use the shipped RAI Panda capsule model, with its two-joint
        # neighborhood exclusions. It is an approximation, not an enclosure.
        import robotic as ry

        canonical = ry.Config()
        canonical.addFile(ry.raiPath("panda/panda.g"))

        for b in range(model.nbody):
            name = model.body(b).name
            # The shipped base capsule extends below the mounting plane.
            # Retain the enclosing fit for link0 at the release's table height.
            match = re.fullmatch(r"(panda\d+)/link([1-7])", name)
            if match:
                capsule_bodies[b] = (match[1], int(match[2]))
    for g in range(model.ngeom):
        if model.geom_type[g] != int(mujoco.mjtGeom.mjGEOM_MESH) or not (
            model.geom_contype[g] or model.geom_conaffinity[g]
        ):
            continue
        if model.geom(g).name in preserve_meshes:
            continue
        geom_body = int(model.geom_bodyid[g])
        named_body = geom_body
        while named_body and not model.body(named_body).name:
            named_body = int(model.body_parentid[named_body])
        if (
            geom_body in capsule_bodies
            or geom_body in sphere_bodies
            or named_body in sphere_bodies
        ):
            geom = source_geoms[model.geom(g).name]
            geom.contype = geom.conaffinity = 0
            continue
        mid = int(model.geom_dataid[g])
        body = model.body(named_body).name
        if (
            (geometry != "panda_spheres" and body.endswith(("/hand", "/left_finger", "/right_finger")))
            or (geometry == "panda_capsules" and "/tool" in body)
        ):
            continue
        if geometry == "panda_spheres" and body.endswith(("/link0", "/hand", "/left_finger", "/right_finger")):
            # Replace remaining non-sphere robot meshes with a single tight OBB
            # so panda_spheres scenes have 100% primitive geometry (CoMotion-compatible)
            # without protruding below mounting planes or into the finger grasp gap.
            # Disable the mesh geom and add a fresh box geom (mutating a compiled
            # mesh geom in place triggers MuJoCo 3.3.x to keep its cached mesh).
            start = int(model.mesh_vertadr[mid])
            n = int(model.mesh_vertnum[mid])
            points = model.mesh_vert[start : start + n].astype(float)
            points = points[ConvexHull(points).vertices]
            fit = fit_primitive(points, allow_capsule=False)
            original = source_geoms[model.geom(g).name]
            R = Rotation.from_quat(np.roll(model.geom_quat[g], -1)).as_matrix()
            original.contype = original.conaffinity = 0
            original.parent.add_geom(
                name=f"{original.name}_obb",
                type=fit["type"],
                size=fit["size"],
                pos=model.geom_pos[g] + R @ fit["pos"],
                quat=np.roll(Rotation.from_matrix(R @ fit["rotation"]).as_quat(), 1),
                contype=int(model.geom_contype[g]),
                conaffinity=int(model.geom_conaffinity[g]),
                group=int(model.geom_group[g]),
                rgba=model.geom_rgba[g],
            )
            continue
        ancestor = int(model.geom_bodyid[g])
        robot = False
        while ancestor:
            if model.body(ancestor).name.startswith("panda"):
                robot = True
                break
            ancestor = int(model.body_parentid[ancestor])
        if not robot:
            # The bench is axis-aligned in its body frame. A minimum-volume
            # rotated box can protrude above its flat mounting surface.
            start = int(model.mesh_vertadr[mid])
            n = int(model.mesh_vertnum[mid])
            R = Rotation.from_quat(np.roll(model.geom_quat[g], -1)).as_matrix()
            points = model.mesh_vert[start : start + n] @ R.T + model.geom_pos[g]
            lo, hi = points.min(axis=0), points.max(axis=0)
            target = source_geoms[model.geom(g).name]
            target.type = mujoco.mjtGeom.mjGEOM_BOX
            target.meshname = ""
            target.pos = (lo + hi) / 2
            target.quat = [1, 0, 0, 0]
            target.size = (hi - lo) / 2 + 1e-7
            continue
        key = (mid, robot)
        if key not in cache:
            start = int(model.mesh_vertadr[mid])
            n = int(model.mesh_vertnum[mid])
            points = model.mesh_vert[start : start + n].astype(float)
            points = points[ConvexHull(points).vertices]
            cache[key] = [
                fit_primitive(part, robot)
                for part in partition_hull(points, 8 if robot else 32)
            ]
        original = source_geoms[model.geom(g).name]
        R = Rotation.from_quat(np.roll(model.geom_quat[g], -1)).as_matrix()
        for i, fit in enumerate(cache[key]):
            target = (
                original
                if i == 0
                else original.parent.add_geom(
                    name=f"{original.name}_part_{i}",
                    contype=int(model.geom_contype[g]),
                    conaffinity=int(model.geom_conaffinity[g]),
                    group=int(model.geom_group[g]),
                    rgba=model.geom_rgba[g],
                )
            )
            target.type = fit["type"]
            target.meshname = ""
            target.size = fit["size"]
            target.pos = model.geom_pos[g] + R @ fit["pos"]
            target.quat = np.roll(
                Rotation.from_matrix(R @ fit["rotation"]).as_quat(), 1
            )
    if geometry == "panda_spheres":
        for b, (robot, link) in sphere_bodies.items():
            safe_link = link.replace("/", "_")
            for i, sphere in enumerate(sphere_model["links"][link]):
                spec.body(model.body(b).name).add_geom(
                    name=f"{robot}/panda_sphere_{safe_link}_{i}",
                    type=mujoco.mjtGeom.mjGEOM_SPHERE,
                    size=[sphere["radius"], 0, 0],
                    pos=sphere["position"],
                    contype=1,
                    conaffinity=1,
                    group=3,
                    rgba=[0.4, 0.6, 0.8, 0.0],
                )
        for robot in sorted({robot for robot, _ in sphere_bodies.values()}):
            for a, b in sphere_model["exclusions"]:
                ba, bb = f"{robot}/{a}", f"{robot}/{b}"
                if ba in body_names and bb in body_names:
                    spec.add_exclude(bodyname1=ba, bodyname2=bb)
    if geometry == "panda_capsules":
        for b, (robot, link) in capsule_bodies.items():
            frame = canonical.getFrame(f"panda_coll{link}")
            size = frame.getSize()
            spec.body(model.body(b).name).add_geom(
                name=f"{robot}/panda_capsule_{link}",
                type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                size=[size[-1], size[-2] / 2, 0],
                pos=frame.getRelativePosition(),
                quat=frame.getRelativeQuaternion(),
                contype=1,
                conaffinity=1,
                group=3,
                rgba=[0.4, 0.6, 0.8, 0.0],
            )
        # The supplied capsule model excludes its two-joint neighborhood,
        # including the fixed base (MuJoCo does not auto-exclude world parents).
        base_bodies = {
            model.body(f"{robot}/link0").id: (robot, 0)
            for robot, _ in capsule_bodies.values()
        }
        neighbors = {**base_bodies, **capsule_bodies}
        for a, (robot, i) in neighbors.items():
            for b, (other, j) in neighbors.items():
                if a < b and robot == other and abs(i - j) <= 2:
                    spec.add_exclude(
                        bodyname1=model.body(a).name, bodyname2=model.body(b).name
                    )
    return spec.compile()


def decompose_workpiece(mesh):
    """VHACD with the RoboBallet release's workpiece settings.

    Only numeric geometry is read from the release; no release Python modules
    or training dependencies are imported.
    """
    import vhacdx

    faces = np.column_stack((np.full(len(mesh.faces), 3, dtype=np.int32), mesh.faces))
    return vhacdx.compute_vhacd(
        points=np.asarray(mesh.vertices),
        faces=faces.ravel(),
        maxConvexHulls=30,
        minimumVolumePercentErrorAllowed=1.0,
        maxRecursionDepth=8,
        findBestPlane=True,
        asyncACD=False,
    )
