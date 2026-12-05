"""Does the inertial of each link fit the meshes of that link?

    python3 check_inertial_frames.py <path to the model folder>      # the folder that holds mjcf/ and meshes/

Needs numpy and scipy, and mjcf_inertials.py next to this file. It only reads the files.

A body without a joint moves with its parent, so a jointed body and the bodies fixed to it are taken
together as one clump. For every clump with mass and visual meshes it reports:
  1. whether the centre of mass lies inside the convex hull of the meshes. A rigid body cannot have its
     centre of mass outside its own convex hull.
  2. for an elongated clump, the angle between the axis of least inertia and the long axis of the meshes.
     The long axis is the axis of least inertia of the convex hull taken as a solid of uniform density.
  3. a table of the heavier clumps, with the distance from the centre of mass to the centroid of that solid.
"""

import dataclasses
import math
import pathlib
import struct
import sys
import xml.etree.ElementTree as ElementTree

import numpy
from scipy.spatial import ConvexHull

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import mjcf_inertials  # noqa: E402

HULL_MARGIN_METERS = 0.001
MISALIGNMENT_LIMIT_DEGREES = 45.0
ELONGATION_RATIO_OF_SOLID_MOMENTS = 2.25
DISTINCT_AXIS_RATIO_OF_MODEL_MOMENTS = 1.2
TABLE_MINIMUM_MASS_KILOGRAMS = 0.05
MILLIMETERS_PER_METER = 1000.0
STL_HEADER_BYTES = 80
STL_COUNT_BYTES = 4
STL_TRIANGLE_BYTES = 50
TETRAHEDRON_VOLUME_DIVISOR = 6.0
TETRAHEDRON_FIRST_MOMENT_DIVISOR = 24.0
TETRAHEDRON_SECOND_MOMENT_WEIGHTS = numpy.array([[2.0, 1.0, 1.0], [1.0, 2.0, 1.0], [1.0, 1.0, 2.0]]) / 120.0
ARGUMENT_COUNT_WITH_MODEL_FOLDER = 2
USAGE_ERROR_EXIT_CODE = 2
VISUAL_GEOM_CLASS = "visual"
UNIT_SCALE = (1.0, 1.0, 1.0)


@dataclasses.dataclass
class Clump:
    """A jointed body with the bodies fixed to it, expressed in the frame of the jointed body."""

    name: str
    body_count: int
    masses: list[float]
    centers_of_mass: list[numpy.ndarray]
    inertia_matrices: list[numpy.ndarray]
    mesh_points: list[numpy.ndarray]


@dataclasses.dataclass
class ClumpResult:
    """What the three checks found for one clump."""

    name: str
    body_count: int
    mass: float
    center_of_mass: numpy.ndarray
    distance_outside_hull: float
    distance_to_solid_centroid: float
    is_elongated: bool
    has_distinct_least_axis: bool
    axis_angle_degrees: float
    least_inertia_axis: numpy.ndarray
    long_axis_of_meshes: numpy.ndarray


def vertices_of_binary_stl(path: pathlib.Path) -> numpy.ndarray:
    """All triangle corners of a binary STL file as an (N, 3) array."""
    data = path.read_bytes()
    triangle_count = struct.unpack_from("<I", data, STL_HEADER_BYTES)[0]
    expected_size = STL_HEADER_BYTES + STL_COUNT_BYTES + STL_TRIANGLE_BYTES * triangle_count
    if len(data) != expected_size:
        raise ValueError(f"{path.name} is not a binary STL file ({len(data)} bytes, {expected_size} expected)")
    triangle_record = numpy.dtype([("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("attribute", "<u2")])
    first_triangle_offset = STL_HEADER_BYTES + STL_COUNT_BYTES
    triangles = numpy.frombuffer(data, dtype=triangle_record, count=triangle_count, offset=first_triangle_offset)
    return triangles["corners"].reshape(-1, 3).astype(float)


def mesh_table_of(root: ElementTree.Element) -> dict[str, tuple[str, numpy.ndarray]]:
    """File name and scale of every mesh asset."""
    mesh_table = {}
    for mesh in root.find("asset").findall("mesh"):
        mesh_table[mesh.get("name")] = (
            mesh.get("file"),
            mjcf_inertials.numbers_of(mesh.get("scale"), UNIT_SCALE),
        )
    return mesh_table


def visual_points_of_body(
    record: mjcf_inertials.BodyRecord,
    rotation_in_clump: numpy.ndarray,
    position_in_clump: numpy.ndarray,
    mesh_table: dict[str, tuple[str, numpy.ndarray]],
    mesh_folder: pathlib.Path,
) -> list[numpy.ndarray]:
    """The corners of the visual meshes of one body, in the frame of the clump."""
    point_sets = []
    for geom in record.element.findall("geom"):
        if geom.get("class") != VISUAL_GEOM_CLASS:
            continue
        file_name, scale = mesh_table[geom.get("mesh")]
        geom_quaternion = mjcf_inertials.numbers_of(geom.get("quat"), mjcf_inertials.IDENTITY_QUATERNION)
        geom_rotation = rotation_in_clump @ mjcf_inertials.rotation_of_quaternion(geom_quaternion)
        geom_offset = mjcf_inertials.numbers_of(geom.get("pos"), mjcf_inertials.ZERO_VECTOR)
        geom_position = rotation_in_clump @ geom_offset + position_in_clump
        mesh_points = vertices_of_binary_stl(mesh_folder / file_name) * scale
        point_sets.append(mesh_points @ geom_rotation.T + geom_position)
    return point_sets


def clumps_of(model_folder: pathlib.Path) -> list[Clump]:
    """Group the bodies of the model into clumps."""
    records = mjcf_inertials.body_records_of(model_folder)
    mesh_table = mesh_table_of(mjcf_inertials.model_root_of(model_folder))
    mesh_folder = model_folder / "meshes"
    clumps: list[Clump] = []
    clump_index_of_body: list[int] = []
    rotations_in_clump: list[numpy.ndarray] = []
    positions_in_clump: list[numpy.ndarray] = []
    for record in records:
        starts_a_clump = record.joint_name is not None or record.parent_index == mjcf_inertials.NO_PARENT
        if starts_a_clump:
            clumps.append(Clump(record.name, 0, [], [], [], []))
            clump_index = len(clumps) - 1
            rotation_in_clump = numpy.eye(3)
            position_in_clump = numpy.zeros(3)
        else:
            clump_index = clump_index_of_body[record.parent_index]
            parent_rotation = rotations_in_clump[record.parent_index]
            rotation_in_clump = parent_rotation @ record.rotation_in_parent
            position_in_clump = parent_rotation @ record.position_in_parent + positions_in_clump[record.parent_index]
        clump_index_of_body.append(clump_index)
        rotations_in_clump.append(rotation_in_clump)
        positions_in_clump.append(position_in_clump)
        clump = clumps[clump_index]
        clump.body_count += 1
        if record.has_inertial and record.mass > 0:
            clump.masses.append(record.mass)
            clump.centers_of_mass.append(rotation_in_clump @ record.center_of_mass + position_in_clump)
            clump.inertia_matrices.append(rotation_in_clump @ record.inertia_matrix @ rotation_in_clump.T)
        clump.mesh_points.extend(
            visual_points_of_body(record, rotation_in_clump, position_in_clump, mesh_table, mesh_folder)
        )
    return clumps


def combined_inertial_of(clump: Clump) -> tuple[float, numpy.ndarray, numpy.ndarray]:
    """Mass, centre of mass and inertia matrix about the centre of mass of the whole clump."""
    total_mass = sum(clump.masses)
    weighted_center = numpy.zeros(3)
    for mass, center_of_mass in zip(clump.masses, clump.centers_of_mass, strict=True):
        weighted_center += mass * center_of_mass
    center = weighted_center / total_mass
    inertia = numpy.zeros((3, 3))
    for mass, center_of_mass, inertia_matrix in zip(
        clump.masses, clump.centers_of_mass, clump.inertia_matrices, strict=True
    ):
        offset = center_of_mass - center
        inertia += inertia_matrix + mass * (float(offset @ offset) * numpy.eye(3) - numpy.outer(offset, offset))
    return total_mass, center, inertia


def solid_properties_of(hull: ConvexHull) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Centroid and inertia matrix (per unit density) of the convex hull taken as a uniform solid."""
    points = hull.points
    inner_point = points[hull.vertices].mean(axis=0)
    volume = 0.0
    first_moment = numpy.zeros(3)
    second_moment = numpy.zeros((3, 3))
    for facet in hull.simplices:
        edges = (points[facet] - inner_point).T
        determinant = abs(float(numpy.linalg.det(edges)))
        volume += determinant / TETRAHEDRON_VOLUME_DIVISOR
        first_moment += determinant / TETRAHEDRON_FIRST_MOMENT_DIVISOR * edges.sum(axis=1)
        second_moment += determinant * edges @ TETRAHEDRON_SECOND_MOMENT_WEIGHTS @ edges.T
    centroid_offset = first_moment / volume
    second_moment -= volume * numpy.outer(centroid_offset, centroid_offset)
    inertia = numpy.trace(second_moment) * numpy.eye(3) - second_moment
    return inner_point + centroid_offset, inertia


def with_positive_largest_component(axis: numpy.ndarray) -> numpy.ndarray:
    """The same axis with the sign chosen so that its largest component is positive."""
    largest_index = int(numpy.argmax(numpy.abs(axis)))
    if axis[largest_index] < 0:
        return -axis
    return axis


def result_of(clump: Clump) -> ClumpResult:
    """Run the three checks on one clump."""
    mass, center, inertia = combined_inertial_of(clump)
    points = numpy.unique(numpy.vstack(clump.mesh_points), axis=0)
    hull = ConvexHull(points)
    signed_distances = hull.equations[:, :3] @ center + hull.equations[:, 3]
    solid_centroid, solid_inertia = solid_properties_of(hull)
    solid_moments, solid_axes = numpy.linalg.eigh(solid_inertia)
    model_moments, model_axes = numpy.linalg.eigh(inertia)
    least_inertia_axis = with_positive_largest_component(model_axes[:, 0])
    long_axis_of_meshes = with_positive_largest_component(solid_axes[:, 0])
    cosine = min(1.0, abs(float(least_inertia_axis @ long_axis_of_meshes)))
    return ClumpResult(
        name=clump.name,
        body_count=clump.body_count,
        mass=mass,
        center_of_mass=center,
        distance_outside_hull=float(signed_distances.max()),
        distance_to_solid_centroid=float(numpy.linalg.norm(center - solid_centroid)),
        is_elongated=bool(solid_moments[1] >= ELONGATION_RATIO_OF_SOLID_MOMENTS * solid_moments[0]),
        has_distinct_least_axis=bool(model_moments[1] >= DISTINCT_AXIS_RATIO_OF_MODEL_MOMENTS * model_moments[0]),
        axis_angle_degrees=math.degrees(math.acos(cosine)),
        least_inertia_axis=least_inertia_axis,
        long_axis_of_meshes=long_axis_of_meshes,
    )


def print_outside_section(results: list[ClumpResult]) -> None:
    """Section 1: centres of mass outside the hull."""
    outside_results = [result for result in results if result.distance_outside_hull > HULL_MARGIN_METERS]
    margin_text = f"{HULL_MARGIN_METERS * MILLIMETERS_PER_METER:g} mm"
    print(
        f"1. centre of mass outside the convex hull of the clump's visual meshes by more than {margin_text}:"
        f" {len(outside_results)}"
    )
    for result in sorted(
        outside_results,
        key=lambda item: (-round(item.distance_outside_hull, 4), item.name),
    ):
        outside_text = mjcf_inertials.fixed_text(result.distance_outside_hull * MILLIMETERS_PER_METER, 1)
        print(
            f"   {result.name:26s} mass {mjcf_inertials.fixed_text(result.mass, 4):>7s} kg,"
            f" centre of mass {mjcf_inertials.vector_text(result.center_of_mass, 4)} m, {outside_text:>6s} mm outside"
        )


def print_axis_section(results: list[ClumpResult]) -> None:
    """Section 2: elongated clumps whose axis of least inertia is far from the long axis of the meshes."""
    misaligned_results = []
    for result in results:
        if result.is_elongated and result.has_distinct_least_axis:
            if result.axis_angle_degrees > MISALIGNMENT_LIMIT_DEGREES:
                misaligned_results.append(result)
    print(
        f"2. elongated clumps whose axis of least inertia is more than {MISALIGNMENT_LIMIT_DEGREES:g} deg away"
        f" from the long axis of the meshes: {len(misaligned_results)}"
    )
    for result in sorted(
        misaligned_results,
        key=lambda item: (-round(item.axis_angle_degrees, 1), item.name),
    ):
        print(
            f"   {result.name:26s} mass {mjcf_inertials.fixed_text(result.mass, 4):>7s} kg,"
            f" angle {mjcf_inertials.fixed_text(result.axis_angle_degrees, 1):>5s} deg,"
            f" axis of least inertia {mjcf_inertials.vector_text(result.least_inertia_axis, 3)},"
            f" long axis of the meshes {mjcf_inertials.vector_text(result.long_axis_of_meshes, 3)}"
        )


def print_table_section(results: list[ClumpResult]) -> None:
    """Section 3: one row for every heavier clump."""
    print(
        f"3. clumps of {TABLE_MINIMUM_MASS_KILOGRAMS:g} kg or more"
        " (hull: centre of mass inside or outside the convex hull, with the distance to its surface,"
        f" 'surface' when it is outside by {HULL_MARGIN_METERS * MILLIMETERS_PER_METER:g} mm or less;"
        " solid: distance from the centre of mass to the centroid of the hull taken as a uniform solid):"
    )
    for result in results:
        if result.mass < TABLE_MINIMUM_MASS_KILOGRAMS:
            continue
        side_text = "inside"
        if result.distance_outside_hull > HULL_MARGIN_METERS:
            side_text = "outside"
        elif result.distance_outside_hull >= 0:
            side_text = "surface"
        surface_text = mjcf_inertials.fixed_text(abs(result.distance_outside_hull) * MILLIMETERS_PER_METER, 1)
        solid_text = mjcf_inertials.fixed_text(result.distance_to_solid_centroid * MILLIMETERS_PER_METER, 1)
        angle_text = "not elongated"
        if result.is_elongated and result.has_distinct_least_axis:
            angle_text = f"axis angle {mjcf_inertials.fixed_text(result.axis_angle_degrees, 1):>5s} deg"
        elif result.is_elongated:
            angle_text = "elongated, no distinct axis of least inertia"
        mass_text = mjcf_inertials.fixed_text(result.mass, 4)
        print(
            f"   {result.name:26s} bodies {result.body_count:2d} mass {mass_text:>7s} kg"
            f" | hull {side_text:7s} {surface_text:>6s} mm | solid {solid_text:>6s} mm | {angle_text}"
        )


def main() -> None:
    """Check every clump of one model folder."""
    if len(sys.argv) != ARGUMENT_COUNT_WITH_MODEL_FOLDER:
        print("usage: python3 check_inertial_frames.py <path to the model folder>")
        sys.exit(USAGE_ERROR_EXIT_CODE)
    model_folder = pathlib.Path(sys.argv[1])
    results = []
    for clump in clumps_of(model_folder):
        if clump.masses and clump.mesh_points:
            results.append(result_of(clump))
    print(f"model: {sys.argv[1]}")
    print(f"clumps (a jointed body with the bodies fixed to it) that have mass and visual meshes: {len(results)}")
    print_outside_section(results)
    print_axis_section(results)
    print_table_section(results)


if __name__ == "__main__":
    main()
