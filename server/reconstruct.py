#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

Vec3 = tuple[float, float, float]
Face = tuple[int, int, int]

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def emit(payload: dict, code: int = 0) -> None:
    print(json.dumps(payload))
    raise SystemExit(code)


def tail(text: str, limit: int = 2400) -> str:
    text = text.strip()
    return text[-limit:] if len(text) > limit else text


def backend_roots() -> dict[str, Path]:
    return {
        "deca": Path(os.environ.get("DECA_ROOT", PROJECT_ROOT / "ml_backends" / "DECA")),
        "econ": Path(os.environ.get("ECON_ROOT", PROJECT_ROOT / "ml_backends" / "ECON")),
    }


def backend_available(name: str, root: Path) -> bool:
    if name == "deca":
        return (root / "demos" / "demo_reconstruct.py").exists()

    if name == "econ":
        return (root / "apps" / "infer.py").exists()

    return False


def missing_backend_files(mode: str) -> list[Path]:
    roots = backend_roots()

    if mode == "aiBody":
        required = [
            roots["econ"] / "apps" / "infer.py",
            roots["econ"] / "data" / "smpl_related" / "models" / "smpl" / "SMPL_NEUTRAL.pkl",
            roots["econ"] / "data" / "HPS",
        ]
        missing = [path for path in required if not path.exists()]
        if sys.platform == "darwin":
            missing.append(Path("NVIDIA CUDA GPU for local ECON"))
        return missing

    required = [
        roots["deca"] / "demos" / "demo_reconstruct.py",
        roots["deca"] / "data" / "deca_model.tar",
        roots["deca"] / "data" / "generic_model.pkl",
    ]
    return [path for path in required if not path.exists()]


def setup_required(mode: str) -> dict:
    roots = backend_roots()
    missing = missing_backend_files(mode)

    if mode == "aiBody":
        return {
            "ok": False,
            "status": "setup_required",
            "backend": "none",
            "message": "ECON setup is incomplete for AI Body.",
            "setup": [
                "Clone ECON into ml_backends/ECON or set ECON_ROOT.",
                "Install ECON and its model files in its own Python environment.",
                "Run ECON on a CUDA-capable NVIDIA machine or remote worker.",
            ],
            "detail": "\n".join(
                ["Checked ECON setup.", *[f"Missing: {path}" for path in missing]]
            ),
        }

    return {
        "ok": False,
        "status": "setup_required",
        "backend": "none",
        "message": "DECA setup is incomplete for AI Face.",
        "setup": [
            "Install DECA into ml_backends/DECA or set DECA_ROOT.",
            "Download FLAME generic_model.pkl after accepting the FLAME license.",
            "Restart dev with DECA_PYTHON=/path/to/deca/python npm run dev.",
        ],
        "detail": "\n".join(
            ["Checked DECA setup.", *[f"Missing: {path}" for path in missing]]
        ),
    }


def run_command(command: list[str], cwd: Path, env: dict[str, str]) -> tuple[int, str, str]:
    try:
        completed = subprocess.run(
            command,
            cwd=cwd,
            env=env,
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except FileNotFoundError as error:
        return 127, "", str(error)

    return completed.returncode, completed.stdout, completed.stderr


def find_mesh_file(directory: Path) -> Path | None:
    candidates = [
        path
        for path in directory.rglob("*")
        if path.suffix.lower() in {".obj", ".ply"} and path.stat().st_size > 0
    ]

    if not candidates:
        return None

    def score(path: Path) -> tuple[int, int]:
        name = path.name.lower()
        quality = 0
        if "detail" in name or "detailed" in name:
            quality += 5
        if "mesh" in name or "result" in name:
            quality += 3
        if path.suffix.lower() == ".obj":
            quality += 2
        if "template" in name:
            quality -= 8

        return quality, path.stat().st_size

    return sorted(candidates, key=score, reverse=True)[0]


def run_deca(input_path: Path, output_dir: Path) -> tuple[Path | None, dict]:
    root = backend_roots()["deca"]
    script = PROJECT_ROOT / "server" / "deca_reconstruct_mesh.py"

    if missing_backend_files("aiFace"):
        return None, setup_required("aiFace")

    deca_output = output_dir / "deca"
    deca_output.mkdir(parents=True, exist_ok=True)
    python = os.environ.get("DECA_PYTHON", os.environ.get("AI_RECON_PYTHON", sys.executable))
    if os.sep in python or (os.altsep and os.altsep in python):
        python = str((PROJECT_ROOT / python).resolve()) if not Path(python).is_absolute() else str(Path(python))
    device = os.environ.get("AI_RECON_DEVICE", "cpu")
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{root}{os.pathsep}{env.get('PYTHONPATH', '')}"
    env["PATH"] = f"{Path(python).resolve().parent}{os.pathsep}{env.get('PATH', '')}"
    command = [
        python,
        str(script),
        "--deca-root",
        str(root),
        "--input",
        str(input_path.resolve()),
        "--out-dir",
        str(deca_output),
        "--device",
        device,
    ]
    code, stdout, stderr = run_command(command, root, env)

    if code != 0:
        return None, {
            "ok": False,
            "status": "failed",
            "backend": "deca",
            "message": "DECA failed while reconstructing the face.",
            "detail": tail(stderr or stdout),
        }

    mesh_path = find_mesh_file(deca_output)
    if not mesh_path:
        return None, {
            "ok": False,
            "status": "failed",
            "backend": "deca",
            "message": "DECA finished but did not write an OBJ mesh.",
            "detail": tail(stderr or stdout),
        }

    return mesh_path, {"backend": "deca", "detail": tail(stderr or stdout)}


def run_econ(input_path: Path, output_dir: Path) -> tuple[Path | None, dict]:
    root = backend_roots()["econ"]
    infer = root / "apps" / "infer.py"

    if missing_backend_files("aiBody"):
        return None, setup_required("aiBody")

    econ_input = output_dir / "econ_input"
    econ_output = output_dir / "econ"
    econ_input.mkdir(parents=True, exist_ok=True)
    econ_output.mkdir(parents=True, exist_ok=True)
    shutil.copy2(input_path, econ_input / input_path.name)
    python = os.environ.get("ECON_PYTHON", os.environ.get("AI_RECON_PYTHON", sys.executable))
    if os.sep in python or (os.altsep and os.altsep in python):
        python = str((PROJECT_ROOT / python).resolve()) if not Path(python).is_absolute() else str(Path(python))
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{root}{os.pathsep}{env.get('PYTHONPATH', '')}"
    command = [
        python,
        "-m",
        "apps.infer",
        "-cfg",
        "./configs/econ.yaml",
        "-in_dir",
        str(econ_input),
        "-out_dir",
        str(econ_output),
    ]
    code, stdout, stderr = run_command(command, root, env)

    if code != 0:
        return None, {
            "ok": False,
            "status": "failed",
            "backend": "econ",
            "message": "ECON failed while reconstructing the body.",
            "detail": tail(stderr or stdout),
        }

    mesh_path = find_mesh_file(econ_output)
    if not mesh_path:
        return None, {
            "ok": False,
            "status": "failed",
            "backend": "econ",
            "message": "ECON finished but did not write an OBJ or PLY mesh.",
            "detail": tail(stderr or stdout),
        }

    return mesh_path, {"backend": "econ", "detail": tail(stderr or stdout)}


def parse_obj(path: Path) -> tuple[list[Vec3], list[Face]]:
    vertices: list[Vec3] = []
    faces: list[Face] = []

    for line in path.read_text(errors="ignore").splitlines():
        if line.startswith("v "):
            parts = line.split()
            if len(parts) >= 4:
                vertices.append((float(parts[1]), float(parts[2]), float(parts[3])))
        elif line.startswith("f "):
            indices: list[int] = []
            for token in line.split()[1:]:
                raw = token.split("/")[0]
                if not raw:
                    continue

                index = int(raw)
                indices.append(index - 1 if index > 0 else len(vertices) + index)

            for offset in range(1, len(indices) - 1):
                faces.append((indices[0], indices[offset], indices[offset + 1]))

    return vertices, faces


def parse_ply_ascii(path: Path) -> tuple[list[Vec3], list[Face]]:
    lines = path.read_text(errors="ignore").splitlines()
    if not lines or lines[0].strip() != "ply":
        raise ValueError("PLY file is missing a header.")
    if not any(line.strip() == "format ascii 1.0" for line in lines[:8]):
        raise ValueError("Only ASCII PLY meshes are supported by the STL adapter.")

    vertex_count = 0
    face_count = 0
    header_end = -1

    for index, line in enumerate(lines):
        parts = line.split()
        if len(parts) == 3 and parts[:2] == ["element", "vertex"]:
            vertex_count = int(parts[2])
        elif len(parts) == 3 and parts[:2] == ["element", "face"]:
            face_count = int(parts[2])
        elif line.strip() == "end_header":
            header_end = index + 1
            break

    if header_end < 0:
        raise ValueError("PLY file is missing end_header.")

    vertex_lines = lines[header_end : header_end + vertex_count]
    face_lines = lines[header_end + vertex_count : header_end + vertex_count + face_count]
    vertices = [
        (float(parts[0]), float(parts[1]), float(parts[2]))
        for parts in (line.split() for line in vertex_lines)
        if len(parts) >= 3
    ]
    faces: list[Face] = []

    for line in face_lines:
        parts = line.split()
        if not parts:
            continue

        count = int(parts[0])
        indices = [int(value) for value in parts[1 : 1 + count]]
        for offset in range(1, len(indices) - 1):
            faces.append((indices[0], indices[offset], indices[offset + 1]))

    return vertices, faces


def load_mesh(path: Path) -> tuple[list[Vec3], list[Face]]:
    if path.suffix.lower() == ".obj":
        return parse_obj(path)
    if path.suffix.lower() == ".ply":
        return parse_ply_ascii(path)

    raise ValueError(f"Unsupported mesh file type: {path.suffix}")


def axis_mapped(vertex: Vec3, up_axis: str) -> Vec3:
    x, y, z = vertex
    if up_axis == "x":
        return (y, x, z)
    if up_axis == "z":
        return (x, z, y)
    return (x, y, z)


def bounds(vertices: list[Vec3]) -> tuple[Vec3, Vec3]:
    mins = [min(vertex[index] for vertex in vertices) for index in range(3)]
    maxs = [max(vertex[index] for vertex in vertices) for index in range(3)]
    return (mins[0], mins[1], mins[2]), (maxs[0], maxs[1], maxs[2])


def normalize_mesh(
    vertices: list[Vec3],
    faces: list[Face],
    target_height_mm: float,
    base_mm: float,
) -> tuple[list[Vec3], list[Face]]:
    up_axis = os.environ.get("AI_RECON_UP_AXIS", "y").lower()
    mapped = [axis_mapped(vertex, up_axis) for vertex in vertices]
    mins, maxs = bounds(mapped)
    source_height = max(maxs[1] - mins[1], 1e-6)
    figure_height = max(20.0, target_height_mm - base_mm)
    scale = figure_height / source_height
    center_x = (mins[0] + maxs[0]) * 0.5
    center_z = (mins[2] + maxs[2]) * 0.5
    normalized = [
        ((x - center_x) * scale, (y - mins[1]) * scale + base_mm, (z - center_z) * scale)
        for x, y, z in mapped
    ]

    return normalized, faces


def add_oval_base(vertices: list[Vec3], faces: list[Face], base_mm: float) -> None:
    if base_mm <= 0:
        return

    mins, maxs = bounds(vertices)
    width = maxs[0] - mins[0]
    depth = maxs[2] - mins[2]
    radius_x = max(12.0, width * 0.55)
    radius_z = max(8.0, min(depth * 0.42, radius_x * 0.68), radius_x * 0.36)
    segments = 72
    start = len(vertices)
    top_center = start
    bottom_center = start + 1
    vertices.extend([(0.0, base_mm, 0.0), (0.0, 0.0, 0.0)])

    for index in range(segments):
        angle = math.tau * index / segments
        vertices.append((math.cos(angle) * radius_x, base_mm, math.sin(angle) * radius_z))
        vertices.append((math.cos(angle) * radius_x, 0.0, math.sin(angle) * radius_z))

    for index in range(segments):
        next_index = (index + 1) % segments
        top_a = start + 2 + index * 2
        bottom_a = top_a + 1
        top_b = start + 2 + next_index * 2
        bottom_b = top_b + 1
        faces.append((top_a, bottom_a, bottom_b))
        faces.append((top_a, bottom_b, top_b))
        faces.append((top_center, top_b, top_a))
        faces.append((bottom_center, bottom_a, bottom_b))


def vec_length(value: Vec3) -> float:
    return math.sqrt(value[0] ** 2 + value[1] ** 2 + value[2] ** 2)


def vec_normalize(value: Vec3) -> Vec3:
    length = vec_length(value)
    if length <= 1e-9:
        return (0.0, 1.0, 0.0)

    return (value[0] / length, value[1] / length, value[2] / length)


def vec_cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def add_ellipsoid(
    vertices: list[Vec3],
    faces: list[Face],
    center: Vec3,
    radii: Vec3,
    segments: int = 32,
    rings: int = 14,
) -> None:
    radius_x, radius_y, radius_z = radii
    if min(radius_x, radius_y, radius_z) <= 0:
        return

    segments = max(8, segments)
    rings = max(4, rings)
    top_index = len(vertices)
    vertices.append((center[0], center[1] + radius_y, center[2]))
    ring_indices: list[list[int]] = []

    for ring in range(1, rings):
        theta = math.pi * ring / rings
        ring_y = center[1] + math.cos(theta) * radius_y
        ring_scale = math.sin(theta)
        row: list[int] = []
        for segment in range(segments):
            angle = math.tau * segment / segments
            row.append(len(vertices))
            vertices.append(
                (
                    center[0] + math.cos(angle) * radius_x * ring_scale,
                    ring_y,
                    center[2] + math.sin(angle) * radius_z * ring_scale,
                )
            )
        ring_indices.append(row)

    bottom_index = len(vertices)
    vertices.append((center[0], center[1] - radius_y, center[2]))

    first = ring_indices[0]
    for segment in range(segments):
        next_segment = (segment + 1) % segments
        faces.append((top_index, first[segment], first[next_segment]))

    for row_index in range(len(ring_indices) - 1):
        current = ring_indices[row_index]
        next_row = ring_indices[row_index + 1]
        for segment in range(segments):
            next_segment = (segment + 1) % segments
            faces.append((current[segment], next_row[segment], next_row[next_segment]))
            faces.append((current[segment], next_row[next_segment], current[next_segment]))

    last = ring_indices[-1]
    for segment in range(segments):
        next_segment = (segment + 1) % segments
        faces.append((bottom_index, last[next_segment], last[segment]))


def add_tapered_cylinder_y(
    vertices: list[Vec3],
    faces: list[Face],
    y0: float,
    y1: float,
    rx0: float,
    rz0: float,
    rx1: float,
    rz1: float,
    center_x: float = 0.0,
    center_z: float = 0.0,
    segments: int = 36,
) -> None:
    if y1 <= y0 or min(rx0, rz0, rx1, rz1) <= 0:
        return

    segments = max(8, segments)
    start = len(vertices)
    bottom_center = start
    top_center = start + 1
    vertices.append((center_x, y0, center_z))
    vertices.append((center_x, y1, center_z))

    for segment in range(segments):
        angle = math.tau * segment / segments
        cosine = math.cos(angle)
        sine = math.sin(angle)
        vertices.append((center_x + cosine * rx0, y0, center_z + sine * rz0))
        vertices.append((center_x + cosine * rx1, y1, center_z + sine * rz1))

    for segment in range(segments):
        next_segment = (segment + 1) % segments
        bottom_a = start + 2 + segment * 2
        top_a = bottom_a + 1
        bottom_b = start + 2 + next_segment * 2
        top_b = bottom_b + 1
        faces.append((bottom_a, bottom_b, top_b))
        faces.append((bottom_a, top_b, top_a))
        faces.append((bottom_center, bottom_a, bottom_b))
        faces.append((top_center, top_b, top_a))


def add_profiled_elliptic_solid(
    vertices: list[Vec3],
    faces: list[Face],
    profile: list[tuple[float, float, float, float, float]],
    segments: int = 44,
) -> None:
    if len(profile) < 2:
        return

    segments = max(8, segments)
    start = len(vertices)
    ring_indices: list[list[int]] = []

    for y, radius_x, radius_z, center_x, center_z in profile:
        if radius_x <= 0 or radius_z <= 0:
            return

        ring: list[int] = []
        for segment in range(segments):
            angle = math.tau * segment / segments
            ring.append(len(vertices))
            vertices.append(
                (
                    center_x + math.cos(angle) * radius_x,
                    y,
                    center_z + math.sin(angle) * radius_z,
                )
            )
        ring_indices.append(ring)

    bottom_center = len(vertices)
    vertices.append((profile[0][3], profile[0][0], profile[0][4]))
    top_center = len(vertices)
    vertices.append((profile[-1][3], profile[-1][0], profile[-1][4]))

    for ring_index in range(len(ring_indices) - 1):
        current = ring_indices[ring_index]
        next_ring = ring_indices[ring_index + 1]
        for segment in range(segments):
            next_segment = (segment + 1) % segments
            faces.append((current[segment], next_ring[segment], next_ring[next_segment]))
            faces.append((current[segment], next_ring[next_segment], current[next_segment]))

    bottom_ring = ring_indices[0]
    top_ring = ring_indices[-1]
    for segment in range(segments):
        next_segment = (segment + 1) % segments
        faces.append((bottom_center, bottom_ring[next_segment], bottom_ring[segment]))
        faces.append((top_center, top_ring[segment], top_ring[next_segment]))


def add_oriented_cylinder(
    vertices: list[Vec3],
    faces: list[Face],
    start_point: Vec3,
    end_point: Vec3,
    radius_start: float,
    radius_end: float | None = None,
    segments: int = 18,
) -> None:
    radius_end = radius_start if radius_end is None else radius_end
    if radius_start <= 0 or radius_end <= 0:
        return

    axis = (
        end_point[0] - start_point[0],
        end_point[1] - start_point[1],
        end_point[2] - start_point[2],
    )
    length = vec_length(axis)
    if length <= 1e-6:
        return

    direction = vec_normalize(axis)
    helper = (0.0, 1.0, 0.0) if abs(direction[1]) < 0.86 else (1.0, 0.0, 0.0)
    u_axis = vec_normalize(vec_cross(direction, helper))
    v_axis = vec_normalize(vec_cross(direction, u_axis))
    segments = max(8, segments)
    start = len(vertices)
    start_center = start
    end_center = start + 1
    vertices.append(start_point)
    vertices.append(end_point)

    for segment in range(segments):
        angle = math.tau * segment / segments
        cosine = math.cos(angle)
        sine = math.sin(angle)
        offset_start = (
            u_axis[0] * cosine * radius_start + v_axis[0] * sine * radius_start,
            u_axis[1] * cosine * radius_start + v_axis[1] * sine * radius_start,
            u_axis[2] * cosine * radius_start + v_axis[2] * sine * radius_start,
        )
        offset_end = (
            u_axis[0] * cosine * radius_end + v_axis[0] * sine * radius_end,
            u_axis[1] * cosine * radius_end + v_axis[1] * sine * radius_end,
            u_axis[2] * cosine * radius_end + v_axis[2] * sine * radius_end,
        )
        vertices.append(
            (
                start_point[0] + offset_start[0],
                start_point[1] + offset_start[1],
                start_point[2] + offset_start[2],
            )
        )
        vertices.append(
            (
                end_point[0] + offset_end[0],
                end_point[1] + offset_end[1],
                end_point[2] + offset_end[2],
            )
        )

    for segment in range(segments):
        next_segment = (segment + 1) % segments
        start_a = start + 2 + segment * 2
        end_a = start_a + 1
        start_b = start + 2 + next_segment * 2
        end_b = start_b + 1
        faces.append((start_a, start_b, end_b))
        faces.append((start_a, end_b, end_a))
        faces.append((start_center, start_a, start_b))
        faces.append((end_center, end_b, end_a))


def add_box(vertices: list[Vec3], faces: list[Face], center: Vec3, size: Vec3) -> None:
    half_x, half_y, half_z = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
    if min(half_x, half_y, half_z) <= 0:
        return

    start = len(vertices)
    cx, cy, cz = center
    vertices.extend(
        [
            (cx - half_x, cy - half_y, cz - half_z),
            (cx + half_x, cy - half_y, cz - half_z),
            (cx + half_x, cy + half_y, cz - half_z),
            (cx - half_x, cy + half_y, cz - half_z),
            (cx - half_x, cy - half_y, cz + half_z),
            (cx + half_x, cy - half_y, cz + half_z),
            (cx + half_x, cy + half_y, cz + half_z),
            (cx - half_x, cy + half_y, cz + half_z),
        ]
    )
    local_faces = [
        (0, 1, 2),
        (0, 2, 3),
        (4, 6, 5),
        (4, 7, 6),
        (0, 4, 5),
        (0, 5, 1),
        (1, 5, 6),
        (1, 6, 2),
        (2, 6, 7),
        (2, 7, 3),
        (3, 7, 4),
        (3, 4, 0),
    ]
    faces.extend(tuple(start + index for index in face) for face in local_faces)


def add_cape(
    vertices: list[Vec3],
    faces: list[Face],
    shoulder_y: float,
    bottom_y: float,
    width_top: float,
    width_bottom: float,
    z_inner: float,
    thickness: float,
    front_sign: float,
) -> None:
    if shoulder_y <= bottom_y or min(width_top, width_bottom, thickness) <= 0:
        return

    z_outer = z_inner - front_sign * thickness
    start = len(vertices)
    vertices.extend(
        [
            (-width_top * 0.5, shoulder_y, z_inner),
            (width_top * 0.5, shoulder_y, z_inner),
            (-width_bottom * 0.5, bottom_y, z_inner),
            (width_bottom * 0.5, bottom_y, z_inner),
            (-width_top * 0.5, shoulder_y, z_outer),
            (width_top * 0.5, shoulder_y, z_outer),
            (-width_bottom * 0.5, bottom_y, z_outer),
            (width_bottom * 0.5, bottom_y, z_outer),
        ]
    )
    local_faces = [
        (0, 2, 3),
        (0, 3, 1),
        (4, 5, 7),
        (4, 7, 6),
        (0, 1, 5),
        (0, 5, 4),
        (2, 6, 7),
        (2, 7, 3),
        (0, 4, 6),
        (0, 6, 2),
        (1, 3, 7),
        (1, 7, 5),
    ]
    faces.extend(tuple(start + index for index in face) for face in local_faces)


def triangle_normal(a: Vec3, b: Vec3, c: Vec3) -> Vec3:
    ab = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
    ac = (c[0] - a[0], c[1] - a[1], c[2] - a[2])
    normal = (
        ab[1] * ac[2] - ab[2] * ac[1],
        ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0],
    )
    length = math.sqrt(normal[0] ** 2 + normal[1] ** 2 + normal[2] ** 2)
    if length <= 1e-9:
        return (0.0, 0.0, 0.0)
    return (normal[0] / length, normal[1] / length, normal[2] / length)


def smoothstep(edge0: float, edge1: float, value: float) -> float:
    if edge0 == edge1:
        return 0.0 if value < edge0 else 1.0

    t = max(0.0, min(1.0, (value - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def load_landmarks(mesh_path: Path) -> list[Vec3]:
    landmark_path = mesh_path.parent / "deca_landmarks.json"
    if not landmark_path.exists():
        return []

    try:
        payload = json.loads(landmark_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []

    landmarks: list[Vec3] = []
    for point in payload:
        if isinstance(point, list) and len(point) >= 3:
            landmarks.append((float(point[0]), float(point[1]), float(point[2])))

    return landmarks


def normalize_points(
    points: list[Vec3],
    source_vertices: list[Vec3],
    target_height_mm: float,
    base_mm: float,
) -> list[Vec3]:
    if not points:
        return []

    mapped_vertices = [axis_mapped(vertex, os.environ.get("AI_RECON_UP_AXIS", "y").lower()) for vertex in source_vertices]
    mins, maxs = bounds(mapped_vertices)
    source_height = max(maxs[1] - mins[1], 1e-6)
    figure_height = max(20.0, target_height_mm - base_mm)
    scale = figure_height / source_height
    center_x = (mins[0] + maxs[0]) * 0.5
    center_z = (mins[2] + maxs[2]) * 0.5

    normalized: list[Vec3] = []
    for point in points:
        x, y, z = axis_mapped(point, os.environ.get("AI_RECON_UP_AXIS", "y").lower())
        normalized.append(
            (
                (x - center_x) * scale,
                (y - mins[1]) * scale + base_mm,
                (z - center_z) * scale,
            )
        )

    return normalized


def compute_vertex_normals(vertices: list[Vec3], faces: list[Face]) -> list[Vec3]:
    accumulators = [[0.0, 0.0, 0.0] for _ in vertices]

    for face in faces:
        a, b, c = (vertices[index] for index in face)
        normal = triangle_normal(a, b, c)
        for vertex_index in face:
            accumulators[vertex_index][0] += normal[0]
            accumulators[vertex_index][1] += normal[1]
            accumulators[vertex_index][2] += normal[2]

    normals: list[Vec3] = []
    for normal in accumulators:
        length = math.sqrt(normal[0] ** 2 + normal[1] ** 2 + normal[2] ** 2)
        if length <= 1e-9:
            normals.append((0.0, 1.0, 0.0))
        else:
            normals.append((normal[0] / length, normal[1] / length, normal[2] / length))

    return normals


def add_ellipse_button(
    vertices: list[Vec3],
    faces: list[Face],
    center: Vec3,
    radius_x: float,
    radius_y: float,
    height: float,
    front_sign: float,
    segments: int = 28,
) -> None:
    if radius_x <= 0 or radius_y <= 0 or height <= 0:
        return

    start = len(vertices)
    top_center = start
    vertices.append((center[0], center[1], center[2] + front_sign * height))

    for index in range(segments):
        angle = math.tau * index / segments
        x = center[0] + math.cos(angle) * radius_x
        y = center[1] + math.sin(angle) * radius_y
        vertices.append((x, y, center[2] - front_sign * 0.15))
        vertices.append((x, y, center[2] + front_sign * height))

    for index in range(segments):
        next_index = (index + 1) % segments
        base_a = start + 1 + index * 2
        top_a = base_a + 1
        base_b = start + 1 + next_index * 2
        top_b = base_b + 1

        if front_sign > 0:
            faces.append((top_center, top_a, top_b))
            faces.append((base_a, base_b, top_b))
            faces.append((base_a, top_b, top_a))
        else:
            faces.append((top_center, top_b, top_a))
            faces.append((base_a, top_b, base_b))
            faces.append((base_a, top_a, top_b))


def front_z_near(vertices: list[Vec3], x: float, y: float, radius: float, front_sign: float) -> float:
    candidates = [
        vertex
        for vertex in vertices
        if abs(vertex[0] - x) <= radius * 1.8 and abs(vertex[1] - y) <= radius * 1.25
    ]

    if not candidates:
        candidates = [
            vertex
            for vertex in vertices
            if abs(vertex[0] - x) <= radius * 3.0 and abs(vertex[1] - y) <= radius * 2.5
        ]

    if not candidates:
        return max(vertices, key=lambda vertex: front_sign * vertex[2])[2]

    return max(candidates, key=lambda vertex: front_sign * vertex[2])[2]


def add_eye_details(
    vertices: list[Vec3],
    faces: list[Face],
    landmarks: list[Vec3],
    detail_mm: float,
) -> None:
    if detail_mm <= 0 or len(landmarks) < 48:
        return

    feature_mm = max(0.65, detail_mm)
    mins, maxs = bounds(vertices)
    mid_z = (mins[2] + maxs[2]) * 0.5
    nose_z = landmarks[30][2] if len(landmarks) > 30 else maxs[2]
    front_sign = 1.0 if nose_z >= mid_z else -1.0

    for start, end, inner_index, outer_index in ((36, 42, 39, 36), (42, 48, 42, 45)):
        eye_landmarks = landmarks[start:end]
        center_x = sum(point[0] for point in eye_landmarks) / len(eye_landmarks)
        center_y = sum(point[1] for point in eye_landmarks) / len(eye_landmarks)
        eye_width = math.dist(
            (landmarks[inner_index][0], landmarks[inner_index][1]),
            (landmarks[outer_index][0], landmarks[outer_index][1]),
        )
        iris_radius_x = max(0.9, min(2.6, eye_width * 0.16))
        iris_radius_y = iris_radius_x * 0.76
        base_z = front_z_near(vertices, center_x, center_y, max(iris_radius_x * 2.5, 4.0), front_sign)

        add_ellipse_button(
            vertices,
            faces,
            (center_x, center_y, base_z),
            iris_radius_x,
            iris_radius_y,
            feature_mm * 0.62,
            front_sign,
            segments=32,
        )
        add_ellipse_button(
            vertices,
            faces,
            (center_x, center_y, base_z + front_sign * feature_mm * 0.42),
            iris_radius_x * 0.36,
            iris_radius_y * 0.36,
            feature_mm * 1.05,
            front_sign,
            segments=24,
        )
        add_ellipsoid(
            vertices,
            faces,
            (center_x, center_y, base_z + front_sign * feature_mm * 1.08),
            (iris_radius_x * 0.22, iris_radius_y * 0.22, feature_mm * 0.56),
            segments=14,
            rings=7,
        )


def add_brow_details(
    vertices: list[Vec3],
    faces: list[Face],
    landmarks: list[Vec3],
    detail_mm: float,
) -> None:
    if detail_mm <= 0 or len(landmarks) < 27:
        return

    mins, maxs = bounds(vertices)
    mid_z = (mins[2] + maxs[2]) * 0.5
    nose_z = landmarks[30][2] if len(landmarks) > 30 else maxs[2]
    front_sign = 1.0 if nose_z >= mid_z else -1.0
    radius = max(0.32, detail_mm * 0.42)

    for start, end in ((17, 22), (22, 27)):
        for index in range(start, end - 1):
            first = landmarks[index]
            second = landmarks[index + 1]
            first_z = front_z_near(vertices, first[0], first[1], 4.0, front_sign)
            second_z = front_z_near(vertices, second[0], second[1], 4.0, front_sign)
            add_oriented_cylinder(
                vertices,
                faces,
                (first[0], first[1], first_z + front_sign * detail_mm * 0.32),
                (second[0], second[1], second_z + front_sign * detail_mm * 0.32),
                radius,
                radius * 0.9,
                segments=12,
            )


def hair_weight(vertex: Vec3, mins: Vec3, maxs: Vec3) -> float:
    height = max(maxs[1] - mins[1], 1e-6)
    y_ratio = (vertex[1] - mins[1]) / height
    return smoothstep(0.80, 0.94, y_ratio)


def add_hair_shell(vertices: list[Vec3], faces: list[Face], hair_mm: float) -> None:
    if hair_mm <= 0:
        return

    original_face_count = len(faces)
    mins, maxs = bounds(vertices)
    normals = compute_vertex_normals(vertices, faces)
    duplicate_indices: dict[int, int] = {}
    selected_faces: list[Face] = []

    for face in faces[:original_face_count]:
        weights = [hair_weight(vertices[index], mins, maxs) for index in face]
        if sum(weights) / len(weights) < 0.42:
            continue

        selected_faces.append(face)
        for vertex_index, weight in zip(face, weights):
            if vertex_index in duplicate_indices:
                continue

            x, y, z = vertices[vertex_index]
            nx, ny, nz = normals[vertex_index]
            ridge = (
                1.0
                + math.sin(x * 0.18 + z * 0.09) * 0.08
                + math.sin((x - z) * 0.25) * 0.05
            )
            displacement = max(0.0, hair_mm * 0.22 * weight * ridge)
            duplicate_indices[vertex_index] = len(vertices)
            vertices.append(
                (
                    x + nx * displacement,
                    y + ny * displacement,
                    z + nz * displacement,
                )
            )

    if not selected_faces:
        return

    for face in selected_faces:
        faces.append(tuple(duplicate_indices[index] for index in face))

    edge_counts: dict[tuple[int, int], int] = {}
    for face in selected_faces:
        for edge in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
            key = tuple(sorted(edge))
            edge_counts[key] = edge_counts.get(key, 0) + 1

    for (a, b), count in edge_counts.items():
        if count != 1:
            continue

        duplicate_a = duplicate_indices[a]
        duplicate_b = duplicate_indices[b]
        faces.append((a, b, duplicate_b))
        faces.append((a, duplicate_b, duplicate_a))


def fit_figure_to_height(vertices: list[Vec3], target_height_mm: float, base_mm: float) -> None:
    if not vertices:
        return

    mins, maxs = bounds(vertices)
    current_height = max(maxs[1] - base_mm, 1e-6)
    target_height = max(20.0, target_height_mm - base_mm)
    scale = target_height / current_height

    for index, (x, y, z) in enumerate(vertices):
        vertices[index] = (x * scale, base_mm + (y - base_mm) * scale, z * scale)


def face_front_sign(vertices: list[Vec3], landmarks: list[Vec3]) -> float:
    mins, maxs = bounds(vertices)
    mid_z = (mins[2] + maxs[2]) * 0.5
    if len(landmarks) > 30:
        return 1.0 if landmarks[30][2] >= mid_z else -1.0

    return 1.0


def scale_head_for_action_body(
    vertices: list[Vec3],
    target_height_mm: float,
    base_mm: float,
    head_ratio: float = 0.31,
) -> None:
    mins, maxs = bounds(vertices)
    source_height = max(maxs[1] - mins[1], 1e-6)
    figure_height = max(20.0, target_height_mm - base_mm)
    head_height = max(18.0, figure_height * head_ratio)
    scale = head_height / source_height
    center_x = (mins[0] + maxs[0]) * 0.5
    center_z = (mins[2] + maxs[2]) * 0.5
    target_min_y = base_mm + figure_height - head_height

    for index, (x, y, z) in enumerate(vertices):
        vertices[index] = (
            (x - center_x) * scale,
            target_min_y + (y - mins[1]) * scale,
            (z - center_z) * scale,
        )


def add_bust_support(
    vertices: list[Vec3],
    faces: list[Face],
    base_mm: float,
    target_height_mm: float,
    front_sign: float,
) -> None:
    mins, maxs = bounds(vertices)
    figure_height = max(20.0, target_height_mm - base_mm)
    head_width = max(18.0, maxs[0] - mins[0])
    head_depth = max(12.0, maxs[2] - mins[2])
    shoulder_width = min(max(50.0, head_width * 0.86), figure_height * 0.78)
    torso_depth = min(max(15.0, head_depth * 0.22), figure_height * 0.24)
    body_z = -front_sign * torso_depth * 0.04

    add_tapered_cylinder_y(
        vertices,
        faces,
        base_mm,
        base_mm + figure_height * 0.10,
        shoulder_width * 0.25,
        torso_depth * 0.24,
        shoulder_width * 0.32,
        torso_depth * 0.30,
        center_z=body_z,
        segments=48,
    )
    add_tapered_cylinder_y(
        vertices,
        faces,
        base_mm + figure_height * 0.08,
        base_mm + figure_height * 0.32,
        shoulder_width * 0.27,
        torso_depth * 0.28,
        shoulder_width * 0.47,
        torso_depth * 0.44,
        center_z=body_z,
        segments=48,
    )
    add_ellipsoid(
        vertices,
        faces,
        (0.0, base_mm + figure_height * 0.325, body_z),
        (shoulder_width * 0.52, figure_height * 0.070, torso_depth * 0.48),
        segments=48,
        rings=10,
    )
    add_tapered_cylinder_y(
        vertices,
        faces,
        base_mm + figure_height * 0.25,
        base_mm + figure_height * 0.46,
        head_width * 0.105,
        max(5.0, head_depth * 0.080),
        head_width * 0.155,
        max(6.0, head_depth * 0.105),
        center_z=-front_sign * head_depth * 0.045,
        segments=36,
    )


def add_roman_bust(
    vertices: list[Vec3],
    faces: list[Face],
    base_mm: float,
    target_height_mm: float,
    front_sign: float,
) -> None:
    add_bust_support(vertices, faces, base_mm, target_height_mm, front_sign)

    mins, maxs = bounds(vertices)
    figure_height = max(20.0, target_height_mm - base_mm)
    width = max(58.0, min(maxs[0] - mins[0], figure_height * 0.86))
    depth = max(18.0, maxs[2] - mins[2])
    front_z = front_sign * depth * 0.46

    add_tapered_cylinder_y(
        vertices,
        faces,
        base_mm,
        base_mm + figure_height * 0.11,
        width * 0.30,
        depth * 0.28,
        width * 0.37,
        depth * 0.34,
        center_z=-front_sign * depth * 0.04,
        segments=48,
    )
    add_oriented_cylinder(
        vertices,
        faces,
        (-width * 0.31, base_mm + figure_height * 0.32, front_z),
        (width * 0.28, base_mm + figure_height * 0.12, front_z + front_sign * 0.6),
        max(1.4, figure_height * 0.011),
        max(1.0, figure_height * 0.008),
        segments=16,
    )

    for offset in (-0.28, -0.14, 0.0, 0.14, 0.28):
        x = width * offset
        add_oriented_cylinder(
            vertices,
            faces,
            (x, base_mm + figure_height * 0.11, front_z + front_sign * 0.3),
            (x * 0.78, base_mm + figure_height * 0.29, front_z),
            max(0.55, figure_height * 0.0045),
            max(0.4, figure_height * 0.0035),
            segments=10,
        )


def add_athletic_body_details(
    vertices: list[Vec3],
    faces: list[Face],
    base_mm: float,
    figure_height: float,
    front_sign: float,
    torso_depth: float,
    shoulder_width: float,
) -> None:
    front_z = front_sign * (torso_depth + figure_height * 0.007)
    chest_y = base_mm + figure_height * 0.62
    waist_y = base_mm + figure_height * 0.52

    add_box(
        vertices,
        faces,
        (0.0, waist_y, front_z),
        (shoulder_width * 0.68, figure_height * 0.018, figure_height * 0.014),
    )
    add_oriented_cylinder(
        vertices,
        faces,
        (-shoulder_width * 0.22, chest_y, front_z),
        (shoulder_width * 0.22, chest_y, front_z),
        max(0.45, figure_height * 0.0038),
        segments=12,
    )


def add_spider_hero_details(
    vertices: list[Vec3],
    faces: list[Face],
    base_mm: float,
    figure_height: float,
    front_sign: float,
    torso_depth: float,
    shoulder_width: float,
) -> None:
    front_z = front_sign * (torso_depth + figure_height * 0.009)
    center = (0.0, base_mm + figure_height * 0.62, front_z)
    line_radius = max(0.38, figure_height * 0.0034)
    endpoints = [
        (-shoulder_width * 0.35, base_mm + figure_height * 0.67, front_z),
        (shoulder_width * 0.35, base_mm + figure_height * 0.67, front_z),
        (-shoulder_width * 0.25, base_mm + figure_height * 0.54, front_z),
        (shoulder_width * 0.25, base_mm + figure_height * 0.54, front_z),
        (0.0, base_mm + figure_height * 0.50, front_z),
    ]

    for endpoint in endpoints:
        add_oriented_cylinder(
            vertices,
            faces,
            center,
            endpoint,
            line_radius,
            line_radius * 0.82,
            segments=10,
        )

    for y_ratio, width_ratio in ((0.58, 0.28), (0.55, 0.22), (0.52, 0.16)):
        y = base_mm + figure_height * y_ratio
        width = shoulder_width * width_ratio
        add_oriented_cylinder(
            vertices,
            faces,
            (-width, y, front_z),
            (width, y, front_z),
            line_radius * 0.85,
            segments=10,
        )


def add_dark_hero_details(
    vertices: list[Vec3],
    faces: list[Face],
    base_mm: float,
    figure_height: float,
    front_sign: float,
    torso_depth: float,
    shoulder_width: float,
    shoulder_y: float,
) -> None:
    front_z = front_sign * (torso_depth + figure_height * 0.01)
    line_radius = max(0.38, figure_height * 0.0032)
    chest_y = base_mm + figure_height * 0.61

    for side in (-1.0, 1.0):
        add_oriented_cylinder(
            vertices,
            faces,
            (side * shoulder_width * 0.25, chest_y + figure_height * 0.040, front_z),
            (side * shoulder_width * 0.08, chest_y - figure_height * 0.045, front_z),
            line_radius,
            line_radius * 0.85,
            segments=10,
        )
        add_ellipsoid(
            vertices,
            faces,
            (side * shoulder_width * 0.47, shoulder_y, 0.0),
            (shoulder_width * 0.14, figure_height * 0.028, torso_depth * 0.72),
            segments=18,
            rings=8,
        )


def add_action_body(
    vertices: list[Vec3],
    faces: list[Face],
    body_style: str,
    base_mm: float,
    target_height_mm: float,
    front_sign: float,
) -> None:
    head_mins, _ = bounds(vertices)
    figure_height = max(20.0, target_height_mm - base_mm)
    head_min_y = head_mins[1]
    shoulder_width = figure_height * 0.30
    torso_depth = figure_height * 0.070
    shoulder_y = head_min_y - figure_height * 0.020
    chest_y = base_mm + figure_height * 0.610
    waist_y = base_mm + figure_height * 0.505
    hip_y = base_mm + figure_height * 0.445
    foot_y = base_mm + figure_height * 0.034

    add_profiled_elliptic_solid(
        vertices,
        faces,
        [
            (base_mm + figure_height * 0.030, shoulder_width * 0.22, torso_depth * 0.46, 0.0, front_sign * figure_height * 0.004),
            (base_mm + figure_height * 0.105, shoulder_width * 0.24, torso_depth * 0.58, 0.0, front_sign * figure_height * 0.004),
            (base_mm + figure_height * 0.300, shoulder_width * 0.275, torso_depth * 0.72, 0.0, front_sign * figure_height * 0.002),
            (hip_y, shoulder_width * 0.340, torso_depth * 0.90, 0.0, 0.0),
            (waist_y, shoulder_width * 0.285, torso_depth * 0.82, 0.0, -front_sign * figure_height * 0.001),
            (chest_y, shoulder_width * 0.420, torso_depth * 1.04, 0.0, 0.0),
            (shoulder_y, shoulder_width * 0.565, torso_depth * 1.08, 0.0, -front_sign * figure_height * 0.002),
            (head_min_y + figure_height * 0.018, shoulder_width * 0.170, torso_depth * 0.60, 0.0, -front_sign * figure_height * 0.004),
        ],
        segments=48,
    )
    add_tapered_cylinder_y(
        vertices,
        faces,
        shoulder_y - figure_height * 0.035,
        head_min_y + figure_height * 0.022,
        figure_height * 0.034,
        figure_height * 0.028,
        figure_height * 0.039,
        figure_height * 0.032,
        center_z=-front_sign * figure_height * 0.004,
        segments=28,
    )

    for side in (-1.0, 1.0):
        foot = (
            side * shoulder_width * 0.125,
            foot_y,
            front_sign * figure_height * 0.030,
        )
        add_ellipsoid(
            vertices,
            faces,
            foot,
            (figure_height * 0.033, figure_height * 0.019, figure_height * 0.050),
            segments=20,
            rings=8,
        )

    if body_style == "spiderHero":
        add_spider_hero_details(
            vertices,
            faces,
            base_mm,
            figure_height,
            front_sign,
            torso_depth,
            shoulder_width,
        )
    elif body_style == "darkHero":
        add_dark_hero_details(
            vertices,
            faces,
            base_mm,
            figure_height,
            front_sign,
            torso_depth,
            shoulder_width,
            shoulder_y,
        )
    else:
        add_athletic_body_details(
            vertices,
            faces,
            base_mm,
            figure_height,
            front_sign,
            torso_depth,
            shoulder_width,
        )


def write_binary_stl(path: Path, vertices: list[Vec3], faces: list[Face]) -> None:
    with path.open("wb") as file:
        header = b"Generated by Photo to STL AI reconstruction adapter"[:80]
        file.write(header + b"\0" * (80 - len(header)))
        file.write(struct.pack("<I", len(faces)))

        for face in faces:
            a, b, c = (vertices[index] for index in face)
            normal = triangle_normal(a, b, c)
            file.write(struct.pack("<3f", *normal))
            file.write(struct.pack("<3f", *a))
            file.write(struct.pack("<3f", *b))
            file.write(struct.pack("<3f", *c))
            file.write(struct.pack("<H", 0))


def write_obj(path: Path, vertices: list[Vec3], faces: list[Face]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for vertex in vertices:
            file.write(f"v {vertex[0]:.6f} {vertex[1]:.6f} {vertex[2]:.6f}\n")
        for face in faces:
            file.write(f"f {face[0] + 1} {face[1] + 1} {face[2] + 1}\n")


def safe_dimensions(vertices: list[Vec3]) -> dict[str, float]:
    mins, maxs = bounds(vertices)
    return {
        "widthMm": round(maxs[0] - mins[0], 2),
        "heightMm": round(maxs[1] - mins[1], 2),
        "thicknessMm": round(maxs[2] - mins[2], 2),
    }


def reconstruct(args: argparse.Namespace) -> None:
    input_path = Path(args.input)
    output_dir = Path(args.out_dir)
    mode = args.mode

    if mode == "aiBody":
        mesh_path, run_result = run_econ(input_path, output_dir)
    else:
        mesh_path, run_result = run_deca(input_path, output_dir)

    if not mesh_path:
        emit(run_result)

    try:
        vertices, faces = load_mesh(mesh_path)
        if not vertices or not faces:
            raise ValueError("Mesh had no vertices or faces.")

        target_height_mm = max(20.0, float(args.height_mm))
        base_mm = max(0.0, float(args.base_mm))
        landmarks = normalize_points(
            load_landmarks(mesh_path),
            vertices,
            target_height_mm,
            base_mm,
        )
        normalized_vertices, normalized_faces = normalize_mesh(
            vertices,
            faces,
            target_height_mm,
            base_mm,
        )
        if mode == "aiFace":
            body_style = str(args.body_style)
            front_sign = face_front_sign(normalized_vertices, landmarks)
            eye_detail_mm = max(0.0, float(args.eye_detail_mm))
            add_hair_shell(normalized_vertices, normalized_faces, max(0.0, float(args.hair_mm)))
            add_eye_details(normalized_vertices, normalized_faces, landmarks, eye_detail_mm)
            if body_style in {"athleticHero", "spiderHero", "darkHero"}:
                scale_head_for_action_body(normalized_vertices, target_height_mm, base_mm, head_ratio=0.24)
                add_action_body(normalized_vertices, normalized_faces, body_style, base_mm, target_height_mm, front_sign)
            elif body_style == "romanBust":
                add_roman_bust(normalized_vertices, normalized_faces, base_mm, target_height_mm, front_sign)
            else:
                add_bust_support(normalized_vertices, normalized_faces, base_mm, target_height_mm, front_sign)
            fit_figure_to_height(normalized_vertices, target_height_mm, base_mm)
        add_oval_base(normalized_vertices, normalized_faces, base_mm)
        stl_path = output_dir / "ai-reconstruction.stl"
        obj_path = output_dir / "ai-reconstruction.obj"
        write_binary_stl(stl_path, normalized_vertices, normalized_faces)
        write_obj(obj_path, normalized_vertices, normalized_faces)
    except Exception as error:
        emit(
            {
                "ok": False,
                "status": "failed",
                "backend": run_result.get("backend", "none"),
                "message": "The AI mesh was created but could not be converted to STL.",
                "detail": str(error),
            }
        )

    backend = run_result.get("backend", "none")
    emit(
        {
            "ok": True,
            "status": "ready",
            "backend": backend,
            "message": "AI mesh ready.",
            "detail": run_result.get("detail", ""),
            "stlFile": stl_path.name,
            "meshFile": obj_path.name,
            "sourceMesh": str(mesh_path),
            "fileName": f"{input_path.stem}-{backend}.stl",
            "dimensions": safe_dimensions(normalized_vertices),
            "stats": {
                "vertices": len(normalized_vertices),
                "faces": len(normalized_faces),
                "triangles": len(normalized_faces),
            },
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--mode", choices=["aiFace", "aiBody"], default="aiFace")
    parser.add_argument("--height-mm", default="160")
    parser.add_argument("--base-mm", default="3")
    parser.add_argument("--hair-mm", default="4")
    parser.add_argument("--eye-detail-mm", default="0.45")
    parser.add_argument(
        "--body-style",
        choices=["bust", "athleticHero", "spiderHero", "darkHero", "romanBust"],
        default="bust",
    )
    args = parser.parse_args()

    reconstruct(args)


if __name__ == "__main__":
    main()
