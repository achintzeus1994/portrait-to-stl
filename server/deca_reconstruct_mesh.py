#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch


def write_obj(path: Path, vertices, faces) -> None:
    with path.open("w", encoding="utf-8") as file:
        for vertex in vertices:
            file.write(f"v {vertex[0]:.7f} {vertex[1]:.7f} {vertex[2]:.7f}\n")
        for face in faces:
            file.write(f"f {int(face[0]) + 1} {int(face[1]) + 1} {int(face[2]) + 1}\n")


def write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--deca-root", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    deca_root = Path(args.deca_root).resolve()
    sys.path.insert(0, str(deca_root))

    from decalib.deca import DECA
    from decalib.datasets import datasets
    from decalib.utils.config import cfg as deca_cfg

    output_dir = Path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = args.device

    deca_cfg.model.use_tex = False
    deca_cfg.model.extract_tex = False
    deca_cfg.rasterizer_type = "none"

    testdata = datasets.TestData(
        args.input,
        iscrop=True,
        face_detector=os.environ.get("DECA_FACE_DETECTOR", "fan"),
        sample_step=1,
    )
    if len(testdata) < 1:
        raise RuntimeError("No face image was found in the input.")

    deca = DECA(config=deca_cfg, device=device)
    images = testdata[0]["image"].to(device)[None, ...]

    with torch.no_grad():
        codedict = deca.encode(images, use_detail=False)
        opdict = deca.decode(
            codedict,
            rendering=False,
            return_vis=False,
            use_detail=False,
            vis_lmk=False,
        )

    vertices = opdict["verts"][0].detach().cpu().numpy()
    landmarks = opdict["landmarks3d_world"][0].detach().cpu().numpy()
    faces = deca.flame.faces_tensor.detach().cpu().numpy()
    write_obj(output_dir / "deca_face.obj", vertices, faces)
    write_json(output_dir / "deca_landmarks.json", landmarks.tolist())
    print(output_dir / "deca_face.obj")


if __name__ == "__main__":
    main()
