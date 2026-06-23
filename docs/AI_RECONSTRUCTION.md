# AI Reconstruction Backends

The app now has two realistic reconstruction targets:

- AI Face: calls a local DECA checkout and converts the generated head mesh to STL.
- AI Body: calls a local ECON checkout and converts the generated body mesh to STL.

The current browser-only Quick 360 mode is still useful for fast printable approximations, but it is not a neural reconstruction pipeline.

## Why This Is Separate

DECA and ECON are full Python/PyTorch projects with model files, licenses, and hardware constraints. This app does not vendor those models. Instead, the Vite dev server exposes `/api/reconstruct`, saves the uploaded image, runs the configured backend, then writes normalized STL/OBJ output into `public/generated/jobs/<job-id>/`.

STL is geometry only. If a backend produces texture, Bambu Studio will not preserve that texture in STL; keep OBJ/GLB around for textured preview workflows.

## DECA Face Setup

```bash
npm run setup:deca
```

This installs a local micromamba environment at `.mamba/envs/deca`, installs Apple Silicon-compatible PyTorch/dependencies, and downloads `data/deca_model.tar`.

You still need the FLAME model file:

- Register at `https://flame.is.tue.mpg.de/`.
- Accept the FLAME license terms.
- Download `FLAME2020.zip`.
- Copy `generic_model.pkl` into `ml_backends/DECA/data/generic_model.pkl`.

Then start this app with:

```bash
npm run dev:ai
```

Optional environment variables:

```bash
DECA_ROOT=/absolute/path/to/DECA
DECA_PYTHON=/absolute/path/to/python
AI_RECON_DEVICE=cpu
AI_RECON_UP_AXIS=y
```

## ECON Body Setup

```bash
mkdir -p ml_backends
git clone https://github.com/yuliangxiu/ECON ml_backends/ECON
cd ml_backends/ECON
```

Follow ECON's install and model setup docs. ECON is designed for full-body human reconstruction from a color image and expects a full-body photo for good results.

On this Mac, local ECON is not expected to run because ECON's official environment depends on NVIDIA CUDA. Use a CUDA Linux machine, Docker host, or remote worker for AI Body.

Start this app with the Python executable from the ECON environment:

```bash
ECON_PYTHON=/path/to/econ/python npm run dev
```

Optional environment variables:

```bash
ECON_ROOT=/absolute/path/to/ECON
AI_RECON_UP_AXIS=y
```

## Notes

- DECA is the right first target for a face selfie or printable bust.
- ECON is the right target for a standing, full-body photo.
- SMPL-X is a parametric body model and useful inside reconstruction pipelines, but it is not itself an image-to-STL app.
- Many of these repositories are for non-commercial research use; check each license before using outputs commercially.
