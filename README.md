# Photo to STL

A local Vite/React app for turning portrait images into printable STL experiments.

The app includes:

- Browser-only relief, lithophane, and quick 360-style mesh generation.
- Optional local AI Face reconstruction through DECA for printable face/bust meshes.
- Background removal preview modes for original, cutout, and removed regions.
- STL download and an in-browser Three.js preview.

## Local Development

```bash
npm install
npm run dev
```

For the DECA-backed AI Face mode:

```bash
npm run setup:deca
npm run dev:ai
```

DECA/FLAME model files are not included in this repository. See
`docs/AI_RECONSTRUCTION.md` for setup steps, license notes, and optional
environment variables.

## Important Notes

- Generated meshes and uploaded images are intentionally ignored by git.
- Local ML backends, model weights, and Python environments are intentionally not vendored.
- A realistic full-body reconstruction needs a full-body image and a dedicated body reconstruction pipeline. The included face-photo body presets are stylized printable forms.
