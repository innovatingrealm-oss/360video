# Arcades v1 — private synthetic intake

This is a geometry and motion pilot. No training or release approval. The original renderer uses procedural cylindrical arch shells, a horizontal tile floor, a distant directional background and 84 animated emissive Gaussian lights. It has no downloaded footage, people, meshes, image textures, fonts, audio or teacher outputs. The static structure comes from ray intersections. The light footprints are approximations of projected moving isotropic Gaussians with depth testing. They do not constitute a trained 3D Gaussian scene.

## Reproduce on CPU

From the project root in a fresh Python 3.14 environment with the packages in requirements.txt, run in order on an empty intake path.

```sh
python dataset/build.py
python dataset/screen.py
python dataset/add_scene.py
python dataset/geometry_check.py
```

The first three layouts are in source.py. The fourth is a separate experiment in add_scene.py. The tools refuse to overwrite existing scene folders. Store the untracked intake/arcades-v1 folder locally. The scripts do not upload files. See the [data policy](../DATA_POLICY.md) and [release checks](../RELEASE.md). Original project code is Apache 2.0. Data rights review is pending. CPU tools and their binaries are separate dependencies. Check their redistribution terms before packaging any of them.

## What the files mean

Each layout has a candidates.json inventory with hashes, two 896×448 mono spherical MP4s (81 frames at 15 fps), 56 static RGB views and corresponding NumPy range maps. MP4s have the [Google spherical v1 metadata](https://github.com/google/spatial-media/blob/master/docs/spherical-video-rfc.md). Starting yaw faces negative Z. Camera heights are 1.20 m and 1.65 m above the same floor. Clip motion comes from the lights. This is an intentionally simple dataset, with stylized materials and repeated geometry. It cannot establish photographic quality or generalization.

For reconstruction, each of six translated origins has six horizontal views plus up and down. Eight additional center views are references. Images are 320×320 with 100° field of view, using a camera-to-world matrix and OpenCV axes (X right, Y down, Z forward). World Y is up. Unproject a pixel by normalizing its camera ray at pixel center, multiplying by the stored range in meters, rotating and adding the origin. Infinite range indicates the distant background. Do not convert infinity to a surface. geometry_check.py independently verifies the reconstructed points against the analytic floor and wall radii.

## Review and potential experiment

checks.json covers the first three layouts. twilight/clip-checks.json and twilight/static-checks.json cover the fourth. Never feed these inventories directly to a trainer. Discard flagged images and their paired range maps from consideration. A flag is a detector response, not proof that a person exists. CPU frontal-face and pedestrian classifiers have blind spots. A clean scan is insufficient for approval. The automated screen covers six overlapping 100° views per decoded frame, including wrap and poles, and every static input. Full human review and rights checks remain outstanding. No approved training records exist.

After approval, evaluate a separate static splat fit per scene with [gsplat](https://github.com/nerfstudio-project/gsplat) on free hosted compute. Initialize from verified finite range samples of input views only and reserve center views for error measurement. Keep all related layouts together for any subsequent video-model split. Composite independently animated lights using depth. Compare against the direct CPU renderer on held-out viewpoints, including seam-centered and pole views, peak memory and complete frame time. Single-origin rotation alone cannot teach parallax. A static splat fit alone cannot learn moving objects. If direct rendering is better, retain it as the data source.
