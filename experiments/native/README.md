# Can the video model generate a believable sphere from text alone?

**Unverified.** The [hosted notebook](text-to-360.ipynb) benchmarks third-party Wan 2.1 1.3B with PanoWan. It is separate from both Arcades and the VAE-only experiment. The project has no independently trained checkpoint yet.

## What counts as evidence

1. Use a text prompt, random seed and model weights only. No input photograph, panorama, source video, geometry, Gaussian splats or view stitching. Record the exact checkpoint and adapter revisions. The [upstream pipeline](https://github.com/VariantConst/PanoWan/blob/b76c0e358001a1c337d365a3d0cdfcd6bf0c2de5/src/diffsynth/pipelines/wan_video.py) warps noise by latitude, rotates longitudes during denoising, and wraps latent borders before decoding. The notebook checks target keys and verifies that a sampled model weight changed. This detects a missing adapter, not every possible loading error.
2. Keep the first 81 frames at 896×448, 15 fps, without enhancement. The spherical tag describes playback. It cannot fix geometry. Save raw.mp4, run.json and wrap-up-down-front.png privately. The inspection sheet shows the seam, zenith, nadir and forward direction at frames 0, 40 and 80. Frame differences can reflect flicker, and a low seam difference can reflect blur. Neither is a visual pass.
3. Watch the entire raw result in a spherical player, including a full turn, poles and a view centered on the seam. Reject visible joins, repeated scene halves, malformed structures, floating eye height, cuts, frozen action, swimming textures, unintended camera drift, people or faces. Check water and shadows against stable architecture. Require independent human assessment of camera-like lighting, material detail, scale and credible motion. The preview provides only 224 source pixels across 90° at the equator.
4. For a realism claim, preregister ten distinct environments and three seeds each. Review all attempts including failures at the intended delivery resolution in phone and headset views. Proposed bar: at least 24 of 30 pass every criterion with two independent reviewers agreeing on each accepted clip. Report failures and separate native from upscaled results. For our own model repeat with a versioned project checkpoint and identical prompts and seeds. Keep postprocessing out of the native score.

## Environment and limitations

Build with `python3 experiments/native/build.py`. The standalone notebook embeds the local MP4 tagger, checksums and inspection functions. Run only in a fresh, private hosted environment with free quota, no mounted drives or credentials. It requests no paid resources and cannot verify provider billing. Verify free allocation before using it. No uploader, training or local fallback.

The upstream Python 3.13 project specifies PyTorch 2.9.1 and a platform-specific FlashAttention wheel. This experiment uses its source imports, the hosted PyTorch/torchvision pair and the built-in attention fallback where available. This configuration is untested on GPU. The conservative host RAM and native BF16 checks may rule out common free sessions. Never bypass these checks by switching to the local 5090. The saved time excludes installation, downloads and model loading. Before release, freeze and audit the actual working environment.

See [release review](../../RELEASE.md). The model is an external benchmark only. Never add output to training data. No model-generated video, metric or review has been obtained yet.
