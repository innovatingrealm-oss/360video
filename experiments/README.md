# Can we move decoder boundaries away from motion?

This experiment targets seams introduced while decoding a panorama in smaller pieces. It cannot reconstruct two incompatible buildings already generated on opposite sides. Existing work includes [panorama overlap](https://huggingface.co/docs/diffusers/v0.35.1/en/api/pipelines/panorama) and [PanoWan's latent rotation](https://github.com/VariantConst/PanoWan/blob/main/src/diffsynth/pipelines/wan_video.py). This is an experimental combination, with no novelty or patent claim.

For each longitude, measure the mean absolute horizontal change over latent channels and height, then take its maximum over time. Score possible equal-width partitions by the worst weighted neighborhood around any cut. Break ties by total risk. Keep one partition across the clip to avoid moving seams. Gather circular context on both sides of each strip, decode sequentially, discard context and restore original coordinates on CPU. The loop includes longitude zero. Never wrap vertically.

## Local CPU sanity check

Run `python3 -B experiments/check.py`. A moving rectangular pulse crosses a periodic background at 32 starting phases. Compare 12 smoothing passes against the full periodic result. This tests only a one-dimensional local filter. The planner wins on this deliberately sparse example. Dense motion, small details diluted by averaging, global attention and inconsistent latent content can defeat it.

| Filter test | Mean absolute error | Worst absolute error |
|---|---:|---:|
| Fixed cuts with circular context | 0.000701 | 0.07926 |
| Clip-wide choice with equal context | 0.000224 | 0.00688 |

Each strip processes 38 of 128 columns at once. Total work spans 152 columns. The offset choice itself does not save memory relative to fixed tiles. Actual peak VRAM depends on weights, activations, temporal caches and other stages.

## Free hosted trial

Upload [360-cloud.ipynb](360-cloud.ipynb) to [Colab](https://colab.research.google.com/) or [Kaggle](https://www.kaggle.com/code). Choose a free hosted GPU with internet, run all cells, save results.json and disconnect. Do not enable paid compute. Regenerate with `python3 experiments/build_notebook.py`. The notebook is standalone and uses no local files. The environment check catches common local setups but is not hardware isolation.

The test decodes four synthetic latent sequences with the real Wan VAE at 512×256, nine output frames each. Full, no-context, fixed and adaptive modes share inputs. A full decode with wrapped margins provides an imperfect reference. The 28-column adaptive input vs 64 full columns saves input width per call but schedules 112 total columns. CPU assembly and repeated work can cost time. Peak PyTorch allocation includes the VAE, excludes host memory and non-PyTorch allocations. Times include transfers and planning. No GPU result yet.

Provisional target on real outputs after the synthetic test: reduce peak decoder allocation by 25% vs full and worst-column gradient error by 20% vs fixed with equal margins, without worsening temporal error or adding more than 10% latency vs fixed. Repeat with shuffled order and warmups. Check seams in rotated views, pole detail, motion, observer height and the full prompt-to-video time and peak VRAM. Discard the method if the visual benefit disappears or overhead dominates. Decoding is only one stage.

## Local compute policy

No local training or inference. The 5090 advertises a minimum 400 W power limit. Read-only discovery does not establish that the driver can set it. A power cap alone cannot bound utilization or temperature. The required ceiling is strictly below 76°C. Polling cannot guarantee that. Do not start a local workload while the ceiling and partial utilization cannot be assured. Never automatically fall back from a hosted run.
