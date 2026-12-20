# 360video

Open research on generating photorealistic, monoscopic 360° × 180° video directly from text. The first benchmark asks for an empty courtyard with flowing water, continuous arches and a level, eye-height view.

**Early research prototype.** The CPU experiments run today. The native video benchmark awaits a hosted GPU run. There are no approved training clips, trained project weights or verified photorealistic outputs yet.

## Run the CPU experiment

From the repository root, run this command with Python 3. It uses only the standard library and downloads nothing.

```bash
python3 -B experiments/check.py
```

The test moves an edge through 32 starting positions and compares fixed decoder boundaries with boundaries chosen across the whole clip. It prints the mean and worst errors and runs four unit tests. This simplified signal test does not measure video quality or GPU memory.

## Explore the project

| Experiment | What it tests |
|---|---|
| [Text-to-360° notebook](experiments/native/README.md) | Can Wan and PanoWan generate a coherent sphere from text and noise? Check the seam, both poles, motion and camera height. |
| [Decoder experiment](experiments/README.md) | Can smaller overlapping strips reduce peak memory without introducing visible joins? |
| [Arcades data generator](dataset/README.md) | Can we reproduce calibrated viewpoints and screen private synthetic candidates on CPU? |
| [Research plan](360-research.md) | Model choice, camera placement, performance targets and criteria for fine-tuning. |

GPU notebooks are optional and require a compatible hosted runtime. Check available quota, memory and software terms before starting. The notebooks block common local setups. Keep runs private and clear cell outputs before contributing.

## Contributing

Run the CPU tests before submitting code. Include steps to reproduce results and distinguish measured results from targets. Do not submit footage, model weights, credentials, personal information or private review records. See the [data policy](DATA_POLICY.md), [source register](footage-sources.csv) and [release review](RELEASE.md).

## License

Original project code and documentation use [Apache 2.0](LICENSE). External models, dependencies and hosted runtimes have their own terms. This repository does not redistribute third-party checkpoints. We cannot verify the full training history of upstream models or guarantee face-free inference.
