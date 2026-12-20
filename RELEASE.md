# Release review

**Status — hold model and dataset publication.** Original source uses [Apache 2.0](LICENSE). No weights, clips or third-party code are included with the experiment. The notebook depends on an existing hosted Python and PyTorch installation. Do not claim full training-data provenance or a face-free model. No jurisdiction-specific legal or patent clearance has been obtained.

| Item | Evidence | Scope of review |
|---|---|---|
| Original scripts and notebook | Project LICENSE | Check contributor authority, origin of contributions and notices before publication. |
| [Wan VAE](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers/tree/0fad780a534b6463e45facd96134c9f345acfa5b/vae) | [Model card](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers) lists Apache 2.0 | External benchmark only. Record hashes and retain upstream notices if ever redistributed. |
| [Diffusers 0.36.0](https://github.com/huggingface/diffusers/blob/v0.36.0/LICENSE) | External Python dependency | Before redistribution, lock and audit the complete environment including PyTorch, CUDA libraries, transitive packages and their notices. |
| [PanoWan](https://github.com/VariantConst/PanoWan) and [adapter](https://huggingface.co/YOUSIKI/PanoWan) | Both list Apache 2.0 | Candidates only. No right to source videos inferred from a model license. |
| Original data | [Data policy](DATA_POLICY.md) | No approved items. Verify ownership, permissions and privacy before any dedication. [CC0](https://creativecommons.org/publicdomain/zero/1.0/) does not clear third-party privacy or publicity rights. |

## Before releasing each artifact

- Record exact versions, hashes, upstream terms, authorship and any modifications. Review licenses separately for code, weights, assets and outputs. Preserve required copyright and attribution notices, include applicable NOTICE material, mark modified upstream files and ship license texts as required by [Apache §§3–6](https://www.apache.org/licenses/LICENSE-2.0).
- Confirm the public package excludes credentials, private reviews, rejected media, machine identifiers and unapproved checkpoints. Scan the actual distribution and its history. Keep the cloud notebook private while testing.
- Document benchmark limitations, model ancestry, output screening and a contact for reports or removal. Apply the data policy before training or sharing examples.
- The Apache patent grant covers specific contributor claims. It cannot establish freedom to operate against other patents. Seek jurisdiction-specific advice before commercialization or if patent protection matters before public disclosure. Do not claim a world-first method or imply camera brand endorsement.

## Native generation experiment — external evaluation only

Use only documented open-source project code and permissively licensed weights as candidates. Exclude research-only, noncommercial, unknown-license or incompatible components from the public implementation. A permissive model card does not resolve rights in upstream training material. Keep candidate data, weights, hosted runtime images and raw outputs out of the public repository.

| Component | Evidence inspected | Outstanding review |
|---|---|---|
| PanoWan code | [Apache 2.0 license at pinned commit](https://github.com/VariantConst/PanoWan/blob/b76c0e358001a1c337d365a3d0cdfcd6bf0c2de5/LICENSE) | Retain applicable notices, check embedded components and dependency licenses. |
| Wan model, VAE, text encoder and tokenizer | [Wan release license](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B/blob/37ec512624d61f7aa208f7ea8140a131f93afc9a/LICENSE.txt) and [UMT5 card](https://huggingface.co/google/umt5-xxl) list Apache 2.0 | Verify component provenance and applicable notices separately before distribution. |
| PanoWan adapter | [Adapter card](https://huggingface.co/YOUSIKI/PanoWan/blob/ce2b4b7fdfbecae87e90b19832d0cde5abb21dcc/README.md) declares Apache 2.0 | Metadata only. Retain license evidence and check upstream provenance before release. |
| GPU runtime and encoding | [CUDA terms](https://docs.nvidia.com/cuda/eula/index.html) and [FFmpeg licensing](https://ffmpeg.org/legal.html) | NVIDIA CUDA has separate proprietary terms. Do not describe the notebook environment as fully open source. Audit actual FFmpeg build, including libx264 and codec obligations. |

[Model inventory](experiments/native/models.json) pins all eight fetched files. The upstream archive is checked separately in the notebook. These hashes identify files and do not establish a license. Require a tested open runtime path and an inventory of all transitive components before claiming an entirely open stack. Do not claim compliance with the [Open Source AI Definition](https://opensource.org/ai/open-source-ai-definition) without evidence for training information, source and parameters.
