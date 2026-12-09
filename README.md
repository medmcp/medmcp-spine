# medmcp-spine

Whole-spine segmentation as an installable [MedMCP](https://medmcp.ai) tool
stack, wrapping [SPINEPS](https://github.com/Hendrik-code/spineps).

Segments a sagittal T2-weighted MR or a CT scan into a **semantic mask** of the
spinal structures (vertebra subregions, discs, endplates, and — on MR — spinal
cord and canal), an **instance mask** separating individual vertebrae and
intervertebral discs, **named vertebra levels** (C1, T5, L3 …), a **centroid
file**, per-structure **volume tables** and a **QC snapshot**.

<p align="center">
  <a href="https://medmcp.ai">medmcp.ai</a> ·
  <a href="https://github.com/medmcp/medmcp">main repository</a>
</p>

> [!NOTE]
> This repository is for developers. To use the stack, install the MedMCP app and
> add it through the workspace UI (**Settings → Stacks → Available →
> medmcp-spine**), which pulls the image, reads its `org.medmcp.stack` label,
> extracts the skill and writes the `stacks.d/medmcp-spine.toml` manifest.

> [!WARNING]
> SPINEPS and MedMCP are research software under active development and are
> **not licensed for clinical use**. Segmentations produced here are research
> outputs, not clinical findings.

---

## Tool inventory

| Tool name | Description | Inputs | Outputs |
|---|---|---|---|
| `segment_spine` | Run the SPINEPS pipeline on one volume: semantic and instance masks, vertebra labeling, centroids, volumes, snapshot | `input_path: Path`, `output_dir: Path \| None`, `modality: "auto" \| "t2w" \| "ct"`, `labeling: bool`, `device: "auto" \| "cuda" \| "mps" \| "cpu"`, `override: bool`, `ignore_compatibility: bool` | Eight paths (`semantic_path`, `instance_path`, two `*_dseg.tsv` label tables, two `*-volumes.csv`, `centroids_path`, `snapshot_path`), the `derivatives_dir`, `sidecar_paths`, `vertebrae`, `n_discs`, `device`, `crop_applied`, `reused`, `warnings` |
| `list_spine_models` | Which models ship in this image and run offline | — | `available`, `unavailable`, `modalities`, `weights_dir`, `weights_present`, `warnings` |
| `list_spine_labels` | Label integers for the semantic and instance masks, per modality | `modality: "all" \| "t2w" \| "ct"` | `semantic` (per modality), `instance`, the disc/endplate offset convention |

Outputs follow MedMCP's file convention. Beside the input: the two label maps
`<stem>_seg-semantic_desc-spineps_dseg.nii.gz` and
`<stem>_seg-instance_desc-spineps_dseg.nii.gz`, each with a `.tsv` (`index`,
`name`) naming the labels present, and SPINEPS's own BIDS derivatives tree under
`<stem>_desc-spineps/derivatives_seg/`. In `results/medmcp/spine/`:
`<stem>_semantic-volumes.csv` and `<stem>_instance-volumes.csv`
(`structure,volume_mm3`), `<stem>_centroids.json` and `<stem>_snapshot.png`.
Every file has a `.json` sidecar. A folder given as `output_dir` is used as it is
for all of them.

Volumes are voxel counts times the voxel volume, with no partial-volume
correction — approximate, and more so on thick slices.

## Models

| Model | Phase | Modality | Baked | What it does |
|---|---|---|---|---|
| `vibeseg-100` | crop | any | yes | VIBESegmentator whole-body model (TPTBox dataset 100). Predicts the spine so the pipeline can crop to it before segmenting. Mandatory for CT (needs_corp) and used for high-resolution T2w. |
| `t2w` | semantic | t2w | yes | Semantic segmentation of 14 spinal structures on sagittal T2w MR. |
| `instance` | instance | t2w | yes | Vertebra and disc instance masks from the T2w semantic mask. |
| `t2w_labeling` | labeling | t2w | yes | Vertebra labeling (VERIDAH) for T2w MR: names each instance C1-L6/S1. |
| `ct` | semantic | ct | yes | Semantic segmentation of the spinal structures on CT. |
| `ct_instance` | instance | ct | yes | Vertebra and disc instance masks from the CT semantic mask. |
| `ct_labeling` | labeling | ct | yes | Vertebra labeling for CT: names each instance C1-L6/S1. |
| `t1w` | semantic | t1w | no | Semantic segmentation on T1w MR. Not shipped in this image. |
| `vibe` | semantic | vibe | no | Semantic segmentation on VIBE MR. Not shipped in this image. |

Weights are **baked into the image at build time**: stack containers run with a
single bind mount and no network egress, so nothing is downloaded at inference
time. [`tools/models.py`](src/medmcp_spine/tools/models.py) is the single source
of truth — the Dockerfile reads it to decide what to bake, and the tools read it
to report what they can run, so the image and its advertised capabilities cannot
drift apart. `t1w` and `vibe` are declared but not baked, so
`list_spine_models()` can explain the gap instead of failing on a download.

`vibeseg-100` is easy to miss and **not optional**. It is a TPTBox model, not a
SPINEPS one, used to crop to the spine before segmenting. The CT semantic model's
`inference_config` sets `needs_corp: true`, which makes that step unconditional,
and `auto_crop_to_spine="auto"` also fires when the semantic model's largest
spacing is ≤ 1.2 mm and the volume exceeds 200³ voxels — the common T2w case.
Without it baked, the first CT call would try to pull ~2 GB mid-inference and
fail in an egress-less container.

## Labels

The label sets **differ by modality**, which matters: reading a CT mask with the
T2w table names the wrong anatomy and yields measurements that look plausible and
are wrong. Call `list_spine_labels()` for the modality that produced the mask.

Semantic mask (`*_seg-semantic_desc-spineps_dseg.nii.gz`), following TPTBox's `Location` numbering:

| Label | T2w | CT |
|---|---|---|
| 26 | S1 (sacrum) | — |
| 41–48 | posterior elements (arcus, spinosus, costal, articular L/R) | same |
| 49 | Vertebra_Corpus_border | same |
| 50 | — | Vertebra_Corpus |
| 51 | — | Dens_axis |
| 52 / 53 | Vertebral_Body_Endplate_Superior / _Inferior | same |
| 60 / 61 | Spinal_Cord / Spinal_Canal | — |
| 62 | Endplate | Endplate |
| 70–74 | — | sacral ala L/R, posterior sacral elements, body, endplate |
| 80 | — | Metal |
| 100 | Vertebra_Disc | Vertebra_Disc |

Labels 52 and 53 are the split endplates: the CT model predicts them directly,
while on T2w post-processing derives them from the generic `Endplate` (62),
leaving whatever stays unclaimed as 62 — which is also why a CT mask can carry a
62 its own model never declares.

Instance mask (`*_seg-instance_desc-spineps_dseg.nii.gz`): each vertebra carries its own id — 1–7 are
C1–C7, 8–19 are T1–T12, 20–25 are L1–L6, 26 is S1, 27 is Cocc, and 28 is T13 —
while the disc below vertebra X is `100 + X` and its endplate `200 + X`. Without
`labeling=True` the ids are the order the vertebrae were found, **not** anatomical
levels, and the tool refuses to name them.

---

## Skill inventory

| Skill | What it is for |
|---|---|
| `spine-segmentation` | Confirming the input and modality, running `segment_spine`, and interpreting the masks without guessing label integers. |

Skills live in `src/medmcp_spine/skills/<task-name>/SKILL.md`: the workflow steps
and the gotchas for a task, not a description of the tools. The `name:` field
matches the directory name.

### Bundled tools

| Tool / weights | Used by | Source | License |
|---|---|---|---|
| SPINEPS (code + semantic/instance/labeling weights, baked into the image) | `segment_spine` | [Hendrik-code/spineps](https://github.com/Hendrik-code/spineps) | [Apache 2.0](https://github.com/Hendrik-code/spineps/blob/main/LICENSE) |
| VIBESegmentator dataset-100 weights (spine crop, baked into the image) | `segment_spine` | [TPTBox](https://github.com/Hendrik-code/TPTBox) | [Apache 2.0](https://github.com/Hendrik-code/TPTBox/blob/main/LICENSE) |
| nnU-Net v2 (inference engine behind both phases) | `segment_spine` | [MIC-DKFZ/nnUNet](https://github.com/MIC-DKFZ/nnUNet) | [Apache 2.0](https://github.com/MIC-DKFZ/nnUNet/blob/master/LICENSE) |
| ANTs / antspyx (N4 bias field correction) | `segment_spine` | [ANTsX/ANTsPy](https://github.com/ANTsX/ANTsPy) | [Apache 2.0](https://github.com/ANTsX/ANTsPy/blob/master/LICENSE.md) |
| MONAI, PyTorch Lightning (model code and inference plumbing) | `segment_spine` | [MONAI](https://github.com/Project-MONAI/MONAI), [Lightning](https://github.com/Lightning-AI/pytorch-lightning) | Apache 2.0 |

### Citation

Results produced with this stack should cite the underlying work, not this
package:

- **SPINEPS** — Möller H, et al. "SPINEPS—automatic whole spine segmentation of
  T2-weighted MR images using a two-phase approach to multi-class semantic and
  instance segmentation." *European Radiology* (2024).
  [doi:10.1007/s00330-024-11155-y](https://doi.org/10.1007/s00330-024-11155-y)
- **VIBESegmentator** (the spine crop) — *European Radiology* (2025).
  [doi:10.1007/s00330-025-12035-9](https://doi.org/10.1007/s00330-025-12035-9)
- **nnU-Net** — Isensee F, et al. "nnU-Net: a self-configuring method for deep
  learning-based biomedical image segmentation." *Nature Methods* (2021).
  [doi:10.1038/s41592-020-01008-z](https://doi.org/10.1038/s41592-020-01008-z)

Full third-party attribution belongs in [`NOTICE`](NOTICE).

### Hardware requirements

- `segment_spine`: a CUDA GPU is strongly recommended. One call on a sagittal
  T2w of 24 × 448 × 438 voxels at 3.3 × 0.63 × 0.64 mm took **87 s** on a single
  NVIDIA A40, over stdio with the container already up (measured 2026-10-22,
  `labeling=True`, the crop phase not triggered). 65 s of that is the SPINEPS
  pipeline, which the result reports as `runtime_sec`. The rest is start-up cost
  the subprocess pays per call: 17 s to import SPINEPS and torch and 3 s to load
  the three models, measured separately in the same image. A high-resolution T2w
  also runs the crop phase, and every CT runs it unconditionally, so both take
  longer than the numbers above. On CPU the same work is 20–60 minutes and can
  exceed this stack's 1800 s tool budget. Roughly 8 GB of VRAM covers the
  instance phase at the default batch size; SPINEPS falls back to one cutout at a
  time on out-of-memory. The CPU path works and is reported in the result, with a
  warning, so a silent fallback never happens.
- `list_spine_models`, `list_spine_labels`: no GPU, no weights, no I/O.
- The image is **16.7 GB**: 7.4 GB of installed dependencies (torch/cu128,
  nnU-Net, MONAI, antspyx), 4.9 GB of baked weights (2.6 GB SPINEPS, 2.3 GB
  VIBESeg), and the shared `medmcp-base` layers underneath. It is **amd64 only**
  today, because antspyx, pinned to 0.6.3 by SPINEPS, publishes x86_64 wheels
  only, and an aarch64 source build on top of an image this size does not fit a
  hosted runner; [`.github/workflows/images.yml`](.github/workflows/images.yml)
  has the full reasoning. The core refuses to install a foreign-arch stack image,
  so this stack is uninstallable on arm64 hosts.
- **Runs fully offline.** The weights are baked into the image and the container
  needs no network at inference time.

---

## Development

### Develop in the dev container (recommended)

This repo ships a dev container (`.devcontainer/`) with the full toolchain
(Python 3.12 + uv, `just`, git, Docker CLI). It derives from the shared
`medmcp-base` image, so build that once from the core repo first (`just docker-base`
in a `medmcp` checkout). Then open the repo with the **Dev Container** action in
PyCharm (2024.2+) or **Reopen in Container** in VS Code — `uv sync` runs on first
start. See the core repo's [CONTRIBUTING](https://github.com/medmcp/medmcp/blob/main/CONTRIBUTING.md)
for IDE specifics.

### Local install (alternative)

```bash
just setup     # install uv, sync dev environment, register pre-commit hooks
just check     # lint + format-check + typecheck + tests
just fix       # auto-fix lint and format
```

For local agent use, install the stack into its own uv tool environment:

```bash
uv tool install --editable .
```

The package registers itself via the `[medmcp.stacks]` entry point, and a
uv-tool install wins over a container manifest of the same name, so this shadows
the installed image until you `uv tool uninstall medmcp-spine`.

Python is pinned to ≥ 3.12 and CI tests 3.12 and 3.13. torch is pinned to
`2.7.1` from the **cu128** index to match the fleet's CUDA 12.8 / driver R570
floor — do not add `--torch-backend=auto`, which would override that pin.

### Container image (deployment)

```bash
just docker-build           # build the stack image (FROM medmcp-base)
just docker-smoke           # drive it over stdio with --network none
```

The build bakes every model listed in `tools/models.py` and then verifies it: each
id must re-resolve to a folder inside `$SPINEPS_SEGMENTOR_MODELS` (the actual
offline guarantee), and each semantic model's own `inference_config.json` must
resolve to a label set contained in the tables above. A new SPINEPS release that
renames a weight folder or adds a label therefore fails the build instead of
silently downloading at inference time or mislabelling a structure.

The **Image** workflow builds the same thing on `ubuntu-latest` and, on merge to
`main`, pushes it as `ghcr.io/medmcp/spine:main` and `ghcr.io/medmcp/spine:<sha>`.
It pushes rather than loads: a runner has no room to materialise an image this
size twice, which is why those assertions live in the Dockerfile and fail the
build before anything is published. Two cold pull-request runs, neither with a
registry build cache to import, took 6.5 and 8 min in the build step and 10 and
11.5 min for the whole job; the disk reclaim that makes room for the image
accounts for up to 3 min of that.

It is a stdio MCP server. The medmcp **core** launches it on demand via a
`stacks.d/medmcp-spine.toml` manifest (`docker run -i --device nvidia.com/gpu=…`,
CDI), so deployment nodes need no host Python install.

### Staying in sync with the template

Files shared with [medmcp-template](https://github.com/medmcp/medmcp-template) are
listed in `scripts/shared-files.txt`. The **Template drift** workflow reports when
one of them diverges; `./scripts/sync-from-template.sh` pulls them back. A change
that belongs in every stack goes in the template, not here.

## Pairs with

- **medmcp-dicom** — produces the NIfTI this stack segments.
- **medmcp-tptbox** — reorient or resample an input this stack refuses, and feed
  the `*_seg-instance_desc-spineps_dseg.nii.gz` output to its `compute_poi`.

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Short version: fork, `just setup`, `just check`, open a PR against `main`.

### Contributors

<!-- ALL-CONTRIBUTORS-LIST:START - Do not remove or modify this section -->
<!-- prettier-ignore-start -->
<!-- markdownlint-disable -->
<!-- ALL-CONTRIBUTORS-LIST:END -->

This project follows the [all-contributors](https://allcontributors.org) specification — contributions of any kind are welcome!

## License

[Apache 2.0](LICENSE). SPINEPS is Apache-2.0; confirm the terms attached to the
released model weights before redistributing an image that bakes them.
Third-party tools, model weights, and templates bundled by this stack retain
their own licenses and are attributed in [`NOTICE`](NOTICE).
