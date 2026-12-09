# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

The public contract of a stack is each tool's **name, parameters and result
keys**; changes to those are what the version numbers below track.

## [Unreleased]

## [0.2.0] - 2026-12-09

### Changed

- `segment_spine` follows MedMCP's file convention. The masks and SPINEPS's
  folder go beside the input, the tables, centroids and snapshot go to
  `results/medmcp/spine/`, and every file has a `.json` sidecar. A given
  `output_dir` is used as it is for all of them. The label tables are
  `_dseg.tsv` (`index`, `name`) instead of `_labels.csv`. The result gains
  `sidecar_paths`; its other keys are unchanged. What the tool produces is the same.

  | Before | After |
  |---|---|
  | `<stem>_spine_dseg.nii.gz` | `<stem>_seg-semantic_desc-spineps_dseg.nii.gz` |
  | `<stem>_vert_dseg.nii.gz` | `<stem>_seg-instance_desc-spineps_dseg.nii.gz` |
  | `<stem>_spine_labels.csv`, `<stem>_vert_labels.csv` | `<stem>_seg-semantic_desc-spineps_dseg.tsv`, `<stem>_seg-instance_desc-spineps_dseg.tsv` |
  | `<stem>_spine_volumes.csv`, `<stem>_vert_volumes.csv` | `results/medmcp/spine/<source folders>/<stem>_semantic-volumes.csv`, `<stem>_instance-volumes.csv` |
  | `<stem>_ctd.json`, `<stem>_snapshot.png` | `results/medmcp/spine/<stem>_centroids.json`, `<stem>_snapshot.png` |
  | `<stem>_spineps/` | `<stem>_desc-spineps/` |

### Fixed

- Output names: a source whose name ends in `_` or `-` (dcm2niix's `3000534_.nii.gz`) no longer gives a doubled separator (`3000534__desc-…`); `_outputs.py` from medmcp-template.


## [0.1.0] - 2026-11-29

### Fixed

- `segment_spine`: a rejected scan now says why (for example a non-isotropic plane) and how to fix it. Before, it said "see the warnings above" and named a command-line flag.
- `segment_spine` no longer waits 40 minutes before running on unified-memory
  GPUs (DGX Spark / GB10). TPTBox waits while more than 70 % of GPU memory looks
  used, and there CUDA counts the page cache as used, so after a large file copy
  every run waited the full 40 minutes. The wait is switched off; the stack uses
  the GPU it was given.

### Added

- Releases: a version tag publishes the image as `:X.Y.Z`, `:X.Y` and `:latest`, signed, with a GitHub Release, and the stack reports its own version to MedMCP. Before, it reported the mcp library's version.
- Every tool declares its effect (read-only, writes new files, destructive) for MedMCP's approval card.
- Whole-spine segmentation on SPINEPS 2.1.3: `segment_spine`,
  `list_spine_models` and `list_spine_labels`. One call produces the semantic
  and instance masks, named vertebra levels, centroids, a QC snapshot and
  per-structure volume tables, written under the caller's `output_dir` and
  nowhere else.
- `tools/models.py`, a pure-data registry of the models and their label tables.
  The container build loads it on its own to decide what to bake and the tools
  read it to report what they can run, so the image cannot ship a different set
  than it advertises, and `list_spine_labels` answers without importing SPINEPS,
  torch or TPTBox.
- Inference runs out-of-process (`tools/_run_spineps.py`). stdout is the
  JSON-RPC frame, mcp 1.x does not shield fd 1, and SPINEPS, nnU-Net and ANTs all
  print to it — a plain `import spineps` emits a multi-page traceback, because
  MONAI installs a warning handler that dumps a stack for an einops
  SyntaxWarning. In-process, that alone would corrupt the session.
- A GPU image with the weights baked at build time, so the container runs with no
  network. The build re-resolves every model id to prove it is local, writes
  `baked_models.json` for the tools' pre-flight check, and verifies each semantic
  model's own `inference_config.json` against the registry's label tables. It
  also smoke-tests itself, because at 16.7 GB CI cannot load the image.
- The build links TPTBox's VibeSeg loader path at the baked crop weights.
  `$VIBESEG_WEIGHTS_PATH` is read only by TPTBox's downloader, while its
  inference loader globs a hardcoded path inside site-packages, so baking alone
  left the crop invisible and every CT died with "coroutine raised StopIteration"
  mid-call. The build now asserts the loader's own globs resolve.
- `just docker-smoke`, which drives the built image over stdio with
  `--network none` and asserts the protocol stream carries only JSON.

### Notes for anyone who saw the pre-template prototype

An earlier, unversioned implementation of this stack existed outside git. What
changed, beyond the move onto the template:

- `spineps.seg_run.process_img_nii` no longer exists in 2.1.x. This calls
  `segment_image` and reads its documented output keys (`out_spine`, `out_vert`,
  `out_ctd`, `out_snap`, `out_vibeseg`) instead of guessing artefacts from file
  names, and it `.load()`s each model, which the prototype never did.
- mcp 2.x `MCPServer` → `FastMCP` (`mcp>=1.9,<2`, the ecosystem-wide cap), and
  `get_mcp_config()` → `server.server_config()`. Losing mcp 2.x's fd-1
  protection is what makes the inference subprocess load-bearing rather than
  merely tidy.
- Python 3.13 is supported again: antspyx 0.6.3 ships cp313 wheels, so the old
  `<3.13` cap is gone and CI tests both versions.
- Inputs are staged under `output_dir`, so every write stays inside it and a
  non-standard BIDS `acq-` value can no longer fail a model's compatibility check
  minutes into a run. The acquisition plane is checked up front from the affine
  instead.

### Known limitations

- **amd64 only.** The image is 16.7 GB and antspyx (pinned to 0.6.3 by SPINEPS)
  publishes x86_64 wheels only, so the second architecture does not fit a hosted
  runner. The core refuses to install a foreign-arch stack image, so this stack
  is uninstallable on arm64 hosts. `tests/test_image.py` fails the day antspyx
  ships an aarch64 wheel; the arm64 toolchain stays in the Dockerfile so
  re-enabling the leg is a workflow change.
- Volumes are voxel counts times the voxel volume, with no partial-volume
  correction.

---

The scaffolding this repository started from, and its own history, live in
[medmcp-template](https://github.com/medmcp/medmcp-template/blob/main/CHANGELOG.md).
Files shared with it are listed in `scripts/shared-files.txt`.

