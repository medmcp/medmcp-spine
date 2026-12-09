---
name: spine-segmentation
description: >
  Segment the whole spine in a sagittal T2-weighted MR or a CT scan with
  SPINEPS. Produces a semantic mask of the spinal structures, an instance mask
  separating individual vertebrae and intervertebral discs, named vertebra
  levels, centroids, volume tables and a QC snapshot.
compatibility: Requires the medmcp-spine MCP server (console script medmcp-spine).
license: Apache-2.0
---

## When to use

Use this workflow when the user wants vertebrae, intervertebral discs, the
spinal cord or the spinal canal delineated in a **sagittal T2-weighted MR** or a
**CT** scan — to measure a vertebral body, count or name levels, locate a disc,
or produce masks for downstream analysis.

Do **not** use it for other contrasts (T1w, VIBE). Those models exist upstream
but are not shipped in this image, and the stack has no network access to fetch
them. Call `list_spine_models()` if you need to confirm what is available.

If the user only has DICOM data, convert it first with the **medmcp-dicom**
stack, then come back here with the resulting NIfTI.

## Workflow — spine-segmentation

### Step 1 — Establish the input and confirm

You need one thing: the absolute path to a NIfTI file (`.nii` or `.nii.gz`).
Workspace paths are identical inside this container and on the host, so pass the
path exactly as it appears in the workspace.

Decide the modality before calling. If the file name carries a BIDS suffix
(`_T2w`, `_ct`) the tool reads it; otherwise it falls back to the voxel
intensity range. If you already know the modality from context, pass it
explicitly rather than relying on inference.

Present the concrete values back to the user — fill in the actual strings, not
placeholders:

> **Proposed settings**
> - Input: `/workspace/study/sub-001_T2w.nii.gz`
> - Modality: `t2w`
> - Vertebra labeling: enabled
> - Outputs: beside the input, tables in `results/medmcp/spine/` (or a folder you name)
>
> Reply **yes** to proceed.

**Do not call `segment_spine` until the user confirms.** A run takes minutes on
a GPU and up to an hour on CPU, so a wrong path is expensive.

### Step 2 — Run the segmentation

Call `segment_spine(input_path, output_dir=..., modality=..., labeling=True)`.

- `output_dir` is optional. By default the two label maps (with `.tsv` label
  tables and `.json` sidecars) and the SPINEPS folder `<stem>_desc-spineps/` go
  beside the input, and the volume tables, centroids and snapshot go to
  `results/medmcp/spine/`. A folder the user names is used as it is for all of
  them. The result lists every path, including `sidecar_paths`; pass those on
  rather than guessing names.
- `modality`: `"t2w"`, `"ct"` or `"auto"`.
- `labeling=True` (default) also names each vertebra (C1, T5, L3 …). Set it to
  `False` only if the user explicitly wants raw instances; without it the ids
  are **not** anatomical levels and must not be reported as such.
- `device="auto"` picks the GPU when there is one. Pass `"cpu"` only when asked.
- `override=False` (default) reuses existing outputs. If the result says they
  were reused and the user wants a fresh run, re-call with `override=True`.
- `ignore_compatibility=True` forces a run that the plane check refused. Use it
  only after telling the user why it was refused.

Then follow the `_render` instructions in the result.

### Step 3 — Interpreting labels

Before extracting, naming or measuring any structure, call `list_spine_labels()`
and use the values it returns for **the modality that produced the mask**.

**Never guess label integers, and never reuse them across modalities.** The maps
genuinely differ: CT emits the sacrum as subregions (`70`–`74`) plus a
`Dens_axis` and a `Metal` class and has no spinal cord or canal, while T2w emits
cord (`60`), canal (`61`) and a single sacrum label (`26`). Reading a CT mask
with the T2w map names the wrong anatomy and produces measurements that look
plausible and are wrong.

## Gotchas

- **Sagittal acquisition matters.** SPINEPS was developed and validated on
  sagittal T2w scans. The tool refuses an axial or coronal volume outright,
  because SPINEPS itself would reject it minutes into the run. Reorienting or
  resampling first (the **medmcp-tptbox** stack's `process_nifti`) is the real
  fix; `ignore_compatibility=true` only silences the check.
- **Only T2w and CT are available offline.** T1w and VIBE are declared in the
  registry but not baked into this image, so requesting them fails. Say so
  plainly rather than retrying.
- **Outputs are reused by default.** A second call on the same input returns
  immediately with `reused: true` and a warning, not a recomputation. That is
  usually what you want; use `override=true` when something upstream changed.
- **Modality inference is a fallback, not a guarantee.** It reads the BIDS
  suffix first and the intensity range second. If the tool raises asking for an
  explicit modality, ask the user — do not guess and re-call.
- **The file name's BIDS entities beyond `sub-` are not passed to SPINEPS.** The
  tool stages the input under a plain `sub-<label>_<modality>` name so every
  write stays inside the SPINEPS folder and a non-standard `acq-` value cannot fail the
  model's compatibility check. The acquisition plane is taken from the image
  geometry instead. The result says which entities were dropped; relay that.
- **Runtime.** Minutes per scan on a GPU; 20–60 minutes on CPU, which can exceed
  the stack's 30-minute tool budget. Tell the user before starting.
- **Volumes are voxel counts times the voxel volume.** They are not
  partial-volume corrected, so treat them as approximate, especially on thick
  slices.
- **Research software.** SPINEPS is not licensed for clinical use. If the
  conversation turns to diagnosis, treatment planning or any clinical decision,
  stop and say so.
- **Cite the method** when the user is writing anything up: Möller et al.,
  "SPINEPS—automatic whole spine segmentation of T2-weighted MR images using a
  two-phase approach to multi-class semantic and instance segmentation",
  *European Radiology* (2024). doi:10.1007/s00330-024-11155-y
