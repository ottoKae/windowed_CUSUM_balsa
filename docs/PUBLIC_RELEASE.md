# Public snapshot

The current selection contains the numerical library, the original first-post
W36/TDA/STP dependency chain, current figure renderers/helpers, synthetic examples,
schemas, selected tests, and the author TeX, bibliography, main/supplementary PDFs
and seven approved figure PDFs, plus current experiment sources and 22 checked
aggregate result tables. The numerical study dataset is published separately on
Zenodo (see the data guide). GitHub does not distribute raw data, real row-level
tables, exact geometry, private experiment records, PPTX sources or
archives. The manuscript content and scientific results are unchanged by this
organization task.

## Selection and history

`configs/public_export.json` is the explicit allowlist. Its `approved_pdfs`
section authorizes particular PDF paths and SHA-256 hashes; it is not a blanket
permission to export PDF files. The generated `PUBLIC_FILES.json` records every
exported file. The default-deny `.gitignore` follows the public file selection;
files already tracked by Git need separate index handling.

Prepare a fresh candidate from the author workspace:

```sh
python tooling/release/export_public.py --output dist/public_repository_20261114
```

The destination must not already exist. Use another fresh name for a subsequent
candidate. The export contains no `.git` directory or old repository history.
This boundary matters because historical objects, including earlier PPTX files,
can retain personal metadata even when those files are absent from the current
working tree. Existing author history is retained locally. This preparation
does not push, change repository visibility or rewrite history.

## Verify the public checkout

From the exported directory, using Python 3.12:

```sh
python tooling/release/export_public.py --verify .
python -m pip install ".[io,validation,geo,figures]" -c configs/requirements-reproduce.txt
python -m pip install pytest -c configs/requirements-reproduce.txt
python -I -c "import windowed_cusum; from pathlib import Path; assert 'site-packages' in Path(windowed_cusum.__file__).parts"
python -c "from pathlib import Path; Path('.test-tmp').mkdir(exist_ok=True)"
python -I -m pytest tests --import-mode=importlib -q -p no:cacheprovider --basetemp .test-tmp/public-check
python scripts/run_current_pipeline.py --output .test-tmp/current-demo
python scripts/experiments/check_published_results.py
```

The public checkout contains only selected tests. The STP integration test that
needs private frozen outputs skips when those inputs are absent. Use a unique
basetemp for concurrent runs. The example runs the current first-post/TDA/STP
chain on invented data; it does not reproduce real-data study results.
CI uses the selected tests and this demonstration; local checks
do not imply that hosted CI has run.

## Update a public checkout

After reviewing edits, regenerate the manifest from the public paths:

```sh
python tooling/release/export_public.py --refresh-manifest .
python tooling/release/export_public.py --verify .
```

This reads `configs/public_export.json` from the specified checkout and uses its
destination keys. It does not require the author-side source paths, export a
second copy, or add unlisted files. Content screening and approved PDF/binary
hash checks must pass before the old manifest is replaced.

When adding or removing files, update the `files` selection first, then regenerate
`.gitignore` with `python tooling/release/update_public_ignore.py`. Use `git rm`
for removed tracked files, refresh the manifest, and stage the intended changes
before the final `--verify` check. Include the generated `.gitignore` and
`PUBLIC_FILES.json` in the commit. Update approved PDF/binary hashes only after
reviewing those assets. The author-workspace `--output` operation continues to
use the original source mappings when preparing a new public snapshot.

## Local historical inputs

The author-side pixelwise archive now resides at
`archive/windowed_CUSUM_pixelwise_20261203/` within this repository. The former
sibling directory `../windowed_CUSUM_pixelwise/` is no longer required as a
filesystem location. The archive is local only and is excluded from the public
selection; cloning GitHub or downloading the published dataset does not supply
all of these historical inputs.

The FC001 legacy-reuse path in `scripts/fc001_validation_detection.py` reads
the retained `runs/pixelwise_20260914_v1/inputs/` and `cusum_transfer/` records.
Receipt keys retain their original absolute paths; the loader translates the
relocated path for lookup while checking the bytes at the new location.
This does not make the frozen receipts portable between machines.
Full legacy reuse also checks the former author-root `archive_manifest.json`
and frozen code/cache identities. That root manifest is absent from the current
layout, so the retained pixelwise archive alone does not make the old FC001
`--stage run` path runnable. The path-translation regression test does not certify
full legacy replay. Use the current pipeline for supplied-data execution.
The detector comparison in
`tooling/diagnostics/detector-tda-benchmark-20261109/local.py` also requires the
retained `archives/stand_workflow_20260914/src/lr_cusum/` frozen sources and
its other private experiment inputs.

The retained archive contains required inputs, human-reference source evidence,
and frozen source code. Obsolete plots, caches and experiment products have
been removed, so historical manifests do not imply that every old output is
still present. These research replay paths require the corresponding local
inputs; the public synthetic demonstration does not require this archive.

## Manuscript and figures

Read `manuscript_JAG/main.pdf` and `manuscript_JAG/supplementary.pdf` directly.
The seven approved figure PDFs accompany the unchanged TeX. Figure rendering
from source still requires the private frozen inputs described in
`provenance/figures/source_spec.json`; supplying finished PDFs does not release
those inputs. The historical `scripts/figures/build_all.py` is not the current
seven-figure renderer.

The official CAS 2.4 classes, common style, bibliography style and thumbnail
icons are distributed beside the manuscript. The complete unmodified
[upstream archive and notices](third_party/els-cas-templates/PROVENANCE.txt)
are retained under `docs/third_party/els-cas-templates/`. Their LPPL terms
remain in force; the project's MIT license does not replace them. Approved
archive/icon hashes are listed in `configs/public_export.json`; all other
unapproved binary files remain excluded. See `manuscript_JAG/BUILDING.md`
for standard TeX package dependencies.

For licensing and data boundaries, see the
[release policy](../provenance/PUBLIC_RELEASE_POLICY.md). The separate V1.0.0 data
release is available at [Zenodo](https://doi.org/10.5281/zenodo.24223182) under
CC BY-NC-SA 4.0; software remains MIT-licensed. Data archives stay out of Git.
