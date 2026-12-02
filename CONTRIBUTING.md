# Contributing

Use Python 3.12 and the pinned constraints in `configs/requirements-reproduce.txt`.
Install normally and run the commands in [tests/README.md](tests/README.md).
Use invented input examples when reporting a bug. Keep raw imagery, exact stand
geometry, private review notes and credentials out of issues and pull requests.

The W36 detector configuration, final score snapshot and sampling design are
versioned scientific records. A change to the algorithm or reference evidence
requires a new result version; do not overwrite the frozen evidence to make a
test pass. Manuscript prose and figures remain author-controlled.

Code belongs in `src/windowed_cusum/`, entry points in `scripts/`, reusable checks in
`tests/`, and disposable output in `.test-tmp/`. Do not run author-side release or
sample-collection assembly tools unless their original local inputs are available.
Readers can verify an existing public snapshot without those inputs:

```sh
python tooling/release/export_public.py --verify .
```

`PUBLIC_FILES.json` records exact exported bytes. `.gitattributes` preserves these
bytes across Git checkouts. After reviewing a public-file change, regenerate the
manifest with the existing tool rather than editing hashes by hand:

```sh
python tooling/release/export_public.py --refresh-manifest .
python tooling/release/export_public.py --verify .
```

For additions or removals, update the destination keys in `configs/public_export.json`
first, then run `python tooling/release/update_public_ignore.py` before refreshing.
Use `git rm -- path/to/removed-file` for a previously tracked file; removing its
selection or ignore rule alone does not remove it from Git. Stage the intended
changes, including generated `.gitignore` and `PUBLIC_FILES.json`, and verify again.
The refresh command reads the selected paths in this public checkout, so the
author's original source mappings are not required. Unlisted files are not added.
Changed PDFs or approved binaries still require reviewed hashes in the selection.
Do not disable these checks or treat a matching hash as a license clearance.

Original code is MIT; study aggregates have the separate terms in `DATA_LICENSE`.
Third-party code retains its own notices. Cite the software using `CITATION.cff`;
do not invent a paper or dataset DOI.
