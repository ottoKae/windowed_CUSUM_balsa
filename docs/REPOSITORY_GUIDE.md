# Repository layout and script relationships

This repository contains a numerical package, runnable entry points, paper
experiments and local research evidence. The public snapshot is selected by
`configs/public_export.json`; a directory's presence in the author workspace
does not mean it belongs in GitHub.

## Where files belong

| Directory | Responsibility |
|---|---|
| `src/windowed_cusum/` | Installed numerical code, grouped into detector, stand, evaluation and benchmarks |
| `scripts/` | Current user entry point and retained comparator/replay drivers |
| `scripts/experiments/` | Supplied-table evaluation, published-result checks and experiment index |
| `scripts/figures/`, `analysis/workflows/` | Figure builders and the helpers required by the seven approved figures |
| `tooling/diagnostics/` | Dated research implementations, including active detector/TDA adapters |
| `tooling/release/` | Export, verification and release preparation |
| `tooling/catalogs/` | Generators for figure/source provenance indexes |
| `tests/` | Public regression tests; the default pytest collection |
| `tests/research/` | Local author tests, run individually in their experiment environment; excluded by default |
| `configs/` | Maintained method, experiment and public-export settings |
| `docs/` | User, developer and reproduction guides |
| `results/summary/` | Reviewed aggregate tables included in the public snapshot |
| `data/demo/`, `data/schemas/` | Synthetic examples and input contracts |
| `dataset/` | Data-release guides and reproducibility notes |
| `manuscript_JAG/`, `provenance/` | Paper sources, approved figures and their provenance |
| `runs/`, `data/local/`, `archive/` | Local outputs, private inputs and retained historical evidence |
| `deliverables/`, `.qa/`, `presentations/` | Local delivery/review material; assess contents before cleanup |
| `.test-tmp/<run-id>/` | Disposable output from one test run |
| `dist/` | Local release candidates and the isolated publication checkout |

Keep new reusable numerical logic in the package and new public commands in
`scripts/`. A one-off experiment helper belongs in its existing dated tooling
directory. Do not add another top-level folder for a single helper.

Some local data directories are links into shared stores. Moving or deleting
their targets is a separate data-maintenance operation.

## Current execution chain

```mermaid
flowchart TD
    A[run_current_pipeline.py] --> B[detector_engine.py: first-post W36]
    B --> C[windowed_cusum.detector numerical functions]
    A --> D[tda.py: aggregate_frames]
    D --> E[episode relations and assembly helpers]
    A --> F[windowed_cusum.stand.star_segmentation]
    A --> G[Optional stp.py frozen replay]
    H[evaluate_reports.py] --> I[catalogue evaluation helpers]
    J[check_published_results.py] --> K[results/summary tables]
```

The exact paths and data contracts are in [ALGORITHM.md](ALGORITHM.md).
[The experiment index](../scripts/experiments/README.md) maps paper results to
the original implementations; [FIGURES.md](FIGURES.md) maps approved figures
to their builders and inputs. Different builder versions can be imported by
the final renderer, so an old-looking filename is not proof of dead code.

The active adapters remain at their dated paths because imports, tests and
frozen provenance bind to them. This organization does not introduce wrapper
modules or copy their numerical implementations into a second location.

## Test and ignore boundaries

Run `python -m pytest` or `python -m pytest tests` with the environment and
temporary-directory options in [tests/README.md](../tests/README.md).
`pyproject.toml` excludes `tests/research/` from normal recursion. Select an
individual research test file explicitly when its original inputs and
dependencies are available; unrelated historical experiments can import
conflicting module names such as `run` and `common`.

Frozen reports retain their original test paths. For a research test referenced
as `tests/test_name.py`, its current location is `tests/research/test_name.py`.
Current script references and test-root expressions were updated; historical
reports and their recorded results were preserved.

Do not delete a regression test merely because it needs private data or a
retired API. Keep its historical role separate from the supported public suite.
Disposable fixtures and unused test environments can be removed after checking
their exact paths, link boundaries and active use. Acceptance records and human
review evidence are not test debris.

The default-deny `.gitignore` is generated from `configs/public_export.json`.
Its final exclusions cover local archives, run outputs, private data, research
tests and Python caches. Update the selection and run
`python tooling/release/update_public_ignore.py`; do not hand-edit the generated
file. Ignore rules do not untrack existing Git files. Publication uses the
isolated checkout and explicit staging described in
[PUBLIC_RELEASE.md](PUBLIC_RELEASE.md), not the author's mixed historical index.
