# What Do Neural Networks Learn from Distributed Graph Coloring Algorithms?

Code, data, and supplementary material for the paper by Gerardo Dos Ramos,
Pedro Montealegre, and Martín Ríos-Wilson.

We train graph neural network policies to replace the local decision rules of
seven distributed coloring algorithms (Luby, Johansson, ColorTrials,
Jones–Plassmann, Barenboim–Elkin, Gebremedhin–Manne, and Greedy), and we
compare whether a policy completes the coloring (functional success) with
whether it reproduces the rule of its teacher (rule fidelity).

- **Supplementary material:** [`supplementary/supplementary.pdf`](supplementary/supplementary.pdf)
  (source in the same folder). Its Appendix D is the short version of this file.
- **Where each number comes from:** [`docs/PAPER_NUMBERS.md`](docs/PAPER_NUMBERS.md).

## Quick check (no downloads, about one second)

The summaries that contain the numbers of the paper are versioned in
`results/`. A read-only script recomputes 110 of those numbers and compares
them with the printed values:

```bash
python scripts/check_paper_numbers.py
```

It needs only Python 3.11 or later and the standard library. It trains
nothing, runs no policy, downloads nothing, and writes no file.

## Environment

The experiments ran on CPU with float32 and Python 3.12.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements/integrated-paper-tested.txt   # pinned versions used for the paper
pip install -e .
pytest tests
```

Use a CPU build of PyTorch 2.5.1 that fits your platform. Most drivers also
run as `PYTHONPATH=src python ...` without installing the package.

On a different CPU, float32 values that the runs record only as diagnostics,
such as the smallest logit margin (`min_margin`), can differ in the last
digits. Decisions, colorings, and outcomes are unaffected. On a fresh machine,
the 576 rows of `scripts/replay-degree-smoke.py` matched the stored rows in
every field except `min_margin`, which differed by at most 2e-6. That script
compares whole rows, so it passes only on the same CPU kernels.

## Large data

Checkpoints, datasets, and raw run records are too large for Git. They are
attached to the release
[`paper-data-v1`](https://github.com/mrioswilson/what-do-nns-learn-coloring/releases/tag/paper-data-v1)
and restored by one script, which checks every archive against a pinned
SHA-256 and every restored file against its manifest. It never overwrites a
file: identical files are kept, and a file with different content is reported
and left as it is.

```bash
python scripts/fetch_data.py all     # or one stage at a time, as below
```

| Stage | Archive | Size | Restores |
|---|---|---:|---|
| `records` | `paper-records.tar.gz` | 277 MiB | 2,946 raw records and large result files (listed in `results/RECORDS.json`), plus the policies and banks of the prospective study and the weights used in Section 6.3 (into `data/`) |
| `first-series` | `sample-complexity-native-v1-runtime.tar.gz` | 1.07 GiB | first-series checkpoints, datasets, and optimizer states (`data/sample-complexity-v1/`) |
| `second-series` | `multiteacher-counterfactual-runtime.tar.gz` | 377 MiB | second-series checkpoints, datasets, and raw runs (`results/multiteacher-counterfactual/`) |
| `studies` | `pedrorev-cf.tar.gz`, `pedrorev-cf-followup.tar.gz`, `confirmatory-rows.tar.gz` | 257 MiB | label-budget study, its follow-up, and the 810,000 extrapolation rows; then run `python scripts/integrated-release-restore.py` |
| `index` | none | | writes the index of restored checkpoints used by the replay scripts |

After `first-series` and `second-series`, `python -m dcl.degree.inventory`
materializes the checkpoints of the extrapolation study under their hashes.

Some original drivers still name the download location of an earlier,
private repository. They only use it when an archive is missing;
`fetch_data.py` places the archives where those drivers look, so they run
unchanged.

## Reproduction map

Each experiment has its own protocol in `docs/`, its configuration in
`configs/`, and its summaries in `results/`. The table lists the main
summary files and the scripts that produce them; `docs/PAPER_NUMBERS.md`
gives the file behind each individual number.

| Paper | Study | Summary files | Scripts |
|---|---|---|---|
| Sec. 3 (worked example) | training state of seed 94101 | `results/paper-revision-20261030/kw-example-witness.json`, `results/pedro-revision/kw-example.json` | `scripts/pedrorev-kw-example.py`; the training state has no preserved generating script |
| Sec. 4, 5.1, Tab. B.1 | first series (seeds 83101–83105) | `results/sample-complexity/` (`certification.json`, `frozen-candidates.json`, `final/`) | `python -m dcl.samplecomplexity.runner {design,train,validate,confirm}`, `scripts/replay-sample-complexity-cell.py`, `scripts/verify-sample-complexity.py` |
| Sec. 4, 5.1, 6.1 | second series (seeds 94101–94105) | `results/multiteacher-counterfactual/` | `python -m dcl.multicf.runner train ...`, `scripts/confirm-multicf.py`, `scripts/report-multicf.py` |
| Sec. 5.1 | selected policies, base domain | `results/final-closure/native-certifications.json` | `scripts/final-native-audit.py` |
| Supp. B.1 | optimizer control | `results/sample-complexity/optimization-confirmation/results.json` | `python -m dcl.samplecomplexity.optimization` |
| Sec. 5.2, Tab. 5, Supp. C.1, C.3 | extrapolation | `results/multiteacher-degree-generalization/`, `results/final-closure/generalization-cells.csv`, `results/final-closure/generalization-audit.json` | `python -m dcl.degree.run {pilot,confirmatory}`, `scripts/final-evidence-audit.py`, `scripts/replay-degree-smoke.py` |
| Supp. B.4 | input adapter | `results/multiteacher-degree-generalization/validation/` | `scripts/validate-degree-native.py` |
| Sec. 5.3, Fig. 4 | failures under extrapolation | `results/final-closure/failure-replay-audit.json`, `results/multiteacher-degree-generalization/failure-replays/`, `results/pedro-revision/failed-cell-classification.json`, `results/paper-revision-20261030/component-rescues.json`, `results/multiteacher-degree-generalization/palette-degree-mechanism.json` | `scripts/final-failure-replays.py`, `scripts/pedrorev-failed-cell-classification.py`, `scripts/probe-paper-rescues.py`, `scripts/isolate-gm-palette-failure.py` |
| Supp. A.4 | certifying COMMIT | `results/multiteacher-degree-generalization/commit-certificates/` | `scripts/certify-degree-commit.py` |
| Supp. C.2 | extrapolation and the way of training | `results/pedro-revision/transfer-experiment/summary.json` | `scripts/pedrorev-transfer-experiment.py`, `scripts/integrated-transfer-delivery.py` |
| Supp. C.4 | ColorTrials scale probe | `results/multiteacher-degree-generalization/ct-normalization-sensitivity.json`, `results/pedro-revision/ct-scale-probe.json` | `scripts/probe-ct-normalization.py`, `scripts/pedrorev-ct-scale-probe.py` |
| Sec. 6.1, Tab. 6, Fig. 5, Supp. C.5–C.6 | BE comparison | `results/final-closure/counterfactual-audit.json`, `results/final-closure/review-ml-be-strata.json`, `results/paper-revision-20261030/be-reanalysis.json`, `results/pedro-revision/existing-cf/existing-cf-reanalysis.json` | `scripts/final-counterfactual-audit.py`, `scripts/reanalyse-paper-be.py`, `scripts/pedrorev-existing-cf-analysis.py`; the stratified counts have no preserved generating script |
| Sec. 6.2, Tab. 7, Supp. B.3, C.7 | prospective study (seeds 105001–105010) | `results/paper-revision-20261030/prospective-summary.json`, `continuation-audit.json`, `be-failure-diagnostics.json` | `python -m dcl.paperrevision.experiment --stage {train,test} --runtime DIR`, `scripts/summarize-paper-revision.py`, `scripts/audit-revision-continuations.py`, `scripts/probe-revision-be-failures.py`, `scripts/replay-revision-test.py` |
| Sec. 6.3, Fig. 6 | component replacement | `results/integrated-paper-20261031/functional-summary.json` | `scripts/integrated-functional-diagnostic.py`, `scripts/integrated-observe-redundant-writes.py`, `scripts/replay-coauthor-integration.py functional --destination DIR` |
| Supp. C.8 | label-budget study and follow-up (seeds 95101–95105) | `results/pedro-revision/cf-experiment/`, `results/pedro-revision/cf-followup/` | `scripts/pedrorev-cf-experiment.py`, `scripts/pedrorev-cf-analysis.py`, `scripts/pedrorev-cf-followup.py`, `scripts/pedrorev-cf-followup-analysis.py`, `scripts/replay-release-artifacts.py` |

Per-seed audits, confusion counts by stratum, failure inventories, outcomes
per component, label-generation costs, and provenance records that the
paper does not report are stored next to these summaries.

The probe of proposal diversity for Johansson (Section 5.3) is recorded only
as counts, inside its failure replay; its raw draws were not kept.

## Names in the code

The code and the protocols predate the final wording of the paper. The main
correspondences are:

| Paper | Code and protocols |
|---|---|
| first series | `sample-complexity` |
| second series | `multiteacher-counterfactual`, `multicf` |
| prospective study | `paper-revision-20261030` |
| label-budget study, follow-up | `pedrorev-cf`, `pedrorev-cf-followup` |
| component replacement | integrated functional diagnostic (`integrated-paper-20261031`) |
| extrapolation | degree generalization, transfer |
| variant (passive, matched, counterfactual) | arm, method |
| baseline variant of the prospective study | `native` arm |
| counterfactual input, query | continuation, continuation query |
| BE, GM | `BE_BASE_D3`, `SPECULATIVE_GM` |
| E1 | `normalized` architecture |

## Repository layout

`src/dcl/` is kept whole, although some of its modules belong to earlier
studies that the paper does not use. The replay drivers check the SHA-256 of
every source file recorded when each study was frozen, and refuse to run if
one is missing or changed.

```
src/dcl/        teachers, reference rules, models, training and evaluation drivers
scripts/        analysis, replay, verification, and download scripts
configs/        configurations of the training studies
docs/           protocols of each study and the map of the paper's numbers
results/        summaries, audits, manifests, and checkpoint hashes
supplementary/  supplementary material (PDF and LaTeX source)
tests/          unit tests of the code used in the paper
```

## License

MIT; see [`LICENSE`](LICENSE).
