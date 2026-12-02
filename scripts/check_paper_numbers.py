#!/usr/bin/env python3
"""Recompute the main counts of the paper from the summary files in results/.

This script is read-only. It opens the JSON and CSV summaries that are
versioned in this repository, recomputes each number that the paper or its
supplementary material reports, and compares it with the printed value.
It trains nothing, runs no policy, downloads nothing, and writes no file.

    python scripts/check_paper_numbers.py              # run all checks
    python scripts/check_paper_numbers.py --markdown   # print the source map

Percentages are compared after rounding to the number of decimals printed
in the paper. The exit status is 0 only if every check passes.
"""
import argparse
import csv
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = "results/"

FIRST = range(83101, 83106)
SECOND = range(94101, 94106)
PROSPECTIVE = range(105001, 105011)
BUDGET = range(95101, 95106)
TEACHERS = ["LUBY", "JOHANSSON", "COLOR_TRIALS", "JP", "BE_BASE_D3", "SPECULATIVE_GM", "GREEDY"]
ARCHS = ["normalized", "deepsets", "transformer"]

CHECKS = []
_cache = {}


def load(rel):
    if rel not in _cache:
        path = ROOT / rel
        if rel.endswith(".csv"):
            with path.open(newline="") as handle:
                _cache[rel] = list(csv.DictReader(handle))
        else:
            _cache[rel] = json.loads(path.read_text())
    return _cache[rel]


def check(where, what, sources, got, expected):
    """Record one comparison. `got` and `expected` are compared as strings."""
    if isinstance(sources, str):
        sources = [sources]
    CHECKS.append(dict(where=where, what=what, sources=sources,
                       got=str(got), expected=str(expected), ok=str(got) == str(expected)))


def pct(x, decimals=1):
    return f"{100 * x:.{decimals}f}"


def n(x):
    return f"{x:,}"


def span(values, fmt=str):
    lo, hi = min(values), max(values)
    return fmt(lo) if lo == hi else f"{fmt(lo)}--{fmt(hi)}"


# ---------------------------------------------------------------------------
# Section 5.1 and Table B.1: base domain
# ---------------------------------------------------------------------------
def base_domain():
    src = R + "final-closure/native-certifications.json"
    cps = load(src)["checkpoints"]
    where = "Sec. 5.1"
    check(where, "selected policies", src, len(cps), 105)
    check(where, "teacher-architecture combinations", src,
          len({(c["teacher"], c["architecture"]) for c in cps}), 21)
    check(where, "policies that complete 1,000/1,000 runs", src,
          sum(c["executions"] == 1000 and c["successes"] == 1000 for c in cps), 105)
    check(where, "successful runs", src, n(sum(c["successes"] for c in cps)), "105,000")
    check(where, "Clopper-Pearson lower limit for 1,000/1,000", "(formula)",
          f"{0.025 ** (1 / 1000):.4f}", "0.9963")

    # Table B.1: series, labels, updates and parameters per combination.
    expected = {
        "LUBY": ("first", {"normalized": "999", "deepsets": "3000", "transformer": "999"}, 500),
        "JOHANSSON": ("first", "999", 500), "JP": ("first", "999", 500), "GREEDY": ("first", "999", 500),
        "COLOR_TRIALS": ("second", "70000", 4000), "BE_BASE_D3": ("second", "6776", 4000),
        "SPECULATIVE_GM": ("second", "6104--6120", 500),
    }
    params = {("first", "normalized"): 16035, ("first", "deepsets"): 17907, ("first", "transformer"): 16995,
              ("second", "normalized"): 19396, ("second", "deepsets"): 21268, ("second", "transformer"): 20356}
    rows = []
    for teacher in TEACHERS:
        series, labels, updates = expected[teacher]
        for arch in ARCHS:
            group = [c for c in cps if c["teacher"] == teacher and c["architecture"] == arch]
            seeds = sorted(c["seed"] for c in group)
            got_series = "first" if seeds == list(FIRST) else "second" if seeds == list(SECOND) else "?"
            want_labels = labels[arch] if isinstance(labels, dict) else labels
            # JP has a residual branch, so it has the parameter count of the second series.
            want_params = params[("second" if teacher == "JP" else series, arch)]
            got = (got_series, span([c["acquired_labels"] for c in group]),
                   span([c["updates"] for c in group]), span([c["parameters"] for c in group]),
                   sum(c["successes"] == 1000 for c in group))
            want = (series, want_labels, str(updates), str(want_params), 5)
            rows.append(got == want)
    check("Supp. Table B.1", "rows matching series, labels, updates, parameters, 5/5", src, sum(rows), 21)

    # Matched controls of the second series pass in all nine combinations.
    src2 = R + "multiteacher-degree-generalization/checkpoint-inventory.json"
    inv = load(src2)
    items = inv["checkpoints"] if isinstance(inv, dict) and "checkpoints" in inv else inv
    matched = [c for c in items if isinstance(c, dict) and c.get("method") == "matched"
               and "control" in c.get("cohort", "") and c.get("seed") in SECOND
               and c.get("teacher") in ("COLOR_TRIALS", "BE_BASE_D3", "SPECULATIVE_GM")]
    combos = {(c["teacher"], c["architecture"]) for c in matched}
    check(where, "second-series combinations with matched controls", src2, len(combos), 9)


# ---------------------------------------------------------------------------
# Section 5.2, Table 5 and Supplementary C.1-C.3: extrapolation
# ---------------------------------------------------------------------------
CONDITIONS = [("global-n64-d3-mixture1000", "90,000"), ("global-n64-d4-mixture1000", "90,000"),
              ("global-n64-d10-mixture1000", "89,972"), ("local-n64-d4-mixture1000", "89,819"),
              ("global-n256-d4-mixture1000", "90,000")]


def extrapolation():
    src = R + "final-closure/generalization-cells.csv"
    cells = [c for c in load(src) if c["stage"] == "confirmatory"]
    primary = [c for c in cells if c["primary"] == "True"]
    controls = [c for c in cells if c["primary"] != "True"]
    where = "Sec. 5.2"
    check(where, "primary policies", src, len({c["checkpoint"] for c in primary}), 90)
    check(where, "primary policy-condition cells", src, len(primary), 450)
    check(where, "extensible teachers in primary set", src, len({c["teacher"] for c in primary}), 6)
    for condition, value in CONDITIONS:
        got = sum(int(c["successes"]) for c in primary if c["condition"] == condition)
        check("Table 5", f"successes, {condition}", src, n(got), value)
    check("Table 5", "primary successes", src, n(sum(int(c["successes"]) for c in primary)), "449,791")
    failed = sorted((c["teacher"], c["architecture"], c["seed"], c["condition"], int(c["failures"]))
                    for c in primary if int(c["failures"]))
    check(where, "failed primary cells", src, failed,
          [("JOHANSSON", "transformer", "83101", "global-n64-d10-mixture1000", 28),
           ("SPECULATIVE_GM", "transformer", "94102", "local-n64-d4-mixture1000", 181)])
    d3 = [c for c in primary if "-d3-" in c["condition"]]
    check(where, "degree-three runs, all successful", src,
          n(sum(int(c["successes"]) for c in d3)), "90,000")
    combos = defaultdict(list)
    for c in primary:
        combos[c["teacher"], c["architecture"]].append(int(c["failures"]) == 0)
    check(where, "combinations passing every condition", src,
          f"{sum(all(v) for v in combos.values())} of {len(combos)}", "16 of 18")

    audit = R + "final-closure/generalization-audit.json"
    stage = load(audit)["stages"]["confirmatory"]
    check(where, "reference runs of the exact teachers", audit, n(stage["exact_reference_executions"]), "150,000")
    check(where, "distinct labeled graphs", audit, n(stage["unique_labeled_graphs"]), "4,000")
    check(where, "tape seeds", audit, n(stage["unique_tape_seeds"]), "20,000")
    check(where, "case-palette pairs", audit, n(stage["unique_case_palette_pairs"]), "25,000")
    ctrl = [c for c in controls if not c["condition"].startswith("global-n256")]
    check(where, "control successes (n=64 conditions)", src,
          f"{n(sum(int(c['successes']) for c in ctrl))} of {n(sum(int(c['executions']) for c in ctrl))}",
          "358,622 of 360,000")
    check(where, "control policies (60 matched/passive + 30 earlier ColorTrials)", src,
          len({c["checkpoint"] for c in ctrl}), 90)

    where = "Sec. 5.3 / Supp. C.1"
    check(where, "failed runs over primary and control sets", audit,
          f"{n(stage['failures'])} of {n(stage['executions'])}", "1,587 of 810,000")
    check(where, "failed cells", audit, f"{stage['failed_cells']} of {stage['checkpoint_conditions']}", "15 of 810")
    check(where, "collisions and cutoffs", audit,
          (stage["failure_collision"], stage["failure_cutoff"]), (1559, 28))
    check(where, "successful runs, primary and control sets", audit, n(stage["successes"]), "808,413")

    cls = R + "pedro-revision/failed-cell-classification.json"
    kinds = Counter()
    for cell in load(cls)["cells"]:
        kinds.update(cell["kinds"])
    check(where, "failures with a confirmed unsafe proposal", cls, n(kinds["safety"]), "1,378")
    check(where, "progress failures (no unsafe confirmation)", cls, kinds["progress"], 209)
    joh = next(c for c in load(cls)["cells"] if c["teacher"] == "JOHANSSON")
    check("Sec. 5.3", "Johansson failures: cutoffs, all on cliques", cls,
          (joh["failures"], joh["families"]), ({"cutoff": 28}, {"cliques": 28}))

    rep = R + "multiteacher-degree-generalization/failure-replays/JOHANSSON-transformer-historical-primary-passive-s83101/global-n64-d10-mixture1000.json"
    sampler = load(rep)["sampler"]
    check("Sec. 5.3", "probe: color 2 on every fresh draw, both vertices", rep,
          [s["counts"][2] == sum(s["counts"]) for s in sampler], [True, True])
    check("Sec. 5.3", "probe draws per vertex", rep, sorted({sum(s["counts"]) for s in sampler}), [8192])

    resc = R + "paper-revision-20261030/component-rescues.json"
    outcome = {(r["checkpoint"].split("-")[0], r["mode"]): r["success"] for r in load(resc)["rows"]}
    check("Fig. 4", "changing one proposal completes both runs", resc,
          (outcome["JOHANSSON", "candidate_once"], outcome["SPECULATIVE_GM", "candidate_once"]), (True, True))
    check("Fig. 4", "exact COMMIT leaves both failures", resc,
          (outcome["JOHANSSON", "exact_commit_once"], outcome["SPECULATIVE_GM", "exact_commit_once"]), (False, False))

    pal = R + "multiteacher-degree-generalization/palette-degree-mechanism.json"
    sel = [r for r in load(pal)["rows"] if r["checkpoint"] == "SPECULATIVE_GM-transformer-counterfactual-primary-counterfactual-s94102"]
    by_palette = {r["root_palette"]: r["predicted_color"] == r["exact_color"] for r in sel}
    check("Sec. 5.3", "GM/Transformer repair exact with 4 colors, missed with 2", pal,
          (by_palette.get(4), by_palette.get(2)), (True, False))

    pilot = load(audit)["stages"]
    check("Supp. C.3", "first pilot", audit, f"{n(pilot['pilot']['successes'])} of {n(pilot['pilot']['executions'])}", "3,526 of 3,570")
    check("Supp. C.3", "first pilot collisions and resource cutoffs", audit,
          (pilot["pilot"]["failure_collision"], pilot["pilot"]["failure_resource_cutoff"]), (2, 42))
    check("Supp. C.3", "second pilot", audit,
          f"{pilot['larger-size-pilot']['successes']} of {pilot['larger-size-pilot']['executions']}", "240 of 240")

    tr = R + "pedro-revision/transfer-experiment/summary.json"
    rows = load(tr)["rows"]
    check("Supp. C.2", "runs of the label-budget policies under extrapolation, all successful", tr,
          f"{n(sum(r['successes'] for r in rows))} of {n(sum(r['executions'] for r in rows))}", "240,000 of 240,000")


# ---------------------------------------------------------------------------
# Section 6.1, Table 6, Figure 5 and Supplementary C.5-C.6: BE comparison
# ---------------------------------------------------------------------------
def be_comparison():
    audit = R + "final-closure/counterfactual-audit.json"
    strata_src = R + "final-closure/review-ml-be-strata.json"
    types_src = R + "paper-revision-20261030/be-reanalysis.json"
    rows = load(audit)["rows"]
    strata = load(strata_src)["rows"]
    types = load(types_src)["rows"]
    where = "Sec. 6.1"

    def get(method, group="all", seed=None):
        return [r for r in strata if r["method"] == method and r["group"] == group
                and (seed is None or r["seed"] == seed)]

    check(where, "queries per seed", audit, sorted({r["total"] for r in rows}), [99840])
    check(where, "native actions of permitted roots, all correct", audit,
          sorted({(r["native_action_correct"], r["native_action_total"]) for r in rows}), [(28800, 28800)])
    labels = {r["method"]: r["labels"] for r in rows}
    check(where, "labels passive / matched / CF", audit,
          (labels["passive"], labels["matched"], labels["counterfactual"]), (3000, 3000, 6776))
    check(where, "added counterfactual labels", audit, n(labels["counterfactual"] - labels["matched"]), "3,776")

    table = {"passive": ("22.6", "9.2--42.3", "60.1", "50.8"),
             "matched": ("9.3", "9.1--9.4", "53.3", "46.3"),
             "counterfactual": (">99.9", "99.98--100", ">99.9", "99.5"),
             "always_reject": ("97.0", "96.9--97.2", "50.0", "82.3"),
             "eligibility_only": ("98.6", "98.5--98.6", "99.3", "79.0")}
    for method, (acc, rng, ba, eq) in table.items():
        rr = get(method)
        accs = [r["accuracy"] for r in rr]
        mean_acc = statistics.mean(accs)
        mean_ba = statistics.mean(r["balanced_accuracy"] for r in rr)
        eqt = statistics.mean(r["equal_type_accuracy"] for r in types if r["method"] == method and r["group"] == "all")
        dec = 2 if method == "counterfactual" else 1
        lo, hi = pct(min(accs), dec), pct(max(accs), dec)
        lo, hi = (lo.rstrip("0").rstrip(".") if lo.endswith(".00") else lo), (hi[:-3] if hi.endswith(".00") else hi)
        got = (">99.9" if mean_acc > 0.999 else pct(mean_acc), f"{lo}--{hi}",
               ">99.9" if mean_ba > 0.999 else pct(mean_ba), pct(eqt))
        check("Table 6", f"{method}: occurrence acc., range, BA, equal-type acc.", [strata_src, types_src], got, (acc, rng, ba, eq))
    check("Table 6", "distinct sufficient types per seed", types_src,
          span([r["distinct_types"] for r in types if r["group"] == "all" and r["method"] == "counterfactual"]), "115--132")

    allq = get("counterfactual")
    check(where, "share of positive queries (about 3%)", strata_src,
          pct(sum(r["positive_truth"] for r in allq) / sum(r["total"] for r in allq), 0), "3")
    trained = [r for m in ("passive", "matched", "counterfactual") for r in get(m)]
    check(where, "false negatives of any variant", strata_src, sum(r["false_negative"] for r in trained), 0)
    cf_err = sum(r["false_positive"] for r in get("counterfactual"))
    cf_silent = sum(r["false_positive"] for r in get("counterfactual", "eligible_silent"))
    check(where, "CF errors, all at eligible silent roots", strata_src, (cf_err, cf_silent), (34, 34))
    act = get("passive", "eligible_active") + get("matched", "eligible_active")
    check(where, "eligible participating queries per seed", strata_src,
          span([r["total"] for r in get("counterfactual", "eligible_active")], n), "4,150--4,598")
    check(where, "passive/matched accept every option there (BA 50%)", strata_src,
          sorted({r["balanced_accuracy"] for r in act}), [0.5])
    check(where, "passive/matched accuracy there", strata_src,
          pct(statistics.mean(r["accuracy"] for r in act)), "67.8")
    check(where, "CF correct on every eligible participating query", strata_src,
          sum(r["false_positive"] + r["false_negative"] for r in get("counterfactual", "eligible_active")), 0)

    seen = [r["overlap"]["sufficient_commit_input_types_in_training"] / r["overlap"]["queries"] for r in rows]
    check(where, "test queries with a type seen in training", audit, f"{pct(min(seen))}--{pct(max(seen))}", "99.3--99.5")
    check(where, "queries with unseen types per seed", audit,
          span([r["unseen_commit_type_total"] for r in rows]), "459--722")
    unseen = {m: [r["balanced_accuracy"] for r in get(m, "unseen_types_all")] for m in ("counterfactual", "matched")}
    check(where, "BA on unseen types, CF vs matched", strata_src,
          (pct(statistics.mean(unseen["counterfactual"])), pct(statistics.mean(unseen["matched"]))), ("99.1", "66.5"))
    ahead = all(get("counterfactual", "unseen_types_all", s)[0]["balanced_accuracy"] >
                get("matched", "unseen_types_all", s)[0]["balanced_accuracy"] for s in SECOND)
    check(where, "CF ahead of matched on unseen types in every seed", strata_src, ahead, True)

    fid = R + "pedro-revision/existing-cf/existing-cf-reanalysis.json"
    summary = load(fid)["summary"]
    gm = [pct(summary["SPECULATIVE_GM"][m]["mean_accuracy"]) for m in ("passive", "matched", "counterfactual")]
    ct = [pct(summary["COLOR_TRIALS"][m]["mean_accuracy"]) for m in ("passive", "matched", "counterfactual")]
    check(where, "GM/E1 CF accuracy passive, matched, CF", fid, gm, ["75.4", "75.4", "100.0"])
    check(where, "ColorTrials/E1 CF accuracy passive, matched, CF", fid, ct, ["96.7", "97.2", "99.7"])


# ---------------------------------------------------------------------------
# Section 6.2, Table 7 and Supplementary B.3, C.7: prospective study
# ---------------------------------------------------------------------------
def prospective():
    src = R + "paper-revision-20261030/prospective-summary.json"
    data = load(src)
    s = {r["teacher"]: r for r in data["summary"]}
    where = "Table 7"
    seeds = {(r["teacher"], r["seed"]) for r in data["rows"]}
    check("Sec. 6.2", "trained policies (2 teachers x 10 seeds x 2 variants)", src,
          len({(r["teacher"], r["seed"], r["arm"]) for r in data["rows"]}), 40)
    check("Sec. 6.2", "paired seeds", src, sorted({sd for _, sd in seeds}), list(PROSPECTIVE))
    for teacher, name, values in (("BE_BASE_D3", "BE", ("84.64", "90.41", "+5.77", "-13.73", "+25.26", "9,204", "7,405")),
                                  ("SPECULATIVE_GM", "GM", ("50.00", "100.00", "+50.00", "+50.00", "+50.00", "10,000", "10,000"))):
        r = s[teacher]
        lo, hi = r["paired_seed_bootstrap_95"]
        got = (pct(r["native_mean_ba"], 2), pct(r["cf_mean_ba"], 2), f"{100 * r['mean_paired_ba_difference']:+.2f}",
               f"{100 * lo:+.2f}", f"{100 * hi:+.2f}", n(r["native_successes"]), n(r["cf_successes"]))
        check(where, f"{name}: BA baseline, BA CF, difference, interval, successes", src, got, values)
    gm, be = s["SPECULATIVE_GM"], s["BE_BASE_D3"]
    check("Sec. 6.2", "GM equal-type accuracy baseline -> CF", src,
          (pct(gm["native_mean_equal_type_accuracy"]), pct(gm["cf_mean_equal_type_accuracy"], 0)), ("35.4", "100"))
    check("Sec. 6.2", "GM mean steps, both variants", src,
          (f"{gm['native_mean_steps']:.2f}", f"{gm['cf_mean_steps']:.2f}"), ("26.01", "26.01"))
    check("Sec. 6.2", "BE equal-type accuracy baseline -> CF", src,
          (pct(be["native_mean_equal_type_accuracy"]), pct(be["cf_mean_equal_type_accuracy"])), ("51.7", "86.9"))
    rows = {(r["teacher"], r["seed"], r["arm"]): r for r in data["rows"]}
    gains = [100 * (rows["BE_BASE_D3", sd, "cf"]["equal_type_accuracy"] - rows["BE_BASE_D3", sd, "native"]["equal_type_accuracy"])
             for sd in PROSPECTIVE]
    check("Sec. 6.2", "BE equal-type gain in every seed, range in points", src,
          (all(g > 0 for g in gains), f"{min(gains):.0f}--{max(gains):.0f}"), (True, "15--55"))
    near50 = lambda arm: sum(abs(rows["BE_BASE_D3", sd, arm]["balanced_accuracy"] - 0.5) < 0.03 for sd in PROSPECTIVE)
    check("Sec. 6.2", "BE seeds near 50% BA: baseline, CF", src, (near50("native"), near50("cf")), (3, 2))

    audit = R + "paper-revision-20261030/continuation-audit.json"
    a = load(audit)["summary"]
    b, g = a["BE_BASE_D3"], a["SPECULATIVE_GM"]
    check("Sec. 6.2 / Table C.7", "programmed rule on BE: BA, equal-type", audit,
          (pct(b["gate_mean_ba"], 2), pct(b["gate_mean_equal_type_accuracy"], 2)), ("99.71", "81.27"))
    check("Table C.7", "programmed rule on GM: BA, equal-type", audit,
          (pct(g["gate_mean_ba"], 2), pct(g["gate_mean_equal_type_accuracy"], 2)), ("53.03", "62.34"))
    check("Sec. 6.2", "mass of the dominant BE type (about 95%)", audit,
          [pct(x, 0) for x in b["dominant_type_mass_range"]], ["95", "96"])
    ea = b["strata_confusion_sums"]["eligible_active"]
    check("Sec. 6.2", "BE free / occupied options; baseline accepts all", audit,
          (ea["native"]["tp"] + ea["native"]["fn"], ea["native"]["fp"], ea["native"]["tn"]), (995, 228, 0))
    check("Sec. 6.2", "BE CF rejects all occupied, accepts free", audit,
          (ea["cf"]["tn"], ea["cf"]["fp"], ea["cf"]["tp"]), (228, 0, 814))
    check("Supp. C.7", "distinct test types per seed, BE and GM", audit,
          (span(b["test_type_range"]), span(g["test_type_range"])), ("17--23", "82--92"))
    check("Sec. 6.2", "CF logical overlap, BE (>99%) and GM", audit,
          (min(b["cf_logical_occurrence_overlap_range"]) > 0.99, g["cf_logical_occurrence_overlap_range"]), (True, [1.0, 1.0]))
    lo = defaultdict(list)
    for r in load(audit)["rows"]:
        lo[r["teacher"]].append(r["logical_test_occurrence_overlap"]["native"])
    check("Sec. 6.2", "baseline logical overlap, BE and GM (%)", audit,
          (f"{100 * min(lo['BE_BASE_D3']):.0f}--{100 * max(lo['BE_BASE_D3']):.0f}",
           f"{100 * min(lo['SPECULATIVE_GM']):.0f}--{100 * max(lo['SPECULATIVE_GM']):.0f}"), ("2--3", "38--40"))
    check("Sec. 6.2 / Supp. C.7", "GM baseline COMMIT labels: positive range, negatives", audit,
          (span(g["native_training_labels"]["positive"], n), g["native_training_labels"]["negative"]),
          ("4,344--4,354", [0, 0]))


# ---------------------------------------------------------------------------
# Section 6.3, Figure 6 and Supplementary C.7: component replacement
# ---------------------------------------------------------------------------
def components():
    src = R + "paper-revision-20261030/prospective-summary.json"
    rows = {(r["teacher"], r["seed"], r["arm"]): r for r in load(src)["rows"]}
    be = next(r for r in load(src)["summary"] if r["teacher"] == "BE_BASE_D3")
    where = "Sec. 6.3"
    check(where, "CF successes in seeds 105001 and 105008", src,
          (rows["BE_BASE_D3", 105001, "cf"]["successes"], rows["BE_BASE_D3", 105008, "cf"]["successes"]), (100, 101))
    check(where, "seed 105010 successes, both variants", src,
          (rows["BE_BASE_D3", 105010, "native"]["successes"], rows["BE_BASE_D3", 105010, "cf"]["successes"]), (204, 204))
    check(where, "mean steps CF vs baseline", src,
          (f"{be['cf_mean_steps']:.2f}", f"{be['native_mean_steps']:.2f}"), ("13.43", "14.53"))

    fs = R + "integrated-paper-20261031/functional-summary.json"
    data = load(fs)
    f = {(r["seed"], r["arm"], r["mode"]): r for r in data["rows"]}
    check(where, "replayed runs", fs, n(data["executions"]), "30,000")
    check(where, "unchanged replays reproduce the original runs", fs,
          all(r["same_terminal_rows_as_original"] for r in data["rows"] if r["mode"] == "baseline"), True)
    check(where, "cases newly failing under a replacement", fs, sum(r["newly_failed"] for r in data["rows"]), 0)
    check(where, "technical errors", fs, sum(r["technical_errors"] for r in data["rows"]), 0)
    fig = {seed: [f[seed, "cf", m]["successes"] for m in ("baseline", "commit", "participation", "candidate", "kw_all")]
           for seed in (105001, 105008, 105010)}
    check("Fig. 6", "CF successes: learned, +COMMIT, +PARTICIPATE, +CANDIDATE, all exact", fs, fig,
          {105001: [100, 1000, 100, 100, 1000], 105008: [101, 1000, 101, 101, 1000], 105010: [204, 204, 1000, 204, 1000]})
    check(where, "all-exact KW: six policies complete all runs", fs,
          sorted({f[sd, arm, "kw_all"]["successes"] for sd in (105001, 105008, 105010) for arm in ("native", "cf")}), [1000])
    failures = sum(1000 - f[sd, "cf", "baseline"]["successes"] for sd in (105001, 105008, 105010))
    commit = sum(f[sd, "cf", "commit"]["successes"] - f[sd, "cf", "baseline"]["successes"] for sd in (105001, 105008, 105010))
    part = sum(f[sd, "cf", "participation"]["successes"] - f[sd, "cf", "baseline"]["successes"] for sd in (105001, 105008, 105010))
    check(where, "CF failures; recovered by COMMIT alone; by participation alone", fs,
          (n(failures), n(commit), part), ("2,595", "1,799", 796))
    check(where, "baseline failures all from seed 105010", src,
          [1000 - rows["BE_BASE_D3", sd, "native"]["successes"] for sd in PROSPECTIVE].count(0), 9)
    diag = {sd: f[sd, "cf", "baseline"]["diagnostics"]["counts"] for sd in (105001, 105008)}
    check(where, "missed valid writes, all at the eligibility boundary", fs,
          [(d["learned_missed_valid_writes"], d["missed_valid_writes_at_boundary"]) for d in diag.values()],
          [(1312, 1312), (1322, 1322)])
    check(where, "missed writes with participating neighbors", fs,
          [d["missed_valid_writes_with_active_neighbor"] for d in diag.values()], [358, 406])

    bf = R + "paper-revision-20261030/be-failure-diagnostics.json"
    d = {(r["seed"], r["arm"]): r for r in load(bf)["rows"] if r["teacher"] == "BE_BASE_D3"}
    check(where, "COMMIT BA on its own CF labels, seeds 105001 / 105008", bf,
          (pct(d[105001, "cf"]["auxiliary_train"]["ba"]), pct(d[105008, "cf"]["auxiliary_train"]["ba"])), ("99.5", "100.0"))
    check(where, "COMMIT BA on held-out types (about 52%)", bf,
          (pct(d[105001, "cf"]["final"]["ba"], 0), pct(d[105008, "cf"]["final"]["ba"], 0)), ("53", "52"))
    check("Sec. 6.3 / Supp. C.7", "wrong rejections on test queries (98 + 83)", bf,
          (d[105001, "cf"]["final"]["fn"], d[105008, "cf"]["final"]["fn"]), (98, 83))
    check("Supp. C.7", "seed 105010 COMMIT BA, baseline and CF", bf,
          (pct(d[105010, "native"]["final"]["ba"], 2), pct(d[105010, "cf"]["final"]["ba"], 2)), ("99.45", "99.95"))
    p = d[105010, "native"]["final"]["first_stage"]["participation"]
    check("Supp. C.7", "seed 105010: eligible test roots without participation", bf,
          f"{p['fn']} of {p['tp'] + p['fn']}", "13 of 118")


# ---------------------------------------------------------------------------
# Supplementary B.1 and C.8: optimizer control, label budgets, follow-up
# ---------------------------------------------------------------------------
def supplementary_studies():
    src = R + "sample-complexity/optimization-confirmation/results.json"
    arms = {(a["teacher"], a["updates"]): a for a in load(src)["arms"]}
    be500 = [o["both_success"] + o["only_500_success"] for o in arms["BE_BASE_D3", 1500]["paired_seed_outcomes"]]
    be1500 = [o["both_success"] + o["only_1500_success"] for o in arms["BE_BASE_D3", 1500]["paired_seed_outcomes"]]
    check("Supp. B.1", "BE successes per seed at 500 updates", src, be500, [72, 90, 84, 92, 42])
    check("Supp. B.1", "BE successes per seed at 1,500 updates", src, be1500, [1000] * 5)
    check("Supp. B.1", "Luby and JP pass at both update counts", src,
          [arms[t, u]["status"] for t in ("LUBY", "JP") for u in (500, 1500)], ["PASS"] * 4)

    an = R + "pedro-revision/cf-experiment/analysis.json"
    per = load(an)["per_seed_summary"]
    table = {"BE_BASE_D3": ("53.25--53.30", "93.81--100"), "SPECULATIVE_GM": ("50", "100"),
             "COLOR_TRIALS": ("99.34--99.39", "100")}

    def rng(values):
        lo, hi = 100 * min(values), 100 * max(values)
        fmt = lambda x: f"{x:.0f}" if abs(x - round(x)) < 1e-9 else f"{x:.2f}"
        return fmt(lo) if fmt(lo) == fmt(hi) else f"{fmt(lo)}--{fmt(hi)}"

    for teacher, (matched, cf) in table.items():
        std = per[teacher]["standard"]
        check("Table C.8", f"{teacher}: BA range matched-high, CF-high", an,
              (rng(std["matched-high"]["balanced_accuracy"]), rng(std["cf-high"]["balanced_accuracy"])), (matched, cf))
    succ = {}
    files = []
    for teacher in ("be_base_d3", "speculative_gm", "color_trials"):
        for arm in ("matched-high", "cf-high"):
            total = 0
            for seed in BUDGET:
                path = f"{R}pedro-revision/cf-experiment/functional/{teacher}/s{seed}-{arm}.json"
                files.append(path)
                total += load(path)["successes"]
            succ[teacher, arm] = total
    check("Table C.8", "successes /5,000: BE, GM, ColorTrials (matched-high, CF-high)",
          R + "pedro-revision/cf-experiment/functional/",
          [n(succ[t, a]) for t in ("be_base_d3", "speculative_gm", "color_trials") for a in ("matched-high", "cf-high")],
          ["5,000", "4,298", "5,000", "5,000", "5,000", "5,000"])
    be_files = [p for p in (ROOT / R / "pedro-revision/cf-experiment/functional/be_base_d3").glob("s*.json")]
    passes = sum(json.loads(p.read_text())["successes"] == 1000 for p in be_files)
    check("Supp. C.8", "BE checkpoints that pass, eight variants", R + "pedro-revision/cf-experiment/functional/be_base_d3/",
          f"{passes} of {len(be_files)}", "32 of 40")

    fu = R + "pedro-revision/cf-followup/functional/"
    neigh = [load(f"{fu}s{seed}-cf-neighbor.json")["successes"] for seed in BUDGET]
    check("Supp. C.8", "follow-up with changed neighbor messages: successes", fu, n(sum(neigh)), "5,000")
    check("Supp. C.8", "seed 95105: original CF-high vs changed neighbors", fu,
          (load(f"{fu}s95105-cf-high.json")["successes"], load(f"{fu}s95105-cf-neighbor.json")["successes"]), (301, 1000))


SECTIONS = [base_domain, extrapolation, be_comparison, prospective, components, supplementary_studies]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--markdown", action="store_true", help="print the map from results to source files")
    args = parser.parse_args()
    errors = []
    for section in SECTIONS:
        try:
            section()
        except FileNotFoundError as exc:
            errors.append(f"{section.__name__}: missing file {exc.filename}")
        except Exception as exc:  # report and continue with the other sections
            errors.append(f"{section.__name__}: {type(exc).__name__}: {exc}")
    if args.markdown:
        print("| Where | Result | Source |\n|---|---|---|")
        for c in CHECKS:
            print(f"| {c['where']} | {c['what']} | " + "<br>".join(f"`{s}`" for s in c["sources"]) + " |")
        return 0
    failed = [c for c in CHECKS if not c["ok"]]
    width = max(len(c["where"]) for c in CHECKS)
    for c in CHECKS:
        mark = "ok  " if c["ok"] else "FAIL"
        line = f"{mark} {c['where']:<{width}}  {c['what']}: {c['got']}"
        if not c["ok"]:
            line += f"   (paper: {c['expected']})"
        print(line)
    for e in errors:
        print("ERROR", e)
    print(f"\n{len(CHECKS) - len(failed)} of {len(CHECKS)} checks agree with the paper"
          + (f"; {len(errors)} section(s) could not run" if errors else ""))
    return 0 if not failed and not errors else 1


if __name__ == "__main__":
    sys.exit(main())
