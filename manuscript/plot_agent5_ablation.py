#!/usr/bin/env python3
"""Supplementary Fig. 2: Agent 5 (protein-target resolution) across five language models.

The upstream extraction is held fixed. Only the model that maps protein names to
UniProt entries changes. No model is rerun: the input is
data/agent5_ablation/agent5_resolver_targets.csv, which lists, for each model,
patent and extracted protein-target name, the number of extracted activity
records with that name and the UniProt entry names the model resolved it to.

Patents are scored against curated_data/manual_reference.csv as in Fig. 3f:
  - only reference patents present in the HARVEST release are scored (--harvest);
  - a patent whose reference rows have no UniProt target has undefined recall; its
    precision is 0 if the model assigned any target, and undefined if it assigned
    none (assigning no target is not penalised).

Scoring (UniProt entry-name sets, per patent):
  recall    = reference rows whose target set intersects the union of the targets
              the model assigned in that patent / reference rows with a target
              (undefined when the patent has no reference row with a target)
  precision = target-resolved extracted records whose target set intersects the
              patent's reference target set / target-resolved extracted records
              (undefined, and left out of the mean, when no record is resolved)
Bars are unweighted means over patents. 95% CI: 5,000 bootstrap resamples of
patents (numpy RandomState(1), drawn in model order, recall before precision).

Run from the repository root:
    python manuscript/plot_agent5_ablation.py --output manuscript/figs/SuppFig2.pdf

The input table was built from the full ablation package (fixed extraction plus
saved resolver outputs) with
    python manuscript/plot_agent5_ablation.py --build-from <package dir>
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from plot_fidelity import set_style, grouped, C_R, C_P  # noqa: E402  (same look as Fig. 3f)

TARGETS = "data/agent5_ablation/agent5_resolver_targets.csv"
REFERENCE = "curated_data/manual_reference.csv"
HARVEST = "data/HARVEST_202608.parquet"

# (run directory in the ablation package, label, model identifier), in figure order.
# gpt-5 is the HARVEST default.
MODELS = [
    ("openai_gpt-5", "gpt-5", "openai/gpt-5"),
    ("openai_gpt-5-mini", "gpt-5-mini", "openai/gpt-5-mini"),
    ("google_gemini-2.5-flash", "gemini-2.5-flash", "google/gemini-2.5-flash"),
    ("qwen_qwen3-235b-a22b-2507", "qwen3-235b", "qwen/qwen3-235b-a22b-2507"),
    ("deepseek_deepseek-chat-v3.1", "deepseek-v3.1", "deepseek/deepseek-chat-v3.1"),
]
N_BOOT = 5000


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--targets", default=TARGETS, help="resolver targets per model, patent and name")
    ap.add_argument("--reference", default=REFERENCE, help="manual reference CSV (as in Fig. 3f)")
    ap.add_argument("--harvest", default=HARVEST,
                    help="HARVEST release; reference patents absent from it are not scored, as in Fig. 3f")
    ap.add_argument("--output", default="manuscript/figs/SuppFig2.pdf",
                    help="figure path; a .png at 600 dpi is written next to a .pdf")
    ap.add_argument("--build-from", metavar="DIR",
                    help="rebuild --targets from the full ablation package (raw_inputs/ inside), then exit")
    return ap.parse_args(argv)


def expand(v):
    return {x.strip().upper() for x in str(v or "").split(";") if x.strip() and x.strip().upper() != "NAN"}


def norm(s):
    return (s or "").strip().lower()


# ----------------------------------------------------------------------------- building the input table
def name_map(pdir):
    """Normalised protein or complex name -> UniProt entry names, from one saved resolver output."""
    by_name = {}
    sp = os.path.join(pdir, "single_proteins.json")
    if os.path.exists(sp):
        for x in json.load(open(sp)).get("proteins", []):
            if x.get("uniprot_id"):
                by_name.setdefault(norm(x.get("protein_name")), set()).add(x["uniprot_id"].upper())
    cp = os.path.join(pdir, "protein_complexes.json")
    if os.path.exists(cp):
        for c in json.load(open(cp)).get("complexes", []):
            mem = {m["uniprot_id"].upper() for m in (c.get("proteins") or []) if m.get("uniprot_id")}
            if mem:
                by_name.setdefault(norm(c.get("complex_name")), set()).update(mem)
    return by_name


def build_targets(package, out):
    """Collapse the fixed extraction and the saved resolver outputs into one small table."""
    extr = os.path.join(package, "raw_inputs", "extraction")
    names = {}
    for pid in sorted(os.listdir(extr)):
        rj = os.path.join(extr, pid, f"{pid}_resolved.json")
        if os.path.exists(rj):
            names[pid] = pd.Series([norm(r.get("protein_target_name")) for r in json.load(open(rj))]).value_counts()
    rows = []
    for run, label, mid in MODELS:
        for pid, counts in names.items():
            by_name = name_map(os.path.join(package, "raw_inputs", "resolver_outputs", run, pid))
            for name, n in sorted(counts.items()):
                rows.append(dict(model=label, model_id=mid, patent_number=pid, protein_target_name=name,
                                 n_records=int(n), uniprot_ids=";".join(sorted(by_name.get(name, ())))))
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {out}: {len(rows)} rows, {len(names)} patents, {len(MODELS)} models")


# ----------------------------------------------------------------------------- scoring
def load_reference(path):
    """Per patent: target sets of the rows that have one, the union of those, in_bindingdb."""
    rows, sets, inbdb = {}, {}, {}
    for r in csv.DictReader(open(path, encoding="utf-8")):
        pid = r["patent_number"]
        rows.setdefault(pid, [])
        sets.setdefault(pid, set())
        inbdb.setdefault(pid, r.get("in_bindingdb", ""))
        ids = expand(r.get("uniprot_id"))
        if ids:
            rows[pid].append(ids)
            sets[pid].update(ids)
    return rows, sets, inbdb


def release_patents(path, patents):
    """The subset of `patents` that has at least one record in the HARVEST release."""
    import pyarrow.parquet as pq
    t = pq.read_table(path, columns=["patent_number"], filters=[("patent_number", "in", sorted(patents))])
    return set(t.column("patent_number").to_pylist())


def score(targets, reference, patents):
    """One row per model x patent with recall, precision and their counts."""
    ref_rows, ref_sets, inbdb = load_reference(reference)
    tg = pd.read_csv(targets, keep_default_na=False)
    out = []
    for order, (_, label, mid) in enumerate(MODELS, 1):
        tm = tg[tg.model == label]
        for pid in sorted(patents):
            t = tm[tm.patent_number == pid]
            sets = [(expand(u), int(n)) for u, n in zip(t.uniprot_ids, t.n_records)]
            tgt = set().union(*(s for s, _ in sets)) if sets else set()
            gr = ref_rows[pid]
            rnum = sum(bool(ids & tgt) for ids in gr)
            n_total = sum(n for _, n in sets)
            n_res = sum(n for s, n in sets if s)
            pnum = sum(n for s, n in sets if s & ref_sets[pid])
            out.append(dict(model_order=order, model=label, model_id=mid, patent_number=pid,
                            in_bindingdb=inbdb[pid],
                            recall=rnum / len(gr) if gr else np.nan,
                            precision=pnum / n_res if n_res else np.nan,
                            recall_numerator=rnum, recall_denominator=len(gr),
                            precision_numerator=pnum, precision_denominator=n_res,
                            activity_records_total=n_total,
                            activity_records_unresolved=n_total - n_res))
    return pd.DataFrame(out)


def summarise(per):
    """Bar heights and bootstrap CIs."""
    rng = np.random.RandomState(1)
    rows = []
    for order, (_, label, mid) in enumerate(MODELS, 1):
        s = per[per.model == label]
        for metric in ("recall", "precision"):
            v = s[metric].dropna().to_numpy(dtype=float)
            boots = [v[rng.randint(0, len(v), len(v))].mean() for _ in range(N_BOOT)]
            rows.append(dict(model_order=order, model=label, model_id=mid, metric=metric.capitalize(),
                             mean=v.mean(), ci95_low=np.percentile(boots, 2.5),
                             ci95_high=np.percentile(boots, 97.5), n_patents=len(v)))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- figure
def plot(per, summ, output):
    set_style()
    labels = [m[1] for m in MODELS]

    def series(metric):
        s = summ[summ.metric == metric].set_index("model").loc[labels]
        return list(s["mean"]), [list(s["mean"] - s.ci95_low), list(s.ci95_high - s["mean"])]

    rm, re_ = series("Recall")
    pm, pe = series("Precision")
    pts_r = [[(per.loc[per.model == lab, "recall"], "o")] for lab in labels]
    pts_p = [[(per.loc[per.model == lab, "precision"], "o")] for lab in labels]

    fig, ax = plt.subplots(figsize=(9.0, 5.4))
    x = np.arange(len(labels))
    grouped(ax, x, [("Recall", rm, re_, C_R), ("Precision", pm, pe, C_P)], points=[pts_r, pts_p])
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=14)
    ax.set_ylim(0, 1.22)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("Protein target agreement with\nmanual reference (mean, 95% CI)", fontsize=16)
    ax.tick_params(axis="y", labelsize=14.5)
    ax.legend(loc="upper center", ncol=2, fontsize=13, frameon=True, framealpha=0.95, edgecolor="0.8")
    plt.tight_layout()

    base, _ = os.path.splitext(output)
    os.makedirs(os.path.dirname(base) or ".", exist_ok=True)
    fig.savefig(base + ".pdf", bbox_inches="tight")
    fig.savefig(base + ".png", dpi=600, bbox_inches="tight")
    plt.close(fig)
    print("wrote", base + ".pdf", "and", base + ".png")


def report(summ):
    w = summ.pivot(index="model", columns="metric", values=["mean", "ci95_low", "ci95_high", "n_patents"])
    for lab in [m[1] for m in MODELS]:
        r = w.loc[lab]
        print(f"  {lab:<17} recall {r[('mean', 'Recall')]:.3f} [{r[('ci95_low', 'Recall')]:.3f}, "
              f"{r[('ci95_high', 'Recall')]:.3f}] n={int(r[('n_patents', 'Recall')])}   "
              f"precision {r[('mean', 'Precision')]:.3f} [{r[('ci95_low', 'Precision')]:.3f}, "
              f"{r[('ci95_high', 'Precision')]:.3f}] n={int(r[('n_patents', 'Precision')])}")
    for metric in ("Recall", "Precision"):
        v = summ.loc[summ.metric == metric, "mean"]
        print(f"  {metric.lower()} spread across models: {100 * (v.max() - v.min()):.2f} points")


def main(argv=None):
    args = parse_args(argv)
    if args.build_from:
        build_targets(args.build_from, args.targets)
        return None, None
    print("scoring", args.targets, "against", args.reference)
    _, ref_sets, _ = load_reference(args.reference)
    in_release = release_patents(args.harvest, ref_sets)
    with_records = set(pd.read_csv(args.targets, usecols=["patent_number"]).patent_number)
    patents = in_release & with_records
    print(f"  {len(patents)} of {len(ref_sets)} reference patents scored; "
          f"not in the HARVEST release: {', '.join(sorted(set(ref_sets) - in_release)) or 'none'}; "
          f"not in the ablation extraction: {', '.join(sorted(in_release - with_records)) or 'none'}")
    no_target = sorted(p for p in patents if not ref_sets[p])
    print(f"  no UniProt target in the reference (recall undefined): {', '.join(no_target) or 'none'}")
    per = score(args.targets, args.reference, patents)
    summ = summarise(per)
    report(summ)
    plot(per, summ, args.output)
    return per, summ


if __name__ == "__main__":
    main()
