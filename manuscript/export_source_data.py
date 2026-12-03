#!/usr/bin/env python3
"""Export Nature-style Source Data (one .xlsx per figure, one sheet per panel).

The plotting scripts are run unchanged. Every matplotlib call that draws data
(plot / bar / barh / hist / pie) is recorded, so each sheet holds exactly the
values drawn in the published panel. Figures are saved to a scratch directory,
so nothing in manuscript/ is overwritten.

Run from the repository root:
    python manuscript/export_source_data.py --figure 1 --out-dir <dir> --scratch <dir>
    python manuscript/export_source_data.py --figure 2 ...
    python manuscript/export_source_data.py --figure 3 ...   # also writes Supplementary_Data_1.xlsx
    python manuscript/export_source_data.py --figure S2 ...  # Supplementary_Data_2.xlsx
"""
import argparse
import os
import re
import sys
from collections import defaultdict

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# ----------------------------------------------------------------------------- call recorder
LOG = defaultdict(list)       # id(ax) -> [(method, args, kwargs, result)]
SNAPSHOTS = []                # one entry per saved figure: list of axes dicts
_depth = [0]


def _wrap(name):
    orig = getattr(Axes, name)

    def wrapper(self, *a, **k):
        _depth[0] += 1
        try:
            r = orig(self, *a, **k)
        finally:
            _depth[0] -= 1
        if _depth[0] == 0:          # outermost call only (hist -> bar, bar -> errorbar ...)
            LOG[id(self)].append((name, a, k, r))
        return r
    setattr(Axes, name, wrapper)


for _n in ("plot", "bar", "barh", "hist", "pie"):
    _wrap(_n)

_orig_savefig = Figure.savefig
_seen = set()


def _savefig(self, *a, **k):
    if id(self) not in _seen:
        _seen.add(id(self))
        axes = []
        for ax in self.axes:
            letter = next((t.get_text().strip("()") for t in ax.texts
                           if re.fullmatch(r"\([a-f]\)", t.get_text().strip())), None)
            leg = ax.get_legend()
            axes.append(dict(
                letter=letter, title=ax.get_title(), entries=list(LOG[id(ax)]),
                legend=[t.get_text() for t in leg.get_texts()] if leg else [],
                xticks=[t.get_text() for t in ax.get_xticklabels()],
                xlabel=ax.get_xlabel(), ylabel=ax.get_ylabel()))
        SNAPSHOTS.append(axes)
    return _orig_savefig(self, *a, **k)


Figure.savefig = _savefig


def panels(snapshot):
    """letter -> axes dict (the first axes carrying that panel letter)."""
    out = {}
    for ax in snapshot:
        if ax["letter"] and ax["letter"] not in out:
            out[ax["letter"]] = ax
    return out


def entries(ax, method):
    return [e for e in ax["entries"] if e[0] == method]


def flat(s):
    return re.sub(r"\s+", " ", str(s).replace("\n", " ")).strip()


# ----------------------------------------------------------------------------- generic converters
def lines_wide(ax, xname, yname):
    """Line plots sharing an x grid (years) -> one wide table."""
    tab = None
    for _, a, k, r in entries(ax, "plot"):
        lab = r[0].get_label()
        if not lab or lab.startswith("_"):
            continue
        s = pd.DataFrame({xname: np.asarray(a[0]), f"{lab} - {yname}": np.asarray(a[1])})
        tab = s if tab is None else tab.merge(s, on=xname, how="outer")
    tab = tab.sort_values(xname).reset_index(drop=True)
    tab[xname] = tab[xname].astype(int)
    return tab


def lines_side_by_side(ax, xname, yname):
    """Curves on different x grids (KDE) -> paired columns per series."""
    cols = {}
    for _, a, k, r in entries(ax, "plot"):
        lab = r[0].get_label()
        if not lab or lab.startswith("_"):
            continue
        x, y = r[0].get_xdata(), r[0].get_ydata()
        cols[f"{lab} - {xname}"] = pd.Series(np.asarray(x))
        cols[f"{lab} - {yname}"] = pd.Series(np.asarray(y))
    return pd.DataFrame(cols)


def hist_table(ax, yname, label_override=None):
    tab = None
    for i, (_, a, k, r) in enumerate(entries(ax, "hist")):
        n, edges = r[0], r[1]
        lab = (label_override[i] if label_override else k.get("label")) or f"series {i + 1}"
        t = pd.DataFrame({"bin_left": edges[:-1], "bin_right": edges[1:], f"{lab} - {yname}": n})
        tab = t if tab is None else tab.merge(t, on=["bin_left", "bin_right"], how="outer")
    return tab


def pie_table(ax):
    (_, a, k, _), = entries(ax, "pie")
    sizes = np.asarray(a[0], dtype=float)
    labels = [re.sub(r"\s*\([\d,]+\)$", "", t) for t in ax["legend"]]
    return pd.DataFrame({"category": labels, "count": sizes.astype(int),
                         "percent": np.round(100 * sizes / sizes.sum(), 2)})


# ----------------------------------------------------------------------------- workbook writer
def write_workbook(path, sheets):
    """sheets: list of (sheet_name, [note lines], [DataFrame, ...])."""
    from openpyxl.styles import Font
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        for name, notes, tables in sheets:
            row = 0
            pd.DataFrame().to_excel(xw, sheet_name=name)
            ws = xw.sheets[name]
            for line in notes:
                ws.cell(row=row + 1, column=1, value=line)
                if row == 0:
                    ws.cell(row=1, column=1).font = Font(bold=True)
                row += 1
            row += 1
            for t in tables:
                t.to_excel(xw, sheet_name=name, startrow=row, index=False)
                row += len(t) + 2
            for col in ws.columns:
                width = max(len(str(c.value)) if c.value is not None and c.row > len(notes) else 8
                            for c in col)
                ws.column_dimensions[col[0].column_letter].width = min(max(width + 2, 10), 45)
    print("wrote", path)


# ----------------------------------------------------------------------------- Figure 1
def figure1(args):
    import plot_harvest_stats as m
    sys.argv = ["plot_harvest_stats.py", "--output", os.path.join(args.scratch, "fig1.png")]
    m.main()
    p = panels(SNAPSHOTS[-1])

    a = lines_wide(p["a"], "Year", "number of patents")
    b = lines_wide(p["b"], "Year", "mean records per patent")

    c_ax = p["c"]
    bars = entries(c_ax, "barh")
    rows = [("HARVEST", "HARVEST (patent text)", int(np.asarray(bars[0][1][1]).item()))]
    for (_, a_, _, _), src in zip(bars[1:], c_ax["legend"]):
        rows.append(("BindingDB", src, int(np.asarray(a_[1]).item())))
    c = pd.DataFrame(rows, columns=["Dataset", "Source", "Unique PLIs"])
    c_tot = c.groupby("Dataset", sort=False)["Unique PLIs"].sum().reset_index() \
        .rename(columns={"Unique PLIs": "Total unique PLIs"})

    write_workbook(os.path.join(args.out_dir, "Source_Data_Fig1.xlsx"), [
        ("Fig1a", ["Figure 1a - Number of patents per year (USPTO).",
                   "HARVEST: unique patent applications per publication year. "
                   "BindingDB: unique US-patent documents per application year.",
                   "Generated by manuscript/plot_harvest_stats.py."], [a]),
        ("Fig1b", ["Figure 1b - Mean number of activity records per patent, by year.",
                   "BindingDB and HARVEST ∩ BindingDB are shown only for years with more than 10 patents.",
                   "Generated by manuscript/plot_harvest_stats.py."], [b]),
        ("Fig1c", ["Figure 1c - Unique protein-ligand interactions (PLIs; unique UniProt accession + "
                   "canonical SMILES pairs).",
                   "The BindingDB bar is stacked by data source; sources with fewer than 500,000 PLIs are "
                   "pooled as 'Other'.",
                   "Generated by manuscript/plot_harvest_stats.py."], [c, c_tot]),
    ])


# ----------------------------------------------------------------------------- Figure 2
def figure2(args):
    import plot_split_stats as m
    captured = {}
    orig_tani = m.plot_tanimoto_hist

    def tani(ax, df, **kw):
        captured["tani"] = df[["final_label", "tanimoto_sim"]].copy()
        return orig_tani(ax, df, **kw)
    m.plot_tanimoto_hist = tani

    sys.argv = ["plot_split_stats.py", "--output", os.path.join(args.scratch, "fig2.png")]
    m.main()
    p = panels(SNAPSHOTS[-1])

    d_lab = {"A": "Novel", "C": "Buffer", "CB": "Boundary"}
    d = hist_table(p["d"], "number of compounds")
    t = captured["tani"]
    d_sum = pd.DataFrame([
        dict(cluster=d_lab[c], n_compounds=int((t["final_label"] == c).sum()),
             median_Tc=float(t.loc[t["final_label"] == c, "tanimoto_sim"].median()))
        for c in ("A", "C", "CB")])

    e_ax = p["e"]
    e_bars = entries(e_ax, "bar")
    e = pd.DataFrame({"PLIs per patent (bin)": e_ax["xticks"]})
    for _, a_, k, _ in e_bars:
        e[f"{k.get('label')} - number of patents"] = np.asarray(a_[1]).astype(int)

    f_ax = p["f"]
    (_, fa, _, _), = entries(f_ax, "bar")
    f = pd.DataFrame({"Source": [flat(x) for x in f_ax["xticks"]],
                      "Activity-cliff pairs": np.asarray(fa[1]).astype(int)})

    src = "Generated by manuscript/plot_split_stats.py."
    write_workbook(os.path.join(args.out_dir, "Source_Data_Fig2.xlsx"), [
        ("Fig2a", ["Figure 2a - Target protein composition (unique UniProt accessions).", src], [pie_table(p["a"])]),
        ("Fig2b", ["Figure 2b - HARVEST PLI diversity relative to BindingDB (number of PLIs per class).",
                   src], [pie_table(p["b"])]),
        ("Fig2c", ["Figure 2c - HARVEST scaffold (cluster) diversity relative to BindingDB "
                   "(number of scaffolds per class).", src], [pie_table(p["c"])]),
        ("Fig2d", ["Figure 2d - Nearest-neighbour target-matched Tanimoto similarity (Morgan-2) of HARVEST "
                   "ligands to BindingDB.",
                   "Histogram counts per bin (50 bins on [0, 1]); the figure shows them on a log y axis. "
                   "Summary table: n and median per cluster class.", src], [d, d_sum]),
        ("Fig2e", ["Figure 2e - Number of patents per PLI-count bin (unique PLIs per patent).", src], [e]),
        ("Fig2f", ["Figure 2f - Activity-cliff pairs (pairwise Tc >= 0.75 and |Δlog10 activity| >= 2) "
                   "after hit-to-lead post-curation.", src], [f]),
    ])


# ----------------------------------------------------------------------------- Figure 3
def figure3(args):
    import plot_fidelity as m
    cap = {}

    def keep(name):
        orig = getattr(m, name)

        def w(*a, **k):
            r = orig(*a, **k)
            cap[name] = r
            return r
        setattr(m, name, w)
    for name in ("property_series", "affinity", "residuals"):
        keep(name)
    orig_mfq = m.make_fig_quality

    def mfq(dfh, dfb, ho, rest):
        cap["ho"], cap["rest"] = ho.copy(), rest.copy()
        return orig_mfq(dfh, dfb, ho, rest)
    m.make_fig_quality = mfq
    orig_supp = m.make_fig_fidelity_supp

    def supp(ho, rest, ho_full):
        cap["supp_ho"], cap["supp_rest"] = ho.copy(), rest.copy()
        return orig_supp(ho, rest, ho_full)
    m.make_fig_fidelity_supp = supp

    sys.argv = ["plot_fidelity.py", "--output", args.scratch,
                "--per-patent-out", os.path.join(args.scratch, "per_patent_fidelity.csv")]
    m.main()
    snap = next(s for s in SNAPSHOTS if any(ax["title"] == "Fidelity vs manual reference" for ax in s))
    p = panels(snap)

    mw_h, mw_b, sa_h, sa_b = cap["property_series"]
    pa_h, pa_b = cap["affinity"]
    res_pat, res_art = cap["residuals"]
    mw_h, mw_b = mw_h[mw_h <= 1500], mw_b[mw_b <= 1500]

    def nsum(pairs):
        return pd.DataFrame([dict(series=k, n=int(len(v)), median=float(np.median(v))) for k, v in pairs])

    a = lines_side_by_side(p["a"], "molecular weight (Da)", "density")
    b = hist_table(p["b"], "density")
    c = lines_side_by_side(p["c"], "synthetic accessibility", "density")
    d = hist_table(p["d"], "percent of pairs", ["BindingDB US patents vs HARVEST"])
    e = hist_table(p["e"], "percent of pairs", ["BindingDB articles vs HARVEST"])

    def rsum(r):
        return pd.DataFrame([dict(n_pairs=len(r), median=float(np.median(r)))])

    cols = ["patent", "in_bindingdb", "n_reference_datapoints",
            "harvest_recall_target", "harvest_recall_compound", "harvest_recall_pair", "harvest_recall_value",
            "harvest_precision_target", "harvest_precision_compound", "harvest_precision_pair",
            "harvest_precision_value"]
    ho, rest = cap["ho"], cap["rest"]
    emp = pd.DataFrame({"patent": m.EMPTIES, "in_bindingdb": "no", "n_reference_datapoints": 0})
    for col in cols[3:]:
        emp[col] = 0.0 if "precision" in col else np.nan
    per = pd.concat([ho[cols], rest[cols], emp[cols]], ignore_index=True)
    fsum = pd.read_csv(os.path.join(args.scratch, "fig_quality_f_summary.csv"))

    src = "Generated by manuscript/plot_fidelity.py."
    samp = (f"BindingDB: random sample (seed 42) of {args.bdb_sample_note}, as plotted; "
            "HARVEST: all unique compounds.")
    write_workbook(os.path.join(args.out_dir, "Source_Data_Fig3.xlsx"), [
        ("Fig3a", ["Figure 3a - Molecular weight distribution (Gaussian KDE, bw_adjust 0.8, MW <= 1,500 Da).",
                   "Curve coordinates as plotted. " + samp.format(what="unique SMILES"), src],
         [a, nsum([("HARVEST", mw_h), ("BindingDB US patents", mw_b)])]),
        ("Fig3b", ["Figure 3b - Binding affinity, -log10(IC50/Ki/Kd/EC50 [M]), relation '='.",
                   "Density per bin (90 bins on [1, 15]). BindingDB: random sample (seed 42) of 150,000 values "
                   "from US patents, as plotted; HARVEST: all values.", src],
         [b, nsum([("HARVEST", pa_h), ("BindingDB US patents", pa_b)])]),
        ("Fig3c", ["Figure 3c - Synthetic accessibility score distribution (Gaussian KDE).",
                   "Curve coordinates as plotted. " + samp.format(what="unique SMILES"), src],
         [c, nsum([("HARVEST", sa_h), ("BindingDB US patents", sa_b)])]),
        ("Fig3d", ["Figure 3d - Residuals, ΔpActivity = BindingDB - HARVEST, for matched compound-target pairs "
                   "(BindingDB US-patent records).",
                   "Percent of pairs per bin (159 bins on [-4, 4]); the figure shows the same histogram on a "
                   "broken y axis.", src], [d, rsum(res_pat)]),
        ("Fig3e", ["Figure 3e - Residuals, ΔpActivity = BindingDB - HARVEST, for matched compound-target pairs "
                   "(BindingDB article-derived records).",
                   "Percent of pairs per bin (159 bins on [-4, 4]); the figure shows the same histogram on a "
                   "broken y axis.", src], [e, rsum(res_art)]),
        ("Fig3f_per_patent", ["Figure 3f - Per-patent recall and precision against the manual reference "
                              "(each row is one dot in the figure).",
                              "in_bindingdb: 'no' = BindingDB-absent stratum (circles), 'yes' = shared "
                              "stratum (triangles). Recall is blank where it is undefined. The seven "
                              "reference patents without protein-ligand data have n_reference_datapoints = 0 "
                              "and are scored as precision 0.", src], [per]),
        ("Fig3f_bars", ["Figure 3f - Bar heights and error bars.",
                        "Weighted mean of per-patent values (weights: 0.854 BindingDB-absent, 0.146 shared); "
                        "95% CI from 5,000 stratified bootstrap resamples of patents.", src], [fsum]),
    ])
    supplementary_fig1(args, m, cap)


def bars_table(ax, group_name):
    """Grouped bars drawn by plot_fidelity.grouped(): mean and 95% CI per series."""
    out = pd.DataFrame({group_name: [re.sub(r"\s*\$n\$=\d+", "", flat(t)) for t in ax["xticks"]]})
    for _, a, k, _ in entries(ax, "bar"):
        lab = k.get("label")
        mean = np.asarray(a[1], dtype=float)
        err = np.asarray(k["yerr"], dtype=float)
        out[f"{lab} - mean"] = mean
        out[f"{lab} - 95% CI low"] = mean - err[0]
        out[f"{lab} - 95% CI high"] = mean + err[1]
    return out


def supplementary_fig1(args, m, cap):
    """Supplementary Fig. 1 (drawn in the same plot_fidelity.py run as Fig. 3)."""
    snap = next(s for s in SNAPSHOTS if any(ax["title"] == "Inside vs. outside BDB" for ax in s))
    ax_a = next(ax for ax in snap if ax["title"] == "Inside vs. outside BDB")
    ax_b = next(ax for ax in snap if ax["title"] == "Fidelity by number of records")
    ho, rest = cap["supp_ho"], cap["supp_rest"]

    cols = ["patent", "n_reference_datapoints", "harvest_recall_pair", "harvest_precision_pair",
            "bdb_recall_pair", "bdb_precision_pair"]
    a_ho = ho.reindex(columns=cols).assign(stratum="absent from BindingDB")
    a_ho[["bdb_recall_pair", "bdb_precision_pair"]] = np.nan
    a_rest = rest.reindex(columns=cols).assign(stratum="shared with BindingDB")
    emp = pd.DataFrame({"patent": m.EMPTIES, "n_reference_datapoints": 0, "harvest_recall_pair": np.nan,
                        "harvest_precision_pair": 0.0, "bdb_recall_pair": np.nan, "bdb_precision_pair": np.nan,
                        "stratum": "absent from BindingDB"})
    per = pd.concat([a_ho, a_rest, emp], ignore_index=True)
    n = per["n_reference_datapoints"].astype(int)
    per["records_bin"] = np.where(n < 10, "< 10", np.where(n <= 100, "10–100", "> 100"))
    per = per[["patent", "stratum", "n_reference_datapoints", "records_bin"] + cols[2:]]

    def cnt(s):
        return int(s.notna().sum())
    absent, shared = per[per.stratum.str.startswith("absent")], per[per.stratum.str.startswith("shared")]
    a = bars_table(ax_a, "Group")
    a["n recall"] = [cnt(absent.harvest_recall_pair), cnt(shared.harvest_recall_pair), cnt(shared.bdb_recall_pair)]
    a["n precision"] = [cnt(absent.harvest_precision_pair), cnt(shared.harvest_precision_pair),
                        cnt(shared.bdb_precision_pair)]
    b = bars_table(ax_b, "Reference datapoints per patent")
    b["n recall"] = [cnt(per.loc[per.records_bin == k, "harvest_recall_pair"]) for k in ("< 10", "10–100", "> 100")]
    b["n precision"] = [cnt(per.loc[per.records_bin == k, "harvest_precision_pair"])
                        for k in ("< 10", "10–100", "> 100")]

    src = "Generated by manuscript/plot_fidelity.py."
    boot = ("Bars: unweighted mean of per-patent compound-target recall and precision; "
            "95% CI from 5,000 bootstrap resamples of patents.")
    write_workbook(os.path.join(args.out_dir, "Supplementary_Data_1.xlsx"), [
        ("SuppFig1_per_patent", ["Supplementary Fig. 1 - Per-patent compound-target recall and precision against "
                                 "the manual reference (each row is one patent; each value is one dot).",
                                 "HARVEST columns: HARVEST vs reference. BindingDB columns: BindingDB vs reference "
                                 "(shared patents only). Recall is blank where it is undefined. The seven reference "
                                 "patents without protein-ligand data have n_reference_datapoints = 0 and are scored "
                                 "as precision 0.",
                                 "records_bin: grouping used in panel b.", src], [per]),
        ("SuppFig1a", ["Supplementary Fig. 1a - Inside vs outside BindingDB.", boot, src], [a]),
        ("SuppFig1b", ["Supplementary Fig. 1b - Fidelity by number of reference datapoints per patent "
                       "(all strata pooled).", boot, src], [b]),
    ])


def supplementary_fig2(args):
    """Supplementary Fig. 2 (Agent 5 model ablation), drawn by plot_agent5_ablation.py."""
    import plot_agent5_ablation as m
    per, _ = m.main(["--output", os.path.join(args.scratch, "suppfig2.png")])
    ax = SNAPSHOTS[-1][0]
    bars = bars_table(ax, "Model")
    for metric in ("recall", "precision"):
        bars[f"n {metric}"] = [int(per.loc[per.model == lab, metric].notna().sum()) for lab in bars["Model"]]

    wide = per.pivot(index="patent_number", columns="model", values=["recall", "precision"])
    wide.columns = [f"{mod} - {met}" for met, mod in wide.columns]
    order = [f"{lab} - {met}" for _, lab, _ in m.MODELS for met in ("recall", "precision")]
    wide = wide[order].reset_index()

    src = "Generated by manuscript/plot_agent5_ablation.py from the saved resolver outputs (no model was rerun)."
    write_workbook(os.path.join(args.out_dir, "Supplementary_Data_2.xlsx"), [
        ("SuppFig2", ["Supplementary Fig. 2 - Agent 5 protein-target resolution with five language models.",
                      "Bars: unweighted mean of per-patent recall and precision; 95% CI from 5,000 bootstrap "
                      "resamples of patents.",
                      "n: patents contributing to the mean (precision is undefined, and left out, for patents "
                      "where no extracted record was resolved to a target, and recall for the one patent with no UniProt "
                      "target in the reference; see the per-patent sheet).", src], [bars]),
        ("SuppFig2_per_patent", ["Supplementary Fig. 2 - Per-patent recall and precision (each row is one patent "
                                 "and one model; each value is one dot).",
                                 "recall = recall_numerator / recall_denominator: reference rows whose UniProt "
                                 "targets intersect the targets the model assigned in the patent, over reference "
                                 "rows with a target.",
                                 "precision = precision_numerator / precision_denominator: target-resolved "
                                 "extracted records whose targets intersect the patent's reference targets, over "
                                 "target-resolved records. Blank where undefined.",
                                 "Scored as in Fig. 3f: the reference patents in the HARVEST release (two "
                                 "reference patents absent from the release are not scored). US20140148433A1 has no "
                                 "UniProt target in the reference (native rabbit soluble guanylate cyclase, isoforms "
                                 "unspecified): its recall is undefined, and its precision is 0 for models that "
                                 "assigned a target and undefined for models that assigned none.", src],
         [per.drop(columns=["model_order"])]),
        ("SuppFig2_wide", ["Supplementary Fig. 2 - The same per-patent values, one row per patent and one "
                           "column per model and metric.", src], [wide]),
    ])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--figure", choices=["1", "2", "3", "S2"], required=True)
    ap.add_argument("--out-dir", required=True, help="directory for the Source Data / Supplementary Data .xlsx files")
    ap.add_argument("--scratch", required=True, help="directory for the re-rendered figures (not kept)")
    args = ap.parse_args()
    args.bdb_sample_note = "50,000 {what}"
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.scratch, exist_ok=True)
    {"1": figure1, "2": figure2, "3": figure3, "S2": supplementary_fig2}[args.figure](args)


if __name__ == "__main__":
    main()
