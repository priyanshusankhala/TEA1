"""
Supplementary analysis of the saved simulator output + all report figures (vector PDF).
Run from the repository root: python3 scripts/06_analysis_and_figures.py
"""
import collections, json, os
from importlib import util
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

spec = util.spec_from_file_location("t4", "scripts/04_train_eval_force.py")
t4 = util.module_from_spec(spec); spec.loader.exec_module(t4)

OUT = "report/figs"; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 8, "font.family": "DejaVu Sans",
                     "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.7})
BLUE, TEAL, ORANGE, GREY, RED = "#2f5d9e", "#2a9d8f", "#e9902b", "#7b818c", "#c0504d"

k2g, meta = t4.load_manifest("results/feats_full_manifest.csv")
det = t4.ensure_merged_centroids("results/feats_centroids_onchip_full.csv", "results/clip_csvs", k2g)
all_ids = sorted(det)
nc_ids = [g for g in all_ids if meta[g]["is_nocontact"] == 1]
ct_ids = [g for g in all_ids if meta[g]["is_nocontact"] == 0]
ref_ids = nc_ids if len(nc_ids) >= 50 else all_ids
ref = t4.build_reference_grid(det, ref_ids, 64)
X, Y = t4.extract_displacement_features(det, ct_ids, meta, ref, gate_radius=16.0, min_matched=25)
perm = np.random.RandomState(42).permutation(len(X)); n_tr = int(round(0.75 * len(X)))
tr, te = perm[:n_tr], perm[n_tr:]
baseline = {ax: {"const_median_MAE": float(np.abs(Y[te, j] - np.median(Y[tr, j])).mean()),
                 "const_mean_MAE": float(np.abs(Y[te, j] - Y[tr, j].mean()).mean()),
                 "test_label_std": float(Y[te, j].std())} for j, ax in enumerate(["Fx", "Fy", "Fz"])}
c = pd.read_csv("results/feats_centroids_onchip_full.csv"); c["area"] = c.bbox_w * c.bbox_h
per = c.groupby("frame").size()
big = c[c.area >= 16].groupby("frame").size().reindex(per.index, fill_value=0)
d = np.hypot(ref[:, None, 0] - ref[None, :, 0], ref[:, None, 1] - ref[None, :, 1]); np.fill_diagonal(d, 1e9)
used_split = collections.Counter(meta[g]["split"] for g in ct_ids if len(det[g]) >= 25)
analysis = {
    "frames_with_records": int(len(per)), "total_records": int(len(c)),
    "records_per_frame": {"median": float(per.median()), "mean": round(float(per.mean()), 2),
                          "p10": float(per.quantile(.1)), "p90": float(per.quantile(.9)), "max": int(per.max())},
    "fraction_records_area_le_2": round(float((c.area <= 2).mean()), 3),
    "fraction_records_marker_sized_ge_16": round(float((c.area >= 16).mean()), 3),
    "marker_sized_per_frame": {"median": float(big.median()), "p10": float(big.quantile(.1)), "p90": float(big.quantile(.9))},
    "no_contact_frames_with_records": len(nc_ids), "contact_frames": len(ct_ids),
    "reference_built_from": "all processed frames" if len(nc_ids) < 50 else "no-contact frames",
    "reference_nodes_within_8px_of_left_right_roi_border": int(((ref[:, 0] < 12) | (ref[:, 0] > 243)).sum()),
    "reference_grid_nn_spacing_px": {"min": round(float(d.min(1).min()), 1), "median": round(float(np.median(d.min(1))), 1), "max": round(float(d.min(1).max()), 1)},
    "frames_with_>=25_records_by_official_split": dict(used_split),
    "n_usable": int(len(X)), "n_train": int(len(tr)), "n_test": int(len(te)),
    "fraction_abs_Fx_lt_0.05N": round(float((np.abs(Y[:, 0]) < .05).mean()), 2),
    "fraction_abs_Fy_lt_0.05N": round(float((np.abs(Y[:, 1]) < .05).mean()), 2),
    "constant_predictor_on_same_test_split": baseline,
}
json.dump(analysis, open("results/analysis_latest.json", "w"), indent=2)
print(json.dumps(analysis, indent=1))

def save(name):
    plt.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight")
    plt.savefig(f"{OUT}/{name}.png", dpi=220, bbox_inches="tight")
    plt.close()

def box(ax, x, y, w, h, text, fc, ec, fs=7):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.0))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)

def arrow(ax, p, q, color="#333", lw=1.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, color=color, lw=lw))

fig, ax = plt.subplots(figsize=(6.0, 3.6)); ax.set_xlim(0, 10.6); ax.set_ylim(0, 6.3); ax.axis("off")
ax.add_patch(FancyBboxPatch((0.1, 4.4), 10.4, 1.8, boxstyle="round,pad=0.02,rounding_size=0.1", fc="#f1f2f6", ec=GREY, lw=0.9))
ax.text(0.3, 6.0, "Conventional", fontsize=8, fontweight="bold", color="#333", va="top")
box(ax, 0.5, 4.55, 1.9, 0.85, "Sensor", "white", GREY, 7.5)
box(ax, 3.1, 4.55, 3.5, 0.85, "full frame, 256$\\times$256$\\times$8 bit\n= 65,536 B", "white", GREY, 6.8)
box(ax, 7.3, 4.55, 2.9, 0.85, "CPU / GPU:\nall processing", "white", GREY, 7.2)
arrow(ax, (2.4, 4.97), (3.1, 4.97)); arrow(ax, (6.6, 4.97), (7.3, 4.97))
ax.add_patch(FancyBboxPatch((0.1, 0.1), 5.6, 4.0, boxstyle="round,pad=0.02,rounding_size=0.1", fc="#e6f4f1", ec=TEAL, lw=1.2))
ax.text(0.3, 3.95, "SCAMP-5 PE array (simulated)", fontsize=8, fontweight="bold", color=TEAL, va="top")
ys = [2.75, 1.95, 1.15, 0.35]
for y, t in zip(ys, ["get_image", "blur-subtract (diffuse, sub)", "threshold + ROI mask", "scan_blobs (flood + bboxes)"]):
    box(ax, 0.6, y, 4.5, 0.55, t, "white", TEAL, 6.9)
for y in ys[1:]: arrow(ax, (2.85, y + 0.8), (2.85, y + 0.55), TEAL)
arrow(ax, (5.7, 1.2), (7.6, 1.2), ORANGE, 1.3)
ax.text(6.65, 1.45, "4 B per blob\n~160 B / frame", ha="center", va="bottom", fontsize=6.3, color="#a86512", fontweight="bold")
ax.add_patch(FancyBboxPatch((7.6, 0.1), 2.9, 4.0, boxstyle="round,pad=0.02,rounding_size=0.1", fc="#eef1fb", ec=BLUE, lw=1.2))
ax.text(7.8, 3.95, "Host (off-chip)", fontsize=8, fontweight="bold", color=BLUE, va="top")
for y, t in zip(ys, ["reference matching", "displacement features", "tracking over time", "force regression"]):
    box(ax, 7.8, y, 2.5, 0.55, t, "white", BLUE, 6.6)
for y in ys[1:]: arrow(ax, (9.05, y + 0.8), (9.05, y + 0.55), BLUE)
save("fig1_pipeline")

fig, ax = plt.subplots(figsize=(6.0, 3.9)); ax.set_xlim(0, 12); ax.set_ylim(0, 8); ax.axis("off")
cols = [(0.1, "1. Host pre-processing", "#f1f2f6", GREY,
         ["FEATS RGB frame\n(320$\\times$240)", "greyscale", "resize to 256$\\times$192\n(area interpolation)", "zero-pad rows\n$\\rightarrow$ 256$\\times$256", "50-frame mp4 clips\n+ manifest"]),
        (4.1, "2. On-array (simulated)", "#e6f4f1", TEAL,
         ["get_image", "blur-subtract\n(diffuse $\\times$6)", "threshold ($>$58)\n+ ROI mask", "scan_blobs\n(flood $\\times$10)", "4-byte bbox\nper blob"]),
        (8.1, "3. Host regression", "#eef1fb", BLUE,
         ["64-node reference grid\n(K-Means)", "match blobs to nodes\n(gate 16 px, $\\geq$25)", "128-D displacement\nvector $(\\Delta x,\\Delta y)$", "RF / MLP\n(one per axis)", "$F_x,\\;F_y,\\;F_z$"])]
for x0, title, fc, ec, items in cols:
    ax.add_patch(FancyBboxPatch((x0, 0.1), 3.8, 7.8, boxstyle="round,pad=0.02,rounding_size=0.1", fc=fc, ec=ec, lw=1.2))
    ax.text(x0 + 0.2, 7.65, title, fontsize=7.4, fontweight="bold", color=ec if ec != GREY else "#333", va="top")
    for i, t in enumerate(items):
        y = 5.75 - i * 1.4
        box(ax, x0 + 0.35, y, 3.1, 0.95, t, "white", ec, 6.5)
        if i: arrow(ax, (x0 + 1.9, y + 1.4), (x0 + 1.9, y + 0.95), ec)
arrow(ax, (3.9, 1.2), (4.45, 1.2)); ax.text(3.98, 1.45, "mp4", fontsize=6, ha="center")
arrow(ax, (7.9, 1.2), (8.45, 1.2), ORANGE); ax.text(8.0, 1.45, "csv", fontsize=6, ha="center", color="#a86512")
save("fig3_phases")

a = json.load(open("results/extraction_audit.json"))
mx = analysis["records_per_frame"]["max"]
vals = [a["raw_frame_bytes"], mx * 4, a["median_payload_bytes"]]
labels = ["Full frame\n(256$\\times$256$\\times$8 bit)", f"Worst frame\n({mx} blobs)", f"Median frame\n({int(analysis['records_per_frame']['median'])} blobs)"]
notes = [f"{vals[0]:,.0f} B", f"{vals[1]:,.0f} B  ({vals[0] / vals[1]:.1f}$\\times$ less)", f"{vals[2]:,.0f} B  ({a['compression_ratio_vs_256x256']}$\\times$ less)"]
fig, ax = plt.subplots(figsize=(5.6, 2.0))
bars = ax.barh(labels, vals, color=[BLUE, ORANGE, ORANGE], height=0.55); ax.set_xscale("log"); ax.set_xlim(50, 6e5)
for b, t in zip(bars, notes): ax.text(b.get_width() * 1.25, b.get_y() + b.get_height() / 2, t, va="center", fontsize=7.5, fontweight="bold")
ax.set_xlabel("Per-frame readout payload (bytes, log scale)"); ax.spines[["top", "right"]].set_visible(False)
save("fig_payload")

fig, axs = plt.subplots(2, 2, figsize=(6.0, 5.4), gridspec_kw={"hspace": 0.85, "wspace": 0.38})
bins = [0, 1, 2, 4, 8, 15, 25, 36, 64, 200]
h = pd.cut(c.area, bins).value_counts().sort_index()
axs[0, 0].bar(range(len(h)), h.values / len(c) * 100, color=[RED if b <= 15 else TEAL for b in bins[1:]])
axs[0, 0].set_xticks(range(len(h))); axs[0, 0].set_xticklabels(["1", "2", "3-4", "5-8", "9-15", "16-25", "26-36", "37-64", ">64"], rotation=45, fontsize=6.5)
axs[0, 0].set_xlabel("blob bounding-box area (px$^2$)"); axs[0, 0].set_ylabel("% of on-array records")
axs[0, 0].set_title("(a) fragments (red) vs marker-sized (teal)"); axs[0, 0].spines[["top", "right"]].set_visible(False)
axs[0, 1].boxplot([per.values, big.values], tick_labels=["all records", "marker-sized\n(area $\\geq$ 16)"], showfliers=False, widths=0.5)
axs[0, 1].axhline(64, ls="--", color=GREY, lw=0.8); axs[0, 1].set_ylim(-2, 72); axs[0, 1].text(1.5, 65.5, "nominal grid: 64", ha="center", fontsize=6.5, color=GREY)
axs[0, 1].set_ylabel("blobs per frame"); axs[0, 1].set_title("(b) records vs. marker-sized blobs"); axs[0, 1].spines[["top", "right"]].set_visible(False)
ex = c[c.frame == nc_ids[0]]; frag = ex[ex.area < 16]; mk = ex[ex.area >= 16]
axs[1, 0].scatter(frag.col, frag.row, s=7, c=RED, label=f"fragments ({len(frag)})")
axs[1, 0].scatter(mk.col, mk.row, s=mk.area * 1.3, facecolors="none", edgecolors=TEAL, lw=1.1, label=f"marker-sized ({len(mk)})")
axs[1, 0].set_xlim(0, 256); axs[1, 0].set_ylim(225, 30); axs[1, 0].set_aspect("equal"); axs[1, 0].tick_params(labelsize=6.5)
axs[1, 0].set_title("(c) one no-contact frame"); axs[1, 0].legend(fontsize=6, loc="upper left", borderpad=0.3, handletextpad=0.2)
axs[1, 0].set_xlabel("column (px)"); axs[1, 0].set_ylabel("row (px)")
axs[1, 1].scatter(c.col, c.row, s=1, c=GREY, alpha=0.12, linewidths=0)
axs[1, 1].scatter(ref[:, 0], ref[:, 1], s=14, c=RED, marker="x", lw=0.9)
axs[1, 1].set_xlim(0, 256); axs[1, 1].set_ylim(225, 30); axs[1, 1].set_aspect("equal"); axs[1, 1].tick_params(labelsize=6.5)
axs[1, 1].set_title("(d) 64-node reference grid (red x)\nover all pooled records"); axs[1, 1].set_xlabel("column (px)"); axs[1, 1].set_ylabel("row (px)")
save("fig_detection_quality")

res = json.load(open("results/force_evaluation_summary.json"))["axes"]
fig, axs = plt.subplots(1, 3, figsize=(6.0, 2.2))
for ax_, name in zip(axs, ["Fx", "Fy", "Fz"]):
    v = [baseline[name]["const_median_MAE"], res[name]["RF_MAE"], res[name]["MLP_MAE"]]
    ax_.bar(["median\nbaseline", "RF", "MLP"], v, color=[GREY, ORANGE, BLUE], width=0.62)
    for i, x in enumerate(v): ax_.text(i, x, f"{x:.2f}", ha="center", va="bottom", fontsize=7)
    ax_.set_title(f"${name[0]}_{name[1]}$ (n={analysis['n_test']})"); ax_.set_ylim(0, max(v) * 1.18)
    ax_.set_ylabel("MAE (N)" if name == "Fx" else ""); ax_.spines[["top", "right"]].set_visible(False); ax_.tick_params(labelsize=6.8)
plt.tight_layout(); save("fig_force")
print("figures written to", OUT)
