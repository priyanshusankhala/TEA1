"""
Phase 3: Marker-Displacement Feature Construction & 3-Axis Force Regression
Calibrates the 64-node K-Means reference grid, builds 128-D displacement vectors,
and trains/evaluates per-axis Random Forest (250 trees) and MLP (128->64->1) models.
"""
import argparse, csv, glob, json, os, numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

PUBLISHED_UNET_BASELINE = {
    "FEATS U-Net (known indenters)": {"Fx": 0.29, "Fy": 0.23, "Fz": 0.80, "params": 1940947},
    "FEATS U-Net (unseen indenters)": {"Fx": 0.30, "Fy": 0.22, "Fz": 1.19, "params": 1940947},
}

def load_manifest(manifest_path: str):
    """Load feats_full_manifest.csv into lookup dictionaries."""
    key_to_global, meta_by_global = {}, {}
    with open(manifest_path, newline="") as f:
        for r in csv.DictReader(f):
            g, cname, lf = int(r["global_idx"]), r["clip_name"], int(r["local_frame"])
            key_to_global[(cname, lf)] = g
            meta_by_global[g] = {
                "clip_name": cname, "split": r["split"], "gel_id": r["gel_id"],
                "is_nocontact": int(r["is_nocontact"]),
                "fx": float(r["f_x"]), "fy": float(r["f_y"]), "fz": float(r["f_z"]),
            }
    return key_to_global, meta_by_global

def ensure_merged_centroids(merged_path: str, clip_csv_dir: str, key_to_global: dict):
    """Load merged centroid CSV, rebuilding from results/clip_csvs/ if absent."""
    if not os.path.exists(merged_path) or os.path.getsize(merged_path) < 500:
        with open(merged_path, "w", newline="") as out_f:
            w = csv.writer(out_f)
            w.writerow(["frame", "marker_id", "col", "row", "bbox_w", "bbox_h"])
            for cpath in sorted(glob.glob(os.path.join(clip_csv_dir, "clip_*.mp4.csv"))):
                cname = os.path.basename(cpath).replace(".csv", "")
                for r in csv.DictReader(open(cpath, newline="")):
                    key = (cname, int(r["local_frame"]))
                    if key in key_to_global:
                        w.writerow([key_to_global[key], r["marker_id"], r["col"], r["row"], r["bbox_w"], r["bbox_h"]])
    dets_by_frame = {}
    for r in csv.DictReader(open(merged_path, newline="")):
        dets_by_frame.setdefault(int(r["frame"]), []).append((float(r["col"]), float(r["row"])))
    return dets_by_frame

def build_reference_grid(dets_by_frame: dict, calibration_ids: list, n_markers: int = 64) -> np.ndarray:
    """Calibrate the canonical 64-node undeformed marker layout via K-Means."""
    pts = np.vstack([np.array(dets_by_frame[g]) for g in calibration_ids if g in dets_by_frame and len(dets_by_frame[g]) > 0])
    centers = KMeans(n_clusters=n_markers, random_state=42, n_init=10).fit(pts).cluster_centers_
    order = np.lexsort((np.round(centers[:, 0] / 20.0), np.round(centers[:, 1] / 16.0)))
    return centers[order]

def extract_displacement_features(dets_by_frame: dict, contact_ids: list, meta_by_global: dict, ref_grid: np.ndarray, gate_radius: float = 16.0, min_matched: int = 25):
    """Construct 128-D marker displacement vectors v = [dx_1, dy_1, ..., dx_64, dy_64]."""
    X_list, Y_list = [], []
    for g in contact_ids:
        pts = np.array(dets_by_frame.get(g, []))
        if len(pts) < min_matched:
            continue
        vec, matched = np.zeros(128, dtype=np.float64), 0
        for i, ref_pt in enumerate(ref_grid):
            dists = np.hypot(pts[:, 0] - ref_pt[0], pts[:, 1] - ref_pt[1])
            j = int(np.argmin(dists))
            if dists[j] < gate_radius:
                vec[2 * i] = pts[j, 0] - ref_pt[0]
                vec[2 * i + 1] = pts[j, 1] - ref_pt[1]
                matched += 1
        if matched >= min_matched:
            X_list.append(vec)
            m = meta_by_global[g]
            Y_list.append([m["fx"], m["fy"], m["fz"]])
    return np.array(X_list), np.array(Y_list)

def train_and_evaluate_models(X: np.ndarray, Y: np.ndarray, train_ratio: float = 0.75, seed: int = 42) -> dict:
    """Train and evaluate per-axis Random Forest and MLP regressors."""
    perm = np.random.RandomState(seed).permutation(len(X))
    n_tr = int(round(train_ratio * len(X)))
    tr, te = perm[:n_tr], perm[n_tr:]
    metrics = {"n_total": len(X), "n_train": len(tr), "n_test": len(te), "axes": {}}
    for j, ax in enumerate(["Fx", "Fy", "Fz"]):
        rf = RandomForestRegressor(n_estimators=250, random_state=seed, n_jobs=-1).fit(X[tr], Y[tr, j])
        pred_rf = rf.predict(X[te])
        scaler = StandardScaler().fit(X[tr])
        mlp = MLPRegressor(hidden_layer_sizes=(128, 64), early_stopping=True, random_state=seed, max_iter=500).fit(scaler.transform(X[tr]), Y[tr, j])
        pred_mlp = mlp.predict(scaler.transform(X[te]))
        metrics["axes"][ax] = {
            "RF_MAE": round(float(mean_absolute_error(Y[te, j], pred_rf)), 3),
            "RF_RMSE": round(float(np.sqrt(mean_squared_error(Y[te, j], pred_rf))), 3),
            "RF_R2": round(float(r2_score(Y[te, j], pred_rf)), 3),
            "MLP_MAE": round(float(mean_absolute_error(Y[te, j], pred_mlp)), 3),
            "MLP_RMSE": round(float(np.sqrt(mean_squared_error(Y[te, j], pred_mlp))), 3),
            "MLP_R2": round(float(r2_score(Y[te, j], pred_mlp)), 3),
        }
    return metrics

def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate SCAMP-5 force regressors.")
    parser.add_argument("--centroids", default="results/feats_centroids_onchip_full.csv")
    parser.add_argument("--clip-csv-dir", default="results/clip_csvs")
    parser.add_argument("--manifest", default="results/feats_full_manifest.csv")
    parser.add_argument("--min-matched", type=int, default=25)
    parser.add_argument("--gate-radius", type=float, default=16.0)
    parser.add_argument("--out-json", default="results/force_evaluation_summary.json")
    parser.add_argument("--out-table", default="results/table4_comparison.csv")
    args = parser.parse_args()
    key_to_global, meta_by_global = load_manifest(args.manifest)
    dets_by_frame = ensure_merged_centroids(args.centroids, args.clip_csv_dir, key_to_global)
    all_ids = sorted(dets_by_frame.keys())
    nc_ids = [g for g in all_ids if meta_by_global[g]["is_nocontact"] == 1]
    ct_ids = [g for g in all_ids if meta_by_global[g]["is_nocontact"] == 0]
    ref_grid = build_reference_grid(dets_by_frame, nc_ids if len(nc_ids) >= 50 else all_ids, n_markers=64)
    X, Y = extract_displacement_features(dets_by_frame, ct_ids, meta_by_global, ref_grid, gate_radius=args.gate_radius, min_matched=args.min_matched)
    results = train_and_evaluate_models(X, Y)
    results["published_unet_baseline"] = PUBLISHED_UNET_BASELINE
    json.dump(results, open(args.out_json, "w"), indent=2)
    with open(args.out_table, "w", newline="") as tf:
        w = csv.writer(tf)
        w.writerow(["Model", "Fx_MAE_N", "Fy_MAE_N", "Fz_MAE_N", "Notes"])
        ax = results["axes"]
        w.writerow(["Random Forest (40-clip s5sim)", ax["Fx"]["RF_MAE"], ax["Fy"]["RF_MAE"], ax["Fz"]["RF_MAE"], f"N={results['n_total']}"])
        w.writerow(["MLP (40-clip s5sim)", ax["Fx"]["MLP_MAE"], ax["Fy"]["MLP_MAE"], ax["Fz"]["MLP_MAE"], f"N={results['n_total']}"])
        w.writerow(["FEATS U-Net (paper, known)", 0.29, 0.23, 0.80, "Raw RGB image baseline"])
        w.writerow(["FEATS U-Net (paper, unseen)", 0.30, 0.22, 1.19, "Raw RGB image baseline"])
    print(f"=== FORCE ESTIMATION EVALUATION (N={results['n_total']} usable samples) ===")
    for axis, vals in results["axes"].items():
        print(f"  {axis}: RF MAE={vals['RF_MAE']:.3f} N (R2={vals['RF_R2']:+.3f}) | MLP MAE={vals['MLP_MAE']:.3f} N (R2={vals['MLP_R2']:+.3f})")

if __name__ == "__main__":
    main()
