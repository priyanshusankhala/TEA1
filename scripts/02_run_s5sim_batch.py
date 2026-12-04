"""
Phase 2: Automated SCAMP-5 Simulator (s5sim) On-Array Extraction Runner
Executes marker_detect_feats_onchip inside s5sim across 40 clips with timeout recovery.
"""
import argparse, csv, os, socket, subprocess, time
from collections import defaultdict
import cv2, numpy as np

def wait_for_simulator_port(host: str = "127.0.0.1", port: int = 27715, timeout: float = 20.0) -> bool:
    """Poll the SCAMP-5 simulator TCP server port until it accepts connections."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with socket.create_connection((host, port), timeout=0.3):
                return True
        except OSError:
            time.sleep(0.2)
    return False

def select_balanced_clips(manifest_path: str, n_nocontact: int = 2, n_train: int = 20, n_test: int = 18):
    """Select a balanced 40-clip subset (nocontact, train, test) from manifest.csv."""
    clip_cats, manifest_by_key = defaultdict(list), {}
    with open(manifest_path, newline="") as f:
        for r in csv.DictReader(f):
            g, cname = int(r["global_idx"]), r["clip_name"]
            manifest_by_key[(cname, int(r["local_frame"]))] = g
            clip_cats[cname].append((int(r["is_nocontact"]), r["split"]))
    nc, tr, te = [], [], []
    for cname in sorted(clip_cats.keys()):
        entries = clip_cats[cname]
        if sum(x[0] for x in entries) > len(entries) // 2:
            nc.append(cname)
        elif sum(1 for x in entries if x[1] == "test") > len(entries) // 2:
            te.append(cname)
        else:
            tr.append(cname)
    pick = lambda items, k: items if len(items) <= k else [items[i] for i in np.linspace(0, len(items) - 1, k, dtype=int)]
    return sorted(set(nc[:n_nocontact] + pick(tr, n_train) + pick(te, n_test))), manifest_by_key

def run_single_clip(clip_path: str, target_mp4: str, sim_dir: str, client_bin: str, port: int = 27715, timeout_sec: int = 90) -> list[list]:
    """Process a single 50-frame MP4 clip through s5sim with automatic stall recovery."""
    cap = cv2.VideoCapture(clip_path)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    cur, merged_rows, tmp_csv = 0, [], "/tmp/s5_clip_part.csv"
    while cur < n_frames:
        cap = cv2.VideoCapture(clip_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, cur)
        vw = cv2.VideoWriter(target_mp4, cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (256, 256))
        rem = 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            vw.write(fr)
            rem += 1
        vw.release(); cap.release()
        if rem == 0:
            break
        if os.path.exists(tmp_csv):
            os.remove(tmp_csv)
        sim_proc = subprocess.Popen(["./s5sim"], cwd=os.path.join(sim_dir, "bin"), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        wait_for_simulator_port(port=port)
        time.sleep(0.3)
        cli_proc = subprocess.Popen([client_bin, str(port), "0", str(rem), tmp_csv], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            cli_proc.wait(timeout=timeout_sec); finished = True
        except subprocess.TimeoutExpired:
            finished = False; cli_proc.kill(); cli_proc.wait()
        sim_proc.kill(); sim_proc.wait()
        last_local = -1
        if os.path.exists(tmp_csv):
            for r in csv.DictReader(open(tmp_csv, newline="")):
                lf = int(r["frame"])
                last_local = max(last_local, lf)
                merged_rows.append([cur + lf, r["marker_id"], r["col"], r["row"], r["bbox_w"], r["bbox_h"]])
        cur = n_frames if finished else (cur + last_local + 2 if last_local >= 0 else cur + 1)
    return merged_rows

def main() -> None:
    parser = argparse.ArgumentParser(description="Run SCAMP-5 s5sim batch marker extraction.")
    parser.add_argument("--sim-dir", required=True)
    parser.add_argument("--clips-dir", required=True)
    parser.add_argument("--manifest", default="results/feats_full_manifest.csv")
    parser.add_argument("--target-mp4", default=os.path.expanduser("~/datasets/feats_scamp.mp4"))
    parser.add_argument("--clip-csv-dir", default="results/clip_csvs")
    parser.add_argument("--out-csv", default="results/feats_centroids_onchip_full.csv")
    args = parser.parse_args()
    os.makedirs(args.clip_csv_dir, exist_ok=True)
    client_bin = os.path.join(args.sim_dir, "scamp5_sim_examples/marker_tracking/marker_detect_feats_onchip")
    selected_names, manifest_by_key = select_balanced_clips(args.manifest)
    for idx, cname in enumerate(selected_names):
        out_clip = os.path.join(args.clip_csv_dir, f"{cname}.csv")
        if os.path.exists(out_clip) and os.path.getsize(out_clip) > 100:
            continue
        rows = run_single_clip(os.path.join(args.clips_dir, cname), args.target_mp4, args.sim_dir, client_bin)
        with open(out_clip + ".tmp", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["local_frame", "marker_id", "col", "row", "bbox_w", "bbox_h"]); w.writerows(rows)
        os.replace(out_clip + ".tmp", out_clip)
        print(f"[{idx+1}/{len(selected_names)}] {cname}: saved {len(rows)} detections.")
    total_rows = 0
    with open(args.out_csv + ".tmp", "w", newline="") as out_f:
        writer = csv.writer(out_f); writer.writerow(["frame", "marker_id", "col", "row", "bbox_w", "bbox_h"])
        for cname in selected_names:
            ccsv = os.path.join(args.clip_csv_dir, f"{cname}.csv")
            if os.path.exists(ccsv):
                for r in csv.DictReader(open(ccsv, newline="")):
                    key = (cname, int(r["local_frame"]))
                    if key in manifest_by_key:
                        writer.writerow([manifest_by_key[key], r["marker_id"], r["col"], r["row"], r["bbox_w"], r["bbox_h"]])
                        total_rows += 1
    os.replace(args.out_csv + ".tmp", args.out_csv)
    print(f"Merged {total_rows} detections into {args.out_csv}")

if __name__ == "__main__":
    main()
