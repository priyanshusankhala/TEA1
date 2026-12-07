"""
Host-side marker tracking on the sparse centroid stream.

Usage:
  python3 scripts/05_track_host.py results/ou_et_al/detection_bw.csv --nominal 48
  python3 scripts/05_track_host.py results/ou_et_al/detection_rgb.csv --nominal 48 --rescale-640
"""
import argparse, csv, json
from collections import defaultdict
import numpy as np


class Track:
    def __init__(self, pos, tid):
        self.pos = np.array(pos, float)
        self.vel = np.zeros(2)
        self.id = tid
        self.hits = 1
        self.miss = 0
        self.confirmed = False

    def predict(self, use_velocity):
        return self.pos + (self.vel if use_velocity else 0.0)


def run_tracker(dets_by_frame, gate=8.0, max_coast=5, confirm=4,
                use_velocity=True, alpha=0.5):
    tracks, next_id, perm_ids = [], 0, set()
    concurrent = []
    for f in sorted(dets_by_frame):
        D = np.array(dets_by_frame[f], float).reshape(-1, 2)
        pred = [t.predict(use_velocity) for t in tracks]
        pairs = []
        for i, p in enumerate(pred):
            for j, d in enumerate(D):
                dist = float(np.hypot(*(p - d)))
                if dist <= gate:
                    pairs.append((dist, i, j))
        pairs.sort()
        used_t, used_d = set(), set()
        for dist, i, j in pairs:
            if i in used_t or j in used_d:
                continue
            used_t.add(i)
            used_d.add(j)
            t = tracks[i]
            v_new = D[j] - t.pos
            t.vel = alpha * v_new + (1 - alpha) * t.vel if use_velocity else t.vel
            t.pos = D[j].copy()
            t.hits += 1
            t.miss = 0
            if not t.confirmed and t.hits >= confirm:
                t.confirmed = True
                t.id = next_id
                next_id += 1
                perm_ids.add(t.id)
        for i, t in enumerate(tracks):
            if i not in used_t:
                t.miss += 1
                t.pos = t.predict(use_velocity)
        tracks = [t for t in tracks if t.miss <= max_coast]
        for j, d in enumerate(D):
            if j not in used_d:
                t = Track(d, -1)
                if confirm <= 1:
                    t.confirmed = True
                    t.id = next_id
                    next_id += 1
                    perm_ids.add(t.id)
                tracks.append(t)
        concurrent.append(sum(1 for t in tracks if t.confirmed and t.miss == 0))
    return {
        "permanent_identities": len(perm_ids),
        "mean_concurrent_tracked": round(float(np.mean(concurrent)), 2),
        "frames": len(concurrent),
    }


def load(path, scale=None):
    dets = defaultdict(list)
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if not r.get("col") or not r.get("row"):
                continue
            x, y = float(r["col"]), float(r["row"])
            if scale:
                x, y = x * 256.0 / 640.0, y * 256.0 / 480.0
            dets[int(r["frame"])].append((x, y))
    return dets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--nominal", type=int, default=48)
    ap.add_argument("--rescale-640", action="store_true")
    ap.add_argument("--gate", type=float, default=20.0)
    ap.add_argument("--out-json", default=None)
    a = ap.parse_args()
    dets = load(a.csv, scale=a.rescale_640)
    res = {
        "input": a.csv,
        "nominal_markers": a.nominal,
        "gate_px": a.gate,
        "nn_coast15 (final)": run_tracker(dets, a.gate, 15, 1, False),
        "cv_coast5_confirm4 (ablation, earlier design)": run_tracker(dets, a.gate, 5, 4, True),
        "gate_sensitivity_final_tracker": {
            str(g): run_tracker(dets, g, 15, 1, False)["permanent_identities"]
            for g in (8, 12, 16, 20)
        },
    }
    for k in list(res):
        if isinstance(res[k], dict) and "permanent_identities" in res[k]:
            res[k]["excess_identities"] = res[k]["permanent_identities"] - a.nominal
    print(json.dumps(res, indent=2))
    if a.out_json:
        json.dump(res, open(a.out_json, "w"), indent=2)


if __name__ == "__main__":
    main()
