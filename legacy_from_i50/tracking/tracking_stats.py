# tracking/tracking_stats.py 
""" tracking metrics from tracks_bw.csv."""
import pandas as pd, sys
df = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else 'results/tracks_bw.csv')
live = df[df.status == 0]
print(f'Physical markers in grid         64')
print(f'Distinct identities created      {df.track_id.nunique()}')
print(f'Mean concurrent tracks per frame {live.groupby("frame").size().mean():.0f}')
print(f'Excess identities                {df.track_id.nunique() - 64}')
