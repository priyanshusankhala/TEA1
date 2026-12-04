# force_estimation/reproduce_table4.py 
"""Table 4: force-estimation MAE for RF and MLP."""
import numpy as np, argparse
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error

ap = argparse.ArgumentParser()
ap.add_argument('--features', required=True, help='X.npy, shape (N,128)')
ap.add_argument('--labels',   required=True, help='Y.npy, shape (N,3)')
ap.add_argument('--seed', type=int, default=42)
a = ap.parse_args()

X, Y = np.load(a.features), np.load(a.labels)
assert len(X) == 2658, f'expected 2658 samples, got {len(X)}'

rng = np.random.RandomState(a.seed)
idx = rng.permutation(len(X))
tr, te = idx[:1994], idx[1994:]

print(f'{len(tr)} train / {len(te)} test\n')
print('axis   RF MAE   MLP MAE')
for j, ax in enumerate(['Fx', 'Fy', 'Fz']):
    rf = RandomForestRegressor(250, random_state=a.seed, n_jobs=-1)
    rf.fit(X[tr], Y[tr, j])
    rf_mae = mean_absolute_error(Y[te, j], rf.predict(X[te]))

    sc = StandardScaler().fit(X[tr])
    mlp = MLPRegressor((128, 64), early_stopping=True, random_state=a.seed, max_iter=500)
    mlp.fit(sc.transform(X[tr]), Y[tr, j])
    mlp_mae = mean_absolute_error(Y[te, j], mlp.predict(sc.transform(X[te])))

    print(f'{ax}     {rf_mae:.2f}     {mlp_mae:.2f}')
