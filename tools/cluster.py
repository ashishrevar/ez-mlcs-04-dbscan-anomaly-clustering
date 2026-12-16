#!/usr/bin/env python3
"""Compare unscaled KMeans (dominated by byte magnitude) vs StandardScaler KMeans (k=2..4) and DBSCAN."""
import csv
from pathlib import Path
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

rows = list(csv.DictReader((Path(__file__).parents[1] / "samples" / "flows.csv").open(encoding="utf-8")))
cols = ["bytes", "duration_ms", "dst_port", "connections_per_minute"]
X = [[float(r[c]) for c in cols] for r in rows]
Z = StandardScaler().fit_transform(X)

print(f"Total flows: {len(rows)}")
km_raw = KMeans(n_clusters=3, n_init=10, random_state=7).fit_predict(X)
print("Unscaled KMeans(k=3) silhouette (dominated by bytes):", round(silhouette_score(Z, km_raw), 3))
for k in (2, 3, 4):
    lbl = KMeans(n_clusters=k, n_init=10, random_state=7).fit_predict(Z)
    print(f"Scaled   KMeans(k={k}) silhouette={silhouette_score(Z, lbl):.3f}  sizes={[lbl.tolist().count(i) for i in range(k)]}")

db = DBSCAN(eps=0.9, min_samples=4).fit_predict(Z).tolist()
clusters = sorted({c for c in db if c != -1})
print(f"DBSCAN(eps=0.9, min_samples=4): clusters={len(clusters)}, noise_outliers(-1)={db.count(-1)}")
