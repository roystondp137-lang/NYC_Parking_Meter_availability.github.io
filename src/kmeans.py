"""
NYC Parking Meter K-Means Experiment + Interactive Location Search

Colab/local use:
    pip install pandas numpy matplotlib scikit-learn geopy
    python kmeans_experiment.py Parking_Meters_Locations_and_Status_20261126.csv

The experiment compares K values, then asks for a street address/place name
(not latitude/longitude), geocodes it, searches the 3 nearest K-Means clusters,
and ranks meters inside the requested radius by exact Haversine distance.
"""
import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

EARTH_RADIUS_MILES = 3958.7613
DEFAULT_K = [5, 10, 15, 20, 30]


def haversine(origin_lat, origin_lon, latitudes, longitudes):
    p1 = np.radians(origin_lat)
    p2 = np.radians(latitudes)
    dp = p2 - p1
    dl = np.radians(longitudes - origin_lon)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_MILES * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def geocode_location(location_text):
    """Convert a human-readable NYC address/place into coordinates."""
    try:
        from geopy.geocoders import Nominatim
        from geopy.exc import GeocoderTimedOut, GeocoderUnavailable
    except ImportError as exc:
        raise RuntimeError("Install geopy first: pip install geopy") from exc

    geocoder = Nominatim(user_agent="nyc_parking_meter_kmeans_student_project")
    try:
        result = geocoder.geocode(location_text + ", New York City, NY", timeout=15)
    except (GeocoderTimedOut, GeocoderUnavailable) as exc:
        raise RuntimeError("The address lookup service is temporarily unavailable.") from exc

    if result is None:
        raise ValueError("Couldn't find that location. Try a more specific NYC address or intersection.")
    return float(result.latitude), float(result.longitude), result.address


def interactive_search(df, xy, model, labels, radius):
    print("\n--- K-Means Parking Meter Search ---")
    print("Enter an NYC street address, intersection, landmark, or place name.")
    location_text = input("Where are you? ").strip()
    if not location_text:
        print("No location entered; skipping interactive search.")
        return

    user_lat, user_lon, matched_address = geocode_location(location_text)
    print(f"\nLocation found: {matched_address}")

    # Convert the geocoded location using the same projection as the training data.
    mean_lat = df["Latitude"].mean()
    mean_lon = df["Longitude"].mean()
    user_xy = np.array([
        (user_lon - mean_lon) * 69.172 * np.cos(np.radians(mean_lat)),
        (user_lat - mean_lat) * 69.0,
    ])

    centroid_distances = np.linalg.norm(model.cluster_centers_ - user_xy, axis=1)
    chosen_clusters = np.argsort(centroid_distances)[:min(3, model.n_clusters)]
    candidate_mask = np.isin(labels, chosen_clusters)
    candidates = df.loc[candidate_mask].copy()

    candidates["Distance_Miles"] = haversine(
        user_lat, user_lon,
        candidates["Latitude"].to_numpy(),
        candidates["Longitude"].to_numpy(),
    )
    nearby = candidates[candidates["Distance_Miles"] <= radius].copy()
    nearby = nearby.sort_values("Distance_Miles")

    print(f"K-Means configuration: K={model.n_clusters}; searched 3 nearest clusters")
    print(f"Candidate meters examined: {len(candidates):,} of {len(df):,} ({len(candidates)/len(df):.1%})")
    print(f"Meters within {radius:.2f} miles in selected clusters: {len(nearby):,}")

    if nearby.empty:
        print("No meters were found in the selected clusters within that radius.")
        print("Note: nearest-cluster filtering can miss nearby meters; increase the number of clusters searched or radius for a broader search.")
        return

    display_cols = [
        "Distance_Miles", "Status", "Borough", "On_Street", "Side_of_Street",
        "From_Street", "To_Street", "Meter_Hours", "Meter Number"
    ]
    display_cols = [c for c in display_cols if c in nearby.columns]
    nearby["Distance_Miles"] = nearby["Distance_Miles"].round(4)
    print("\nNEARBY PARKING METERS (closest first)")
    print(nearby[display_cols].head(30).to_string(index=False))
    print("\nReminder: Status describes whether the meter is operational, not whether a parking space is vacant.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_file", nargs="?", default="Parking_Meters_Locations_and_Status_20261126.csv")
    parser.add_argument("--k-values", nargs="+", type=int, default=DEFAULT_K)
    parser.add_argument("--radius", type=float, default=0.25)
    parser.add_argument("--origins", type=int, default=200)
    parser.add_argument("--output-dir", default="kmeans_results")
    parser.add_argument("--skip-search", action="store_true", help="Run experiment only; do not prompt for a location")
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.csv_file)
    for col in ["Latitude", "Longitude"]:
        if col not in df:
            raise ValueError(f"Missing required column: {col}")
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df[df.Latitude.between(-90, 90) & df.Longitude.between(-180, 180)].copy()
    df = df.reset_index(drop=True)
    if len(df) < 3:
        raise ValueError("Not enough valid meter coordinates.")

    mean_lat, mean_lon = df.Latitude.mean(), df.Longitude.mean()
    xy = np.column_stack([
        (df.Longitude.to_numpy() - mean_lon) * 69.172 * np.cos(np.radians(mean_lat)),
        (df.Latitude.to_numpy() - mean_lat) * 69.0
    ])
    lat, lon = df.Latitude.to_numpy(), df.Longitude.to_numpy()
    rng = np.random.default_rng(42)
    origins = rng.choice(len(df), size=min(args.origins, len(df)), replace=False)

    metric_rows, recall_rows, fitted = [], [], {}
    for k in args.k_values:
        if k < 2 or k >= len(df):
            print(f"Skipping invalid K={k}")
            continue
        started = time.perf_counter()
        model = KMeans(n_clusters=k, random_state=42, n_init=20, max_iter=300)
        labels = model.fit_predict(xy)
        elapsed = time.perf_counter() - started
        sil = silhouette_score(xy, labels, sample_size=min(5000, len(df)), random_state=42)
        sizes = np.bincount(labels, minlength=k)
        metric_rows.append({
            "K": k, "Inertia": model.inertia_, "Silhouette_Score": sil,
            "Fit_Time_Seconds": elapsed, "Smallest_Cluster": sizes.min(),
            "Largest_Cluster": sizes.max(), "Mean_Cluster_Size": sizes.mean()
        })
        fitted[k] = (model, labels)

        for count in [1, 2, 3, 5]:
            recalls, closest, fractions = [], [], []
            for i in origins:
                distances = haversine(lat[i], lon[i], lat, lon)
                nearby_mask = distances <= args.radius
                if not nearby_mask.any():
                    continue
                centroid_d = np.linalg.norm(model.cluster_centers_ - xy[i], axis=1)
                chosen = np.argsort(centroid_d)[:min(count, k)]
                selected = np.isin(labels, chosen)
                recalls.append((nearby_mask & selected).sum() / nearby_mask.sum())
                closest.append(bool(selected[np.argmin(distances)]))
                fractions.append(selected.mean())
            recall_rows.append({
                "K": k, "Nearest_Clusters_Used": count,
                "Mean_Nearby_Meter_Recall": np.mean(recalls),
                "Minimum_Nearby_Meter_Recall": np.min(recalls),
                "Closest_Meter_Found_Rate": np.mean(closest),
                "Mean_Dataset_Fraction_Searched": np.mean(fractions),
                "Origins_Evaluated": len(recalls)
            })
        print(f"K={k}: silhouette={sil:.4f}, inertia={model.inertia_:.2f}, fit={elapsed:.3f}s")

    metrics = pd.DataFrame(metric_rows)
    recalls = pd.DataFrame(recall_rows)
    metrics.to_csv(out / "kmeans_cluster_metrics.csv", index=False)
    recalls.to_csv(out / "kmeans_search_recall_all_k.csv", index=False)

    best_k = 20 if 20 in fitted else int(metrics.loc[metrics.Silhouette_Score.idxmax(), "K"])
    model, labels = fitted[best_k]
    assigned = df.copy()
    assigned["Cluster"] = labels
    assigned.to_csv(out / "meters_with_kmeans_clusters.csv", index=False)

    plt.figure(figsize=(8, 5))
    plt.plot(metrics.K, metrics.Inertia, marker="o")
    plt.xlabel("K"); plt.ylabel("Inertia"); plt.title("K-Means Elbow Method")
    plt.grid(True, alpha=.3); plt.tight_layout()
    plt.savefig(out / "kmeans_elbow.png", dpi=180); plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(metrics.K, metrics.Silhouette_Score, marker="o")
    plt.xlabel("K"); plt.ylabel("Silhouette Score")
    plt.title("K-Means Silhouette Scores")
    plt.grid(True, alpha=.3); plt.tight_layout()
    plt.savefig(out / "kmeans_silhouette.png", dpi=180); plt.close()

    print("\nClustering metrics:\n", metrics.to_string(index=False))
    print("\nSearch recall for every K and nearest-cluster count:\n", recalls.to_string(index=False))
    print(f"Interactive search model: K={best_k}")
    print(f"Results saved to: {out.resolve()}")
    print("Remember: Status is operational meter status, not space vacancy.")

    if not args.skip_search:
        interactive_search(df, xy, model, labels, args.radius)


if __name__ == "__main__":
    main()
