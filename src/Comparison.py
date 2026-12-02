"""
NYC Parking Meter Algorithm Comparison
--------------------------------------
Compares the user's three existing approaches on the same NYC parking-meter
dataset and the same geocoded starting location:

1. Baseline: brute-force Haversine scan + Python sorted()
2. Proposed: linear search + Merge Sort + Max Heap; active meters first
3. K-Means: geographic clusters; search the nearest cluster centroids

Install in Colab:
    !pip -q install pandas numpy matplotlib scikit-learn geopy

Then upload this script and the NYC parking meter CSV, and run:
    !python parking_meter_comparison.py

Important:
- Meter Status describes operational status, NOT whether a parking space is vacant.
- K-Means is a cluster-search approach here. It searches the selected nearest
  clusters, then ranks the candidate meters by distance.
- Geocoding, CSV loading, and plotting are excluded from algorithm timings.
  K-Means training and query time are reported separately and together.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from geopy.geocoders import Photon, Nominatim
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


# ----------------------------- Experiment settings -----------------------------

DEFAULT_RADIUS_MILES = 0.25
TOP_N = 10
K_VALUES = [5, 10, 15, 20, 30]
NEAREST_CLUSTERS_TO_SEARCH = 3
NEAREST_CLUSTER_COUNTS = [1, 2, 3, 5]
RANDOM_STATE = 42
BENCHMARK_TRIALS = 5
BENCHMARK_SIZES = [1_000, 10_000, 25_000, 50_000]
EARTH_RADIUS_MILES = 3958.7613

DISPLAY_COLUMNS = [
    "Rank", "Algorithm", "Distance_Miles", "Status", "Borough",
    "On_Street", "Side_of_Street", "From_Street", "To_Street",
    "Meter Number", "Meter_Hours"
]


# -------------------------------- Data / location -------------------------------

def choose_csv() -> str:
    """Open a file browser so the user can select the parking meter CSV."""
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)

    csv_path = filedialog.askopenfilename(
        title="Select NYC Parking Meter CSV File",
        filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
    )
    root.destroy()

    if not csv_path:
        raise SystemExit("No CSV file selected. Exiting.")

    print(f"Using dataset: {Path(csv_path).name}")
    return csv_path


def load_dataset(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path, low_memory=False)
    required = {"Status", "Latitude", "Longitude"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError("CSV is missing required columns: " + ", ".join(sorted(missing)))

    df["Latitude"] = pd.to_numeric(df["Latitude"], errors="coerce")
    df["Longitude"] = pd.to_numeric(df["Longitude"], errors="coerce")
    df = df[
        df["Latitude"].between(-90, 90)
        & df["Longitude"].between(-180, 180)
    ].dropna(subset=["Latitude", "Longitude"]).copy()

    if df.empty:
        raise ValueError("No valid meter coordinates were found.")
    return df.reset_index(drop=True)


def geocode_user_location(street: str, cross_street: str, borough: str):
    borough_text = "" if borough.lower() in {"all", "all boroughs"} else borough
    if cross_street:
        queries = [
            f"{street} & {cross_street}, {borough_text}, New York, USA",
            f"{cross_street} & {street}, {borough_text}, New York, USA",
            f"Intersection of {street} and {cross_street}, {borough_text}, New York, USA",
        ]
    else:
        queries = [f"{street}, {borough_text}, New York, USA"]

    photon = Photon(user_agent="nyc_parking_meter_comparison")
    nominatim = Nominatim(user_agent="nyc_parking_meter_comparison")

    for service in (photon, nominatim):
        for query in queries:
            try:
                result = service.geocode(query, timeout=15)
            except Exception as exc:
                print(f"Location lookup issue: {exc}")
                continue
            if result:
                print(f"Location found: {result.address}")
                return float(result.latitude), float(result.longitude)

    raise ValueError("Could not locate that street/intersection. Check spelling and borough.")


# --------------------------------- Shared helpers -------------------------------

def haversine_miles(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = (
        math.sin(dp / 2) ** 2
        + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    )
    return 2 * EARTH_RADIUS_MILES * math.asin(math.sqrt(max(0.0, min(1.0, a))))


def status_priority(record):
    status = str(record.get("Status", "")).strip().lower()
    if status in {"active", "a", "1"}:
        return 0
    if status in {"inactive", "i", "0"}:
        return 1
    return 2


def add_distances(records, user_lat, user_lon):
    """Calculate distance for each supplied record."""
    found = []
    for record in records:
        distance = haversine_miles(
            user_lat, user_lon, float(record["Latitude"]), float(record["Longitude"])
        )
        item = dict(record)
        item["Distance_Miles"] = distance
        found.append(item)
    return found


# --------------------------------- 1. Baseline ----------------------------------

def baseline_rank(records, user_lat, user_lon, radius):
    """Existing baseline method: scan every meter and use built-in sorted()."""
    distances = add_distances(records, user_lat, user_lon)
    nearby = [r for r in distances if r["Distance_Miles"] <= radius]
    ranked = sorted(nearby, key=lambda item: item["Distance_Miles"])
    metrics = {
        "Meters_Examined": len(records),
        "Distance_Calculations": len(records),
        "Meters_Within_Radius": len(ranked),
    }
    return ranked, metrics


# ---------------------------- 2. Proposed algorithm -----------------------------

def linear_search(records, user_lat, user_lon, radius):
    found = []
    for record in records:
        distance = haversine_miles(
            user_lat, user_lon, record["Latitude"], record["Longitude"]
        )
        if distance <= radius:
            item = dict(record)
            item["Distance_Miles"] = round(distance, 4)
            found.append(item)
    return found


def merge_sort(records):
    if len(records) <= 1:
        return records
    mid = len(records) // 2
    left = merge_sort(records[:mid])
    right = merge_sort(records[mid:])
    merged = []
    i = j = 0

    while i < len(left) and j < len(right):
        if left[i]["Distance_Miles"] <= right[j]["Distance_Miles"]:
            merged.append(left[i])
            i += 1
        else:
            merged.append(right[j])
            j += 1

    merged.extend(left[i:])
    merged.extend(right[j:])
    return merged


class MaxHeap:
    """Same heap ordering as the main project: active first, then closer first."""

    def __init__(self):
        self.data = []

    def _key(self, heap_item):
        priority, record = heap_item
        return (-priority, -record["Distance_Miles"])

    def push(self, item):
        self.data.append(item)
        self._sift_up(len(self.data) - 1)

    def pop(self):
        if not self.data:
            raise IndexError("pop from empty heap")
        self.data[0], self.data[-1] = self.data[-1], self.data[0]
        result = self.data.pop()
        if self.data:
            self._sift_down(0)
        return result

    def _sift_up(self, index):
        while index > 0:
            parent = (index - 1) // 2
            if self._key(self.data[index]) <= self._key(self.data[parent]):
                break
            self.data[index], self.data[parent] = self.data[parent], self.data[index]
            index = parent

    def _sift_down(self, index):
        size = len(self.data)
        while True:
            left, right = 2 * index + 1, 2 * index + 2
            largest = index
            if left < size and self._key(self.data[left]) > self._key(self.data[largest]):
                largest = left
            if right < size and self._key(self.data[right]) > self._key(self.data[largest]):
                largest = right
            if largest == index:
                break
            self.data[index], self.data[largest] = self.data[largest], self.data[index]
            index = largest


def proposed_rank(records, user_lat, user_lon, radius):
    """Existing main-project ranking: active, inactive, unknown; distance within groups."""
    nearby = linear_search(records, user_lat, user_lon, radius)
    groups = {0: [], 1: [], 2: []}
    for record in nearby:
        groups[status_priority(record)].append(record)

    for key in groups:
        groups[key] = merge_sort(groups[key])

    heap = MaxHeap()
    positions = {0: 0, 1: 0, 2: 0}
    for priority, group in groups.items():
        if group:
            heap.push((priority, group[0]))

    ranked = []
    while heap.data:
        priority, item = heap.pop()
        ranked.append(item)
        positions[priority] += 1
        next_index = positions[priority]
        if next_index < len(groups[priority]):
            heap.push((priority, groups[priority][next_index]))

    return ranked, {
        "Meters_Examined": len(records),
        "Distance_Calculations": len(records),
        "Meters_Within_Radius": len(nearby),
    }


# -------------------------------- 3. K-Means ------------------------------------

def make_projected_coordinates(df):
    mean_lat = df["Latitude"].mean()
    mean_lon = df["Longitude"].mean()
    xy = np.column_stack([
        (df["Longitude"].to_numpy() - mean_lon)
        * 69.172 * np.cos(np.radians(mean_lat)),
        (df["Latitude"].to_numpy() - mean_lat) * 69.0,
    ])
    return xy


def kmeans_search(df, user_lat, user_lon, radius, k_values, nearest_cluster_count):
    """
    Fit each requested K value and measure nearby-meter recall when searching
    the 1, 2, 3, and 5 nearest clusters.

    The final K-Means recommendations use the K with the best silhouette score
    and the configured number of nearest clusters (normally 3).
    """
    xy = make_projected_coordinates(df)
    valid_k = [k for k in k_values if 2 <= k < len(df)]
    if not valid_k:
        raise ValueError("Dataset is too small for the requested K values.")

    mean_lat = df["Latitude"].mean()
    mean_lon = df["Longitude"].mean()
    user_xy = np.array([[
        (user_lon - mean_lon) * 69.172 * np.cos(np.radians(mean_lat)),
        (user_lat - mean_lat) * 69.0,
    ]])

    # Ground truth: every meter in the selected dataset within the user's radius.
    all_lat = df["Latitude"].to_numpy(dtype=float)
    all_lon = df["Longitude"].to_numpy(dtype=float)
    p1 = np.radians(user_lat)
    p2 = np.radians(all_lat)
    dp = p2 - p1
    dl = np.radians(all_lon - user_lon)
    a = (
        np.sin(dp / 2) ** 2
        + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    )
    all_distances = 2 * EARTH_RADIUS_MILES * np.arcsin(
        np.sqrt(np.clip(a, 0, 1))
    )
    true_nearby_mask = all_distances <= radius
    total_nearby = int(true_nearby_mask.sum())

    fitted = []
    total_fit_seconds = 0.0
    metric_rows = []
    recall_rows = []

    for k in valid_k:
        started = time.perf_counter()
        model = KMeans(
            n_clusters=k, random_state=RANDOM_STATE, n_init=20, max_iter=300
        )
        labels = model.fit_predict(xy)
        fit_seconds = time.perf_counter() - started
        total_fit_seconds += fit_seconds

        silhouette = silhouette_score(
            xy, labels, sample_size=min(5000, len(df)), random_state=RANDOM_STATE
        )
        sizes = np.bincount(labels, minlength=k)
        metric_rows.append({
            "K": k,
            "Inertia": model.inertia_,
            "Silhouette_Score": silhouette,
            "Fit_Time_Seconds": fit_seconds,
            "Smallest_Cluster": int(sizes.min()),
            "Largest_Cluster": int(sizes.max()),
            "Mean_Cluster_Size": float(sizes.mean()),
        })
        fitted.append((silhouette, k, model, labels))

        # Evaluate recall for several numbers of nearest clusters at this same
        # user location. Recall denominator is all meters within the radius.
        centroid_distances = np.linalg.norm(
            model.cluster_centers_ - user_xy, axis=1
        )
        for cluster_count in NEAREST_CLUSTER_COUNTS:
            actual_count = min(cluster_count, k)
            chosen = np.argsort(centroid_distances)[:actual_count]
            selected_mask = np.isin(labels, chosen)
            captured_mask = true_nearby_mask & selected_mask
            captured_count = int(captured_mask.sum())
            recall = (
                captured_count / total_nearby
                if total_nearby else float("nan")
            )
            recall_rows.append({
                "K": k,
                "Nearest_Clusters_Used": actual_count,
                "Total_Meters_Within_Radius": total_nearby,
                "Nearby_Meters_Captured": captured_count,
                "Nearby_Meter_Recall": recall,
                "Dataset_Fraction_Searched": float(selected_mask.mean()),
            })

    # Choose the K with the highest silhouette score for the displayed results.
    _, best_k, best_model, best_labels = max(
        fitted, key=lambda item: item[0]
    )
    centroid_distances = np.linalg.norm(
        best_model.cluster_centers_ - user_xy, axis=1
    )
    chosen_clusters = np.argsort(centroid_distances)[
        :min(nearest_cluster_count, best_k)
    ]
    selected_mask = np.isin(best_labels, chosen_clusters)
    candidate_df = df.loc[selected_mask].copy()

    query_started = time.perf_counter()
    candidate_records = candidate_df.to_dict("records")
    candidates_with_distance = add_distances(candidate_records, user_lat, user_lon)
    nearby = [
        r for r in candidates_with_distance if r["Distance_Miles"] <= radius
    ]
    ranked = sorted(nearby, key=lambda item: item["Distance_Miles"])
    query_seconds = time.perf_counter() - query_started

    best_recall_row = next(
        row for row in recall_rows
        if row["K"] == best_k
        and row["Nearest_Clusters_Used"] == min(nearest_cluster_count, best_k)
    )

    metrics = {
        "Best_K": best_k,
        "Clusters_Searched": len(chosen_clusters),
        "Meters_In_Selected_Clusters": int(selected_mask.sum()),
        "Meters_Within_Radius": len(ranked),
        "Nearby_Meter_Recall": best_recall_row["Nearby_Meter_Recall"],
        "Training_Time_Seconds": total_fit_seconds,
        "Query_Time_Seconds": query_seconds,
        "Total_Time_Seconds": total_fit_seconds + query_seconds,
    }
    return (
        ranked,
        metrics,
        pd.DataFrame(metric_rows),
        pd.DataFrame(recall_rows),
        best_model,
        best_labels,
    )

# --------------------------------- Evaluation -----------------------------------

def make_top_results(name, rows, top_n):
    output = []
    for rank, row in enumerate(rows[:top_n], start=1):
        item = dict(row)
        item["Rank"] = rank
        item["Algorithm"] = name
        output.append(item)
    return output


def summarize(name, rows, elapsed, top_n, extra=None):
    top = rows[:top_n]
    distances = [float(r["Distance_Miles"]) for r in top]
    active_count = sum(status_priority(r) == 0 for r in top)
    summary = {
        "Algorithm": name,
        "Execution_Time_Seconds": elapsed,
        "Meters_Within_Radius": len(rows),
        "Top_N_Returned": len(top),
        "Average_Top_N_Distance_Miles": float(np.mean(distances)) if distances else np.nan,
        "Closest_Meter_Miles": min(distances) if distances else np.nan,
        "Active_Meters_In_Top_N": active_count,
    }
    if extra:
        summary.update(extra)
    return summary



# ----------------------------- 4. Scalability benchmark --------------------------

def run_scalability_benchmark(df, user_lat, user_lon, radius):
    """
    Compare all three approaches over increasing, nested dataset samples.

    The radius and starting location stay fixed. Each larger sample contains
    the records from the preceding sample, making the input-size comparison
    more consistent. Five trials are run for each size and algorithm.
    """
    available_count = len(df)
    requested_sizes = BENCHMARK_SIZES + [available_count]
    sizes = sorted({
        min(int(size), available_count)
        for size in requested_sizes
        if min(int(size), available_count) >= 2
    })

    # One deterministic shuffle makes the samples nested:
    # the 10k sample contains the same first 1k records, and so on.
    shuffled = df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

    trial_rows = []
    print("\n" + "=" * 72)
    print("SCALABILITY BENCHMARK")
    print("=" * 72)
    print(f"Fixed search radius: {radius:.2f} miles")
    print(f"Repeated trials per algorithm/input size: {BENCHMARK_TRIALS}")

    for size in sizes:
        sample_df = shuffled.iloc[:size].copy().reset_index(drop=True)
        sample_records = sample_df.to_dict("records")
        print(f"\nTesting {size:,} records...")

        for trial in range(1, BENCHMARK_TRIALS + 1):
            # Baseline: full scan + built-in sorted().
            started = time.perf_counter()
            baseline_rows, _ = baseline_rank(
                sample_records, user_lat, user_lon, radius
            )
            baseline_seconds = time.perf_counter() - started
            trial_rows.append({
                "Dataset_Size": size,
                "Trial": trial,
                "Algorithm": "Baseline",
                "Execution_Time_Seconds": baseline_seconds,
                "Meters_Within_Radius": len(baseline_rows),
                "Nearby_Meter_Recall": 1.0,
                "Dataset_Fraction_Searched": 1.0,
            })

            # Proposed: linear search + Merge Sort + Max Heap.
            started = time.perf_counter()
            proposed_rows, _ = proposed_rank(
                sample_records, user_lat, user_lon, radius
            )
            proposed_seconds = time.perf_counter() - started
            trial_rows.append({
                "Dataset_Size": size,
                "Trial": trial,
                "Algorithm": "Proposed",
                "Execution_Time_Seconds": proposed_seconds,
                "Meters_Within_Radius": len(proposed_rows),
                "Nearby_Meter_Recall": 1.0,
                "Dataset_Fraction_Searched": 1.0,
            })

            # K-Means: includes fitting the configured K values and querying
            # the selected nearest clusters, matching the existing comparison.
            try:
                _, km_metrics, _, _, _, _ = kmeans_search(
                    sample_df,
                    user_lat,
                    user_lon,
                    radius,
                    K_VALUES,
                    NEAREST_CLUSTERS_TO_SEARCH,
                )
                trial_rows.append({
                    "Dataset_Size": size,
                    "Trial": trial,
                    "Algorithm": "K-Means",
                    "Execution_Time_Seconds": km_metrics["Total_Time_Seconds"],
                    "Meters_Within_Radius": km_metrics["Meters_Within_Radius"],
                    "Nearby_Meter_Recall": km_metrics["Nearby_Meter_Recall"],
                    "Dataset_Fraction_Searched": (
                        km_metrics["Meters_In_Selected_Clusters"] / size
                    ),
                })
            except ValueError as exc:
                print(f"  K-Means skipped for {size:,} records: {exc}")

        print(f"  Finished {BENCHMARK_TRIALS} trial(s).")

    trials_df = pd.DataFrame(trial_rows)
    if trials_df.empty:
        print("No benchmark results were generated.")
        return trials_df, pd.DataFrame()

    summary_df = (
        trials_df.groupby(["Dataset_Size", "Algorithm"], as_index=False)
        .agg(
            Average_Time_Seconds=("Execution_Time_Seconds", "mean"),
            Std_Dev_Time_Seconds=("Execution_Time_Seconds", "std"),
            Min_Time_Seconds=("Execution_Time_Seconds", "min"),
            Max_Time_Seconds=("Execution_Time_Seconds", "max"),
            Average_Meters_Within_Radius=("Meters_Within_Radius", "mean"),
            Average_Nearby_Meter_Recall=("Nearby_Meter_Recall", "mean"),
            Average_Dataset_Fraction_Searched=("Dataset_Fraction_Searched", "mean"),
            Trials=("Trial", "count"),
        )
    )
    summary_df["Std_Dev_Time_Seconds"] = (
        summary_df["Std_Dev_Time_Seconds"].fillna(0)
    )

    trials_df.to_csv("scalability_trials.csv", index=False)
    summary_df.to_csv("scalability_summary.csv", index=False)

    # Runtime scalability chart.
    plt.figure(figsize=(9, 6))
    for algorithm in ["Baseline", "Proposed", "K-Means"]:
        subset = summary_df[summary_df["Algorithm"] == algorithm].sort_values(
            "Dataset_Size"
        )
        if not subset.empty:
            plt.plot(
                subset["Dataset_Size"],
                subset["Average_Time_Seconds"],
                marker="o",
                label=algorithm,
            )
    plt.xlabel("Number of dataset records")
    plt.ylabel("Average execution time (seconds)")
    plt.title(f"Algorithm Scalability ({BENCHMARK_TRIALS} Trials per Size)")
    plt.xticks(sizes, [f"{value:,}" for value in sizes], rotation=25)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("scalability_comparison.png", dpi=180)
    plt.show()
    plt.close()

    # K-Means quality/coverage chart across input sizes.
    km_summary = summary_df[summary_df["Algorithm"] == "K-Means"].sort_values(
        "Dataset_Size"
    )
    if not km_summary.empty:
        plt.figure(figsize=(9, 5))
        plt.plot(
            km_summary["Dataset_Size"],
            km_summary["Average_Nearby_Meter_Recall"] * 100,
            marker="o",
        )
        plt.xlabel("Number of dataset records")
        plt.ylabel("Average nearby-meter recall (%)")
        plt.title("K-Means Recall as Dataset Size Increases")
        plt.xticks(
            km_summary["Dataset_Size"],
            [f"{value:,}" for value in km_summary["Dataset_Size"]],
            rotation=25,
        )
        plt.ylim(0, 105)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig("scalability_kmeans_recall.png", dpi=180)
        plt.show()
        plt.close()

    print("\nSCALABILITY SUMMARY")
    print(summary_df.round(4).to_string(index=False))
    print("\nBenchmark files saved:")
    print("- scalability_trials.csv")
    print("- scalability_summary.csv")
    print("- scalability_comparison.png")
    if not km_summary.empty:
        print("- scalability_kmeans_recall.png")

    return trials_df, summary_df


def main():
    print("=" * 72)
    print("NYC PARKING METER ALGORITHM COMPARISON")
    print("=" * 72)

    csv_path = choose_csv()
    df = load_dataset(csv_path)
    print(f"\nLoaded {len(df):,} valid meter records.")

    street = input("\nEnter your street or intersection: ").strip()
    if not street:
        raise SystemExit("A starting street/intersection is required.")
    cross_street = input("Enter cross street (press Enter if not applicable): ").strip()
    borough = input(
        "Enter borough (Manhattan, Brooklyn, Queens, Bronx, Staten Island, or All): "
    ).strip() or "Manhattan"

    user_lat, user_lon = geocode_user_location(street, cross_street, borough)

    # Match the main program's borough filtering behavior.
    if borough.lower() not in {"all", "all boroughs"} and "Borough" in df.columns:
        df = df[
            df["Borough"].astype(str).str.strip().str.lower() == borough.strip().lower()
        ].copy().reset_index(drop=True)

    if df.empty:
        raise SystemExit("No valid meter records remain for the selected borough.")

    radius_text = input(f"Search radius in miles [default {DEFAULT_RADIUS_MILES}]: ").strip()
    radius = float(radius_text) if radius_text else DEFAULT_RADIUS_MILES
    if radius <= 0:
        raise SystemExit("Search radius must be greater than zero.")

    benchmark_choice = input(
        "\\nRun the scalability benchmark after the normal comparison? (y/n): "
    ).strip().lower()
    run_benchmark = benchmark_choice in {"y", "yes"}

    records = df.to_dict("records")
    print(f"\nStarting point: {user_lat:.6f}, {user_lon:.6f}")
    print(f"Borough: {borough} | Search radius: {radius:.2f} miles")
    print(f"Dataset records evaluated: {len(records):,}")
    print("\nRunning algorithms...")

    # Baseline timing excludes CSV loading and geocoding.
    start = time.perf_counter()
    baseline_rows, baseline_counts = baseline_rank(records, user_lat, user_lon, radius)
    baseline_time = time.perf_counter() - start

    # Proposed timing excludes CSV loading and geocoding.
    start = time.perf_counter()
    proposed_rows, proposed_counts = proposed_rank(records, user_lat, user_lon, radius)
    proposed_time = time.perf_counter() - start

    # K-Means reports model-training and query time separately.
    kmeans_rows, kmeans_metrics, cluster_metrics, recall_metrics, best_model, labels = kmeans_search(
        df, user_lat, user_lon, radius, K_VALUES, NEAREST_CLUSTERS_TO_SEARCH
    )

    top_results = []
    top_results += make_top_results("Baseline", baseline_rows, TOP_N)
    top_results += make_top_results("Proposed", proposed_rows, TOP_N)
    top_results += make_top_results("K-Means", kmeans_rows, TOP_N)

    summary_rows = [
        summarize("Baseline", baseline_rows, baseline_time, TOP_N, {
            "Meters_Examined": baseline_counts["Meters_Examined"],
        }),
        summarize("Proposed", proposed_rows, proposed_time, TOP_N, {
            "Meters_Examined": proposed_counts["Meters_Examined"],
        }),
        summarize("K-Means", kmeans_rows, kmeans_metrics["Total_Time_Seconds"], TOP_N, {
            "Best_K": kmeans_metrics["Best_K"],
            "Clusters_Searched": kmeans_metrics["Clusters_Searched"],
            "Meters_In_Selected_Clusters": kmeans_metrics["Meters_In_Selected_Clusters"],
            "Nearby_Meter_Recall": kmeans_metrics["Nearby_Meter_Recall"],
            "Training_Time_Seconds": kmeans_metrics["Training_Time_Seconds"],
            "Query_Time_Seconds": kmeans_metrics["Query_Time_Seconds"],
        }),
    ]

    summary_df = pd.DataFrame(summary_rows)
    results_df = pd.DataFrame(top_results)
    cluster_metrics.to_csv("comparison_kmeans_k_metrics.csv", index=False)
    recall_metrics.to_csv("comparison_kmeans_recall.csv", index=False)
    summary_df.to_csv("comparison_summary.csv", index=False)
    results_df.to_csv("comparison_top_results.csv", index=False)

    # Optional multi-size scalability experiment.
    # The normal comparison above always runs; this additional experiment is
    # performed only when the user selects yes at the prompt.
    if run_benchmark:
        benchmark_trials_df, benchmark_summary_df = run_scalability_benchmark(
            df, user_lat, user_lon, radius
        )
    else:
        print("\\nScalability benchmark skipped. Normal comparison will continue.")

    # Charts
    plt.figure(figsize=(8, 5))
    plt.bar(summary_df["Algorithm"], summary_df["Execution_Time_Seconds"])
    plt.ylabel("Seconds")
    plt.title("Algorithm Execution Time")
    plt.tight_layout()
    plt.savefig("comparison_execution_time.png", dpi=180)
    plt.show()
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.bar(
        summary_df["Algorithm"],
        summary_df["Average_Top_N_Distance_Miles"].fillna(0),
    )
    plt.ylabel("Miles")
    plt.title(f"Average Distance of Top {TOP_N} Recommendations")
    plt.tight_layout()
    plt.savefig("comparison_average_distance.png", dpi=180)
    plt.show()
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(cluster_metrics["K"], cluster_metrics["Inertia"], marker="o")
    plt.xlabel("K")
    plt.ylabel("Inertia")
    plt.title("K-Means Elbow Method")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("comparison_kmeans_elbow.png", dpi=180)
    plt.show()
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(
        cluster_metrics["K"], cluster_metrics["Silhouette_Score"], marker="o"
    )
    plt.xlabel("K")
    plt.ylabel("Silhouette Score")
    plt.title("K-Means Silhouette Scores")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("comparison_kmeans_silhouette.png", dpi=180)
    plt.show()
    plt.close()

    # Nearby-meter recall by K and number of nearest clusters searched.
    plt.figure(figsize=(9, 5))
    for cluster_count in NEAREST_CLUSTER_COUNTS:
        subset = recall_metrics[
            recall_metrics["Nearest_Clusters_Used"] == cluster_count
        ]
        if not subset.empty:
            plt.plot(
                subset["K"],
                subset["Nearby_Meter_Recall"] * 100,
                marker="o",
                label=f"{cluster_count} nearest cluster(s)",
            )
    plt.xlabel("Number of clusters (K)")
    plt.ylabel("Nearby meters captured (%)")
    plt.title("K-Means Nearby-Meter Recall by K")
    plt.xticks(K_VALUES)
    plt.ylim(0, 105)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("comparison_kmeans_recall.png", dpi=180)
    plt.show()
    plt.close()

    print("\n" + "=" * 72)
    print("SUMMARY COMPARISON")
    print("=" * 72)
    print(summary_df.round(4).to_string(index=False))

    print(f"\nTOP {TOP_N} RESULTS FROM EACH ALGORITHM")
    available = [c for c in DISPLAY_COLUMNS if c in results_df.columns]
    if not results_df.empty:
        print(results_df[available].to_string(index=False))
    else:
        print("No meters were found within the selected radius.")

    print("\nK-MEANS CLUSTER METRICS")
    print(cluster_metrics.round(4).to_string(index=False))

    print("\nK-MEANS NEARBY-METER RECALL")
    print(recall_metrics.round(4).to_string(index=False))

    print("\nFiles saved:")
    print("- comparison_summary.csv")
    print("- comparison_top_results.csv")
    print("- comparison_kmeans_k_metrics.csv")
    print("- comparison_kmeans_recall.csv")
    print("- comparison_execution_time.png")
    print("- comparison_average_distance.png")
    print("- comparison_kmeans_elbow.png")
    print("- comparison_kmeans_silhouette.png")
    print("- comparison_kmeans_recall.png")
    if run_benchmark:
        print("- scalability_trials.csv")
        print("- scalability_summary.csv")
        print("- scalability_comparison.png")
        print("- scalability_kmeans_recall.png")

    print("\nInterpretation notes:")
    print("- Baseline ranks all meters within the radius by distance alone.")
    print("- Proposed ranks active meters first, then inactive, then unknown;")
    print("  distance determines order within each status group.")
    print("- K-Means searches the selected nearest clusters and ranks the")
    print("  resulting nearby candidates by distance.")
    print("- Nearby_Meter_Recall measures what fraction of all in-radius meters")
    print("  were captured by the K-Means cluster search. The recall CSV tests")
    print("  each K value with 1, 2, 3, and 5 nearest clusters at this location.")
    print("- Active status does not mean a parking space is vacant.")


if __name__ == "__main__":
    main()
