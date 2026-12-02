"""
NYC Parking Meter Baseline
--------------------------
A simple brute-force baseline for comparison with the proposed parking-meter
algorithm and the K-Means implementation.

Method:
1. Load the NYC parking meter CSV.
2. Ask for a street/intersection and borough (no manual latitude/longitude).
3. Geocode that location.
4. Calculate the distance to EVERY valid meter using the Haversine formula.
5. Rank every meter with Python's built-in sorted() function.
6. Display the nearest meters and their restrictions.

Install dependencies:
    pip install pandas geopy

Run:
    python baseline.py

This intentionally does NOT use K-Means, Merge Sort, or a Max Heap.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pandas as pd
from geopy.geocoders import Photon, Nominatim


CSV_FILENAME = "Parking_Meters_Locations_and_Status_20261126.csv"
DEFAULT_RADIUS_MILES = 0.25
DEFAULT_RESULT_LIMIT = 30

# Keep the same useful fields shown by the main project.
DISPLAY_COLUMNS = [
    "Distance_Miles",
    "Status",
    "Borough",
    "On_Street",
    "Side_of_Street",
    "From_Street",
    "To_Street",
    "Meter Number",
    "Meter_Hours",
    "Latitude",
    "Longitude",
]


def choose_csv() -> str:
    """
    Select a CSV already uploaded to the Colab runtime.
    Upload it first in a separate notebook cell with:
        from google.colab import files
        uploaded = files.upload()
    """
    csv_files = sorted(
        p for p in Path(".").glob("*.csv")
        if p.is_file() and p.name != "baseline_results.csv"
    )

    if len(csv_files) == 1:
        print(f"\nUsing uploaded CSV: {csv_files[0].name}")
        return str(csv_files[0])

    if len(csv_files) > 1:
        print("\nCSV files found:")
        for i, file_path in enumerate(csv_files, start=1):
            print(f"{i}. {file_path.name}")
        choice = input("Select CSV number: ").strip()
        try:
            selected = csv_files[int(choice) - 1]
        except (ValueError, IndexError):
            raise SystemExit("Invalid CSV selection.")
        return str(selected)

    path = input(
        "\nNo CSV found. Enter the CSV file path (or upload it in a separate Colab cell): "
    ).strip()
    if not path or not Path(path).is_file():
        raise SystemExit("CSV file not found. Upload the dataset first, then rerun.")
    return path


def load_csv(path: str) -> pd.DataFrame:
    """Load and validate the meter dataset."""
    df = pd.read_csv(path, low_memory=False)

    required = {"Latitude", "Longitude"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            "The selected CSV is missing required coordinate columns: "
            + ", ".join(sorted(missing))
        )

    df["Latitude"] = pd.to_numeric(df["Latitude"], errors="coerce")
    df["Longitude"] = pd.to_numeric(df["Longitude"], errors="coerce")
    df = df.dropna(subset=["Latitude", "Longitude"]).copy()
    return df


def geocode_user_location(street_or_intersection: str, borough: str) -> tuple[float, float]:
    """
    Convert a street/intersection and borough into coordinates.
    Uses Photon first, then Nominatim as a fallback.
    """
    query = f"{street_or_intersection}, {borough}, New York City, NY"

    photon = Photon(user_agent="nyc_parking_meter_baseline")
    result = photon.geocode(query, timeout=15)

    if result is None:
        nominatim = Nominatim(user_agent="nyc_parking_meter_baseline")
        result = nominatim.geocode(query, timeout=15)

    if result is None:
        raise ValueError(
            "Could not find that location. Try a clearer intersection or street name."
        )

    return float(result.latitude), float(result.longitude)


def haversine_miles(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in miles between two latitude/longitude points."""
    earth_radius_miles = 3958.7613

    lat1, lon1, lat2, lon2 = map(math.radians, (lat1, lon1, lat2, lon2))
    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    )
    return 2 * earth_radius_miles * math.asin(math.sqrt(a))


def baseline_rank(
    meters: pd.DataFrame,
    user_latitude: float,
    user_longitude: float,
    radius_miles: float = DEFAULT_RADIUS_MILES,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Brute-force baseline:
    calculate distance for every meter, then use built-in sorted().

    Returns the ranked results within the selected radius and simple
    counters useful for benchmarking.
    """
    records = meters.to_dict("records")
    distances = []
    distance_calculations = 0

    # Deliberately examine every meter: this is the baseline's linear scan.
    for row_index, row in enumerate(records):
        lat = row.get("Latitude")
        lon = row.get("Longitude")

        if pd.isna(lat) or pd.isna(lon):
            continue

        distance = haversine_miles(
            user_latitude, user_longitude, float(lat), float(lon)
        )
        distance_calculations += 1

        if distance <= radius_miles:
            row_copy = dict(row)
            row_copy["Distance_Miles"] = distance
            distances.append(row_copy)

    # Python's built-in sorting is intentional for the baseline.
    ranked_records = sorted(distances, key=lambda item: item["Distance_Miles"])

    results = pd.DataFrame(ranked_records)
    metrics = {
        "meters_in_dataset": len(meters),
        "meters_examined": len(records),
        "distance_calculations": distance_calculations,
        "meters_within_radius": len(results),
        "sorting_method": "Python built-in sorted()",
    }
    return results, metrics


def display_results(
    results: pd.DataFrame,
    metrics: dict[str, Any],
    radius_miles: float,
    result_limit: int = DEFAULT_RESULT_LIMIT,
) -> None:
    print("\n" + "=" * 72)
    print("NYC PARKING METER BASELINE — CLOSEST METERS")
    print("=" * 72)
    print(f"Search radius: {radius_miles:.2f} miles")
    print(f"Meters in dataset: {metrics['meters_in_dataset']:,}")
    print(f"Meters examined: {metrics['meters_examined']:,}")
    print(f"Distance calculations: {metrics['distance_calculations']:,}")
    print(f"Meters within radius: {metrics['meters_within_radius']:,}")
    print(f"Sorting: {metrics['sorting_method']}")

    if results.empty:
        print("\nNo meters were found within that radius.")
        return

    available_columns = [c for c in DISPLAY_COLUMNS if c in results.columns]
    print(f"\nShowing the {min(result_limit, len(results))} closest meters:\n")
    print(results[available_columns].head(result_limit).to_string(index=False))


def main() -> None:
    print("NYC Parking Meter Baseline")
    print("--------------------------")

    csv_path = choose_csv()
    meters = load_csv(csv_path)
    print(f"\nLoaded {len(meters):,} meters.")

    street_or_intersection = input(
        "\nEnter your street or intersection (example: Broadway and W 34th St): "
    ).strip()
    if not street_or_intersection:
        raise SystemExit("A street or intersection is required.")

    borough = input(
        "Enter borough (Manhattan, Brooklyn, Queens, Bronx, or Staten Island): "
    ).strip()
    if not borough:
        raise SystemExit("A borough is required.")

    try:
        user_lat, user_lon = geocode_user_location(street_or_intersection, borough)
    except Exception as exc:
        raise SystemExit(f"\nLocation lookup failed: {exc}") from exc

    print(f"\nLocation found: {user_lat:.6f}, {user_lon:.6f}")

    radius_text = input(
        f"Search radius in miles [default {DEFAULT_RADIUS_MILES}]: "
    ).strip()
    radius = float(radius_text) if radius_text else DEFAULT_RADIUS_MILES
    if radius <= 0:
        raise SystemExit("Search radius must be greater than zero.")

    results, metrics = baseline_rank(meters, user_lat, user_lon, radius)
    display_results(results, metrics, radius)

    # Save the complete ranked result set for later comparison.
    output_path = "baseline_results.csv"
    results.to_csv(output_path, index=False)
    print(f"\nFull ranked results saved to: {output_path}")


if __name__ == "__main__":
    main()
