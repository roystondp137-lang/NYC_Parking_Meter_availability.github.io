"""
NYC Parking Meter Ranking

Select a parking-meter CSV file, enter a street/intersection, and rank nearby
meters using Linear Search, Merge Sort, and a custom Max Heap.

Required CSV columns:
    Status, Latitude, Longitude

Optional display/filter columns may include:
    Borough, On_Street, Side_of_Street, From_Street, To_Street,
    Meter_Hours, Meter Number

Install the geocoding dependency:
    python -m pip install geopy
"""

import csv
import math


# ---------------------------------------------------------------------------
# CSV loading
# ---------------------------------------------------------------------------

def choose_csv_file():
    """Open a file picker so the user does not need to type a CSV path."""
    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError as exc:
        raise RuntimeError(
            "Python's tkinter module is required to open the CSV file picker."
        ) from exc

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)

    print("Please select your parking meter CSV file in the file window...")
    path = filedialog.askopenfilename(
        title="Select NYC Parking Meter CSV",
        filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
    )
    root.destroy()

    if not path:
        print("No file selected. Exiting.")
        return None

    print(f"\nSelected file: {path.split('/')[-1].split(chr(92))[-1]}")
    return path


def load_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError("The CSV file has no header row.")

        required = {"Status", "Latitude", "Longitude"}
        missing = required - set(reader.fieldnames)
        if missing:
            raise ValueError(
                "CSV is missing required columns: " + ", ".join(sorted(missing))
            )

        records = []
        for row in reader:
            try:
                lat = float(row["Latitude"])
                lon = float(row["Longitude"])
            except (TypeError, ValueError):
                continue

            if not (-90 <= lat <= 90 and -180 <= lon <= 180):
                continue

            row["Latitude"] = lat
            row["Longitude"] = lon
            records.append(row)

    if not records:
        raise ValueError("No rows with valid latitude/longitude were found.")
    return records


# ---------------------------------------------------------------------------
# Core algorithms
# ---------------------------------------------------------------------------

def haversine_miles(lat1, lon1, lat2, lon2):
    radius = 3958.7613
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = (
        math.sin(dp / 2) ** 2
        + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    )
    return 2 * radius * math.asin(math.sqrt(a))


def linear_search(records, user_lat, user_lon, radius_miles):
    """Scan the records and return meters within the selected radius."""
    found = []
    for record in records:
        distance = haversine_miles(
            user_lat, user_lon, record["Latitude"], record["Longitude"]
        )
        if distance <= radius_miles:
            item = dict(record)
            item["Distance_Miles"] = round(distance, 4)
            found.append(item)
    return found


def merge_sort(records):
    """Merge-sort records by distance, closest first."""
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


def status_priority(record):
    """Operational status priority; this does NOT indicate an open parking space."""
    status = str(record.get("Status", "")).strip().lower()
    if status in {"active", "a", "1"}:
        return 0
    if status in {"inactive", "i", "0"}:
        return 1
    return 2


class MaxHeap:
    """Custom max-heap used to merge the sorted status groups by priority."""

    def __init__(self):
        self.data = []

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

    def _key(self, heap_item):
        priority, record = heap_item
        # Higher status priority in the desired ranking, then shorter distance.
        return (-priority, -record["Distance_Miles"])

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


def rank_meters(records, user_lat, user_lon, radius_miles=0.25):
    """
    Rank meters:
      1. Active meters, nearest first
      2. Inactive meters, nearest first
      3. Unknown statuses, nearest first

    Linear Search finds nearby meters. Merge Sort orders each status group.
    The Max Heap merges those sorted groups in status-priority order.
    """
    nearby = linear_search(records, user_lat, user_lon, radius_miles)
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

    return ranked


# ---------------------------------------------------------------------------
# Geocoding: Photon first, Nominatim as a backup
# ---------------------------------------------------------------------------

def find_location(street, cross_street="", borough="Manhattan"):
    """
    Convert a street/intersection into coordinates.

    Uses Photon first and Nominatim if Photon is unavailable or times out.
    Both requests have a longer timeout to be more tolerant of slow responses.
    """
    try:
        from geopy.geocoders import Photon, Nominatim
        from geopy.exc import GeocoderTimedOut, GeocoderUnavailable, GeocoderServiceError
    except ImportError as exc:
        raise RuntimeError(
            "Geopy is required for street searches. Install it in this "
            "PyCharm interpreter with: python -m pip install geopy"
        ) from exc

    timeout_seconds = 20
    photon = Photon(
        user_agent="nyc_parking_meter_locator_cli",
        timeout=timeout_seconds
    )
    nominatim = Nominatim(
        user_agent="nyc_parking_meter_locator_cli",
        timeout=timeout_seconds
    )

    borough_text = "" if borough.lower() in {"all", "all boroughs"} else borough

    if cross_street:
        queries = [
            f"{street} & {cross_street}, {borough_text}, New York, USA",
            f"{street} and {cross_street}, {borough_text}, New York, USA",
            f"Intersection of {street} and {cross_street}, {borough_text}, New York, USA",
        ]
    else:
        queries = [f"{street}, {borough_text}, New York, USA"]

    services = [
        ("Photon", photon),
        ("Nominatim fallback", nominatim),
    ]

    for service_name, geocoder in services:
        service_had_error = False

        for query in queries:
            print(f"Looking up location ({service_name}): {query}")
            try:
                result = geocoder.geocode(query, exactly_one=True)
            except (GeocoderTimedOut, GeocoderUnavailable, GeocoderServiceError) as error:
                print(f"{service_name} did not respond: {error}")
                service_had_error = True
                break
            except Exception as error:
                print(f"{service_name} lookup error: {error}")
                service_had_error = True
                break

            if result:
                print(f"Location found using {service_name}: {result.address}")
                return result.latitude, result.longitude

        if service_had_error:
            print(f"Trying the next geocoding service...")

    raise RuntimeError(
        "Neither Photon nor Nominatim could complete the location search. "
        "Check your internet connection and try again."
    )


# ---------------------------------------------------------------------------
# Results display
# ---------------------------------------------------------------------------

def format_table(rows, columns):
    if not rows:
        print("No meter records to display.")
        return

    headers = [label for _, label in columns]
    values = []

    for row in rows:
        current = []
        for key, _ in columns:
            value = row.get(key, "")
            if key == "Distance_Miles":
                try:
                    value = f"{float(value):.4f}"
                except (TypeError, ValueError):
                    value = ""
            current.append(str(value) if value is not None else "")
        values.append(current)

    widths = []
    for index, header in enumerate(headers):
        max_value = max(
            (len(row[index]) for row in values),
            default=0
        )
        widths.append(min(max(len(header), max_value), 34))

    def trim(value, width):
        value = str(value)
        return value if len(value) <= width else value[:width - 1] + "…"

    header_line = "  ".join(
        trim(header, widths[i]).ljust(widths[i])
        for i, header in enumerate(headers)
    )
    separator = "-" * len(header_line)

    print("\nRANKED PARKING METER LOCATIONS")
    print(separator)
    print("Rank  " + header_line)
    print(separator)

    for rank, row in enumerate(values, start=1):
        line = "  ".join(
            trim(row[i], widths[i]).ljust(widths[i])
            for i in range(len(headers))
        )
        print(f"{rank:<5} {line}")


# ---------------------------------------------------------------------------
# Main program
# ---------------------------------------------------------------------------

def main():
    csv_path = choose_csv_file()
    if not csv_path:
        return

    print("\nLoading parking meter dataset...")
    records = load_csv(csv_path)
    print(f"Loaded {len(records):,} parking meter records.")

    street = input("\nEnter a street name: ").strip()
    if not street:
        print("A street name is required.")
        return

    cross_street = input(
        "Enter a cross street (or press Enter to skip): "
    ).strip()

    borough = input("Enter borough [Manhattan]: ").strip() or "Manhattan"

    radius_text = input("Search radius in miles [0.25]: ").strip()
    try:
        radius = float(radius_text) if radius_text else 0.25
        if radius <= 0:
            raise ValueError
    except ValueError:
        print("Radius must be a number greater than zero.")
        return

    limit_text = input("Maximum results to display [25]: ").strip()
    try:
        limit = int(limit_text) if limit_text else 25
        if limit <= 0:
            raise ValueError
    except ValueError:
        print("Maximum results must be a positive whole number.")
        return

    try:
        user_lat, user_lon = find_location(street, cross_street, borough)
    except (RuntimeError, ValueError) as error:
        print(f"\nLocation search failed: {error}")
        return

    if borough.lower() not in {"all", "all boroughs"}:
        records = [
            row for row in records
            if str(row.get("Borough", "")).strip().lower() == borough.strip().lower()
        ]

    ranked = rank_meters(records, user_lat, user_lon, radius)

    active = sum(status_priority(row) == 0 for row in ranked)
    inactive = sum(status_priority(row) == 1 for row in ranked)
    unknown = sum(status_priority(row) == 2 for row in ranked)

    print(f"\nFound {len(ranked):,} meter records within {radius:.2f} miles.")
    print(f"Active: {active} | Inactive: {inactive} | Unknown: {unknown}")

    columns = [
        ("Status", "Status"),
        ("Distance_Miles", "Distance(mi)"),
        ("Borough", "Borough"),
        ("On_Street", "Street"),
        ("Meter Number", "Meter Number"),
    ]
    format_table(ranked[:limit], columns)

    print(
        "\nNote: Status describes meter operational status, "
        "not whether a parking space is vacant."
    )


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as error:
        print(f"\nFile error: {error}")
    except ValueError as error:
        print(f"\nData error: {error}")
