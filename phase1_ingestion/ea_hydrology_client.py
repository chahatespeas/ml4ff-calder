import os
import requests
import boto3
from dotenv import load_dotenv

load_dotenv()

BASE_URL = "https://environment.data.gov.uk/hydrology"
BUCKET_NAME = os.environ["S3_BUCKET_NAME"]
HEADERS = {"User-Agent": "ML4FF-Calder-Capstone/1.0"}  # Recommended by EA fair-use policy

s3 = boto3.client("s3")


def discover_calder_measures():
    """Find 15-minute rainfall and water level measures along the River Calder."""
    resp = requests.get(
        f"{BASE_URL}/id/stations.json",
        params={"riverName": "River Calder", "_limit": 100},
        headers=HEADERS,
    ).json()

    targets = []
    for station in resp.get("items", []):
        guid = station["notation"]
        label = station.get("label", guid)

        measures = requests.get(
            f"{BASE_URL}/id/stations/{guid}/measures.json",
            headers=HEADERS,
        ).json().get("items", [])

        for m in measures:
            # Filter specifically for 15-minute (900s) rainfall and waterLevel series
            if m.get("period") == 900 and m.get("parameter") in ("rainfall", "level"):
                targets.append({
                    "station": label,
                    "parameter": m["parameter"],
                    "measure_id": m["notation"],
                })
                print(f"[FOUND] {label} | {m['parameter']} -> {m['notation']}")

    return targets


def download_and_upload_csv(measure_id: str, start_date: str, end_date: str):
    """Download historical CSV for a measure and upload directly to S3 Pipe 1."""
    url = f"{BASE_URL}/id/measures/{measure_id}/readings.csv"
    params = {
        "mineq-date": start_date,
        "maxeq-date": end_date,
        "_limit": 500000,  # ~5+ years of 15-min rows (~35,040 rows/year)
    }

    print(f"Downloading {measure_id} ({start_date} to {end_date})...")
    resp = requests.get(url, params=params, headers=HEADERS)
    resp.raise_for_status()

    s3_key = f"raw/ea_gauges/{measure_id}_{start_date}_to_{end_date}.csv"
    s3.put_object(Bucket=BUCKET_NAME, Key=s3_key, Body=resp.content)
    print(f"[S3 UPLOADED] s3://{BUCKET_NAME}/{s3_key} ({len(resp.content) / 1024:.1f} KB)")


if __name__ == "__main__":
    # 1. Discover available 15-min measures in the Calder catchment
    calder_measures = discover_calder_measures()

    # 2. Pull historical archives (adjust date window to your target multi-year period)
    START_DATE = "2020-01-01"
    END_DATE = "2024-12-31"

    for item in calder_measures:
        download_and_upload_csv(item["measure_id"], START_DATE, END_DATE)