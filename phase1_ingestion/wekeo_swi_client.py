

import os
import re
import glob
import time
import boto3
from botocore.exceptions import EndpointConnectionError
from dotenv import load_dotenv
from hda import Client, Configuration

load_dotenv(override=True)

BUCKET_NAME = os.environ["S3_BUCKET_NAME"]
CACHE_DIR = "data_cache"
os.makedirs(CACHE_DIR, exist_ok=True)

CALDER_BBOX = [-2.18, 53.68, -1.85, 53.83]
SWI_DATASET_IDS = [
    "EO:CLMS:DAT:SWI_1KM_DAILY_V1",
    "EO:CLMS:DAT:SWI_1KM_DAILY_V2",
]

wekeo_conf = Configuration(
    user=os.environ["WEKEO_USER"],
    password=os.environ["WEKEO_PASSWORD"],
)
hda_client = Client(config=wekeo_conf)
s3 = boto3.client("s3")


def flush_local_cache(max_retries: int = 5, wait_seconds: int = 15):
    """Upload any completed .nc files in data_cache/ to S3 with retry on network drops, then delete locally."""
    for local_path in glob.glob(os.path.join(CACHE_DIR, "*.nc")):
        filename = os.path.basename(local_path)
        s3_key = f"raw/swi/{filename}"

        for attempt in range(1, max_retries + 1):
            try:
                s3.upload_file(local_path, BUCKET_NAME, s3_key)
                os.remove(local_path)
                print(f"[FLUSHED TO S3] s3://{BUCKET_NAME}/{s3_key}")
                break
            except EndpointConnectionError as e:
                if attempt == max_retries:
                    raise
                print(
                    f"[NETWORK RETRY {attempt}/{max_retries}] Connection dropped ({e}). "
                    f"Retrying in {wait_seconds}s..."
                )
                time.sleep(wait_seconds)


def get_uploaded_dates() -> set[str]:
    """Read all YYYYMMDD dates already staged under raw/swi/ in S3."""
    paginator = s3.get_paginator("list_objects_v2")
    uploaded_dates = set()
    for page in paginator.paginate(Bucket=BUCKET_NAME, Prefix="raw/swi/"):
        for obj in page.get("Contents", []):
            match = re.search(r"(\d{8})", os.path.basename(obj["Key"]))
            if match:
                uploaded_dates.add(match.group(1))
    return uploaded_dates


def fetch_and_stage_swi(start_date: str, end_date: str):
    """Query WEkEO for daily 1km NetCDF SWI rasters and stream to S3 one day at a time."""
    flush_local_cache()
    uploaded_dates = get_uploaded_dates()
    print(f"Found {len(uploaded_dates)} days already staged in S3.")

    for dataset_id in SWI_DATASET_IDS:
        query = {
            "dataset_id": dataset_id,
            "bbox": CALDER_BBOX,
            "startdate": f"{start_date}T00:00:00.000Z",
            "enddate": f"{end_date}T23:59:59.999Z",
        }

        print(f"Searching {dataset_id} ({start_date} to {end_date})...")
        matches = hda_client.search(query)
        total = len(matches)
        print(f"Found {total} catalog items in {dataset_id}.")

        if total == 0:
            continue

        for i, item in enumerate(matches.results):
            item_id = item.get("id", f"scene_{i}")

            # Skip Cloud Optimized GeoTIFF (.zip) duplicates; only ingest NetCDF (.nc) scenes
            if item_id.endswith("_cog") or "_cog." in item_id:
                continue

            date_match = re.search(r"(\d{8})", item_id)
            scene_date = date_match.group(1) if date_match else None

            if scene_date and scene_date in uploaded_dates:
                print(f"[{i + 1}/{total}] Skipping (already in S3): {item_id}")
                continue

            print(f"[{i + 1}/{total}] Downloading NetCDF {item_id}...")
            matches[i].download(download_dir=CACHE_DIR)
            flush_local_cache()

            if scene_date:
                uploaded_dates.add(scene_date)


if __name__ == "__main__":
    DATE_CHUNKS = [
        # ("2019-09-03", "2020-09-30"),  # Batch 1 (~394 days, includes 120-day lookback)
        # ("2020-10-01", "2021-10-31"),  # Batch 2 (~396 days)
        # ("2021-11-01", "2022-11-30"),  # Batch 3 (~395 days)
        # ("2022-12-01", "2023-12-31"),  # Batch 4 (~396 days)
        ("2024-01-01", "2024-12-31"),  # Batch 5 (~366 days)
    ]

    for chunk_start, chunk_end in DATE_CHUNKS:
        fetch_and_stage_swi(chunk_start, chunk_end)