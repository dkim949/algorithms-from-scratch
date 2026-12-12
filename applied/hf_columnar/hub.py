"""Read one public Hub split with separate pins for the card and conversion."""

import hashlib
import json
from urllib.request import urlopen

HUB = "https://huggingface.co"
DATASET = "SIH/palmer-penguins"
SOURCE = "e13dbb8b1feeec1416b0a3d949e2fa38ab74975a"
CONVERSION = "20bd3089d23e645f4b09b06e6dba2e55d8dabd50"
SHARD = "default/train/0000.parquet"
SIZE = 7_323
SHA256 = "b89006555839f7b47e8045e57104aafafa1f84330012c8d380df01ff0a665b6e"


def _read(url: str, limit: int) -> bytes:
    with urlopen(url, timeout=15) as response:
        if response.status != 200:
            raise ValueError(f"Unexpected Hub response status {response.status}")
        return response.read(limit)


def _metadata(revision: str) -> dict:
    url = f"{HUB}/api/datasets/{DATASET}/revision/{revision}?blobs=true"
    limit = 32 * 1024
    raw = _read(url, limit)
    if len(raw) == limit:
        raise ValueError("Hub metadata reached the 32 KiB read limit")
    info = json.loads(raw)
    if info["id"] != DATASET or info["sha"] != revision:
        raise ValueError("Unexpected dataset or revision")
    if info["private"] is not False or info["gated"] is not False or info["disabled"] is not False:
        raise ValueError("Expected a public, ungated dataset")
    return info


def fetch() -> bytes:
    """Print the provenance and return the verified train split in memory."""
    source = _metadata(SOURCE)
    license_id = source["cardData"]["license"]
    if license_id != "cc0-1.0":
        raise ValueError("Unexpected dataset card license")

    conversion = _metadata(CONVERSION)
    shards = [f for f in conversion["siblings"] if f["rfilename"].startswith("default/train/")]
    if len(shards) != 1 or shards[0]["rfilename"] != SHARD:
        raise ValueError("Expected a single pinned train shard")
    shard = shards[0]
    if shard["size"] != SIZE or shard["lfs"]["size"] != SIZE or shard["lfs"]["sha256"] != SHA256:
        raise ValueError("Unexpected Parquet size or SHA-256 in Hub metadata")

    url = f"{HUB}/datasets/{DATASET}/resolve/{CONVERSION}/{SHARD}"
    data = _read(url, SIZE + 1)  # One extra byte detects an oversized response.
    if len(data) != SIZE or hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Downloaded bytes do not match the pinned Parquet file")

    print(f"{DATASET}  card license {license_id}")
    print(f"Source      {SOURCE}  {source['lastModified']}")
    print(f"Conversion  {CONVERSION}  {conversion['lastModified']}")
    print(f"{SHARD}  {len(data):,} bytes  SHA-256 {SHA256}")
    return data
