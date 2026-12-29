#!/usr/bin/env python3
"""Build read-only geonames_cities5000.db.gz with B-Tree grid index and uncompressed SHA-256.

Does NOT download any external archives on its own. Provide local paths extracted from:
  - cities5000.zip (cities5000.txt)
  - admin1CodesASCII.txt
  - countryInfo.txt
GeoNames data license: CC BY 4.0 (https://www.geonames.org/).
"""

import argparse
import gzip
import hashlib
import math
import os
import shutil
import sqlite3
import tempfile


def clamp_lat_bucket(lat: float) -> int:
    val = int(math.floor(lat * 2.0))
    return max(-180, min(179, val))


def clamp_lon_bucket(lon: float) -> int:
    val = int(math.floor(lon * 2.0))
    return max(-360, min(359, val))


def load_admin1_map(path: str) -> dict:
    admin1 = {}
    if not path:
        return admin1
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) >= 2:
                admin1[parts[0]] = parts[1]
    return admin1


def load_country_map(path: str) -> dict:
    countries = {}
    if not path:
        return countries
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) >= 5:
                countries[parts[0]] = parts[4]
    return countries


def build_db(cities_path: str, admin1_path: str, countries_path: str, output_gz: str, sha256_output: str = "") -> str:
    admin1_map = load_admin1_map(admin1_path)
    country_map = load_country_map(countries_path)

    with tempfile.TemporaryDirectory() as tmp:
        raw_db_path = os.path.join(tmp, "geonames_cities5000.db")
        conn = sqlite3.connect(raw_db_path)
        try:
            conn.execute("PRAGMA page_size = 4096")
            conn.execute("PRAGMA journal_mode = DELETE")
            conn.execute(
                """
                CREATE TABLE cities (
                    geoname_id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    ascii_name TEXT NOT NULL,
                    admin1_name TEXT,
                    country_code TEXT NOT NULL,
                    country_name TEXT NOT NULL,
                    lat REAL NOT NULL,
                    lon REAL NOT NULL,
                    population INTEGER NOT NULL,
                    lat_bucket INTEGER NOT NULL,
                    lon_bucket INTEGER NOT NULL
                )
                """
            )

            rows = []
            with open(cities_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.rstrip("\r\n")
                    if not line:
                        continue
                    cols = line.split("\t")
                    if len(cols) < 15:
                        continue
                    geoname_id = int(cols[0])
                    name = cols[1]
                    ascii_name = cols[2]
                    lat = float(cols[4])
                    lon = float(cols[5])
                    country_code = cols[8]
                    admin1_code = cols[10]
                    population = int(cols[14]) if cols[14] else 0

                    admin1_name = admin1_map.get(f"{country_code}.{admin1_code}") if admin1_code else None
                    country_name = country_map.get(country_code, country_code)
                    lat_bucket = clamp_lat_bucket(lat)
                    lon_bucket = clamp_lon_bucket(lon)
                    rows.append((
                        geoname_id,
                        name,
                        ascii_name,
                        admin1_name,
                        country_code,
                        country_name,
                        lat,
                        lon,
                        population,
                        lat_bucket,
                        lon_bucket,
                    ))

            conn.executemany(
                """
                INSERT INTO cities (
                    geoname_id, name, ascii_name, admin1_name,
                    country_code, country_name, lat, lon,
                    population, lat_bucket, lon_bucket
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            conn.execute("CREATE INDEX idx_cities_grid ON cities(lat_bucket, lon_bucket)")
            conn.commit()
            conn.execute("VACUUM")
        finally:
            conn.close()

        sha = hashlib.sha256()
        with open(raw_db_path, "rb") as raw_in:
            for chunk in iter(lambda: raw_in.read(1024 * 1024), b""):
                sha.update(chunk)
        sha_hex = sha.hexdigest()
        uncompressed_bytes = os.path.getsize(raw_db_path)

        os.makedirs(os.path.dirname(os.path.abspath(output_gz)), exist_ok=True)
        with open(raw_db_path, "rb") as raw_in, open(output_gz, "wb") as raw_out, gzip.GzipFile(filename="", mode="wb", fileobj=raw_out, mtime=0) as gz_out:
            shutil.copyfileobj(raw_in, gz_out)
        compressed_bytes = os.path.getsize(output_gz)

        if sha256_output:
            os.makedirs(os.path.dirname(os.path.abspath(sha256_output)), exist_ok=True)
            with open(sha256_output, "w", encoding="utf-8", newline="\n") as f:
                f.write(f"{sha_hex}  geonames_cities5000.db\n")

        print(f"Rows: {len(rows)}")
        print(f"Uncompressed bytes: {uncompressed_bytes}")
        print(f"Compressed bytes: {compressed_bytes}")
        print(f"Uncompressed SHA-256: {sha_hex}")
        return sha_hex


def main() -> None:
    parser = argparse.ArgumentParser(description="Build offline geonames_cities5000.db.gz SQLite grid database.")
    parser.add_argument("--cities", required=True, help="Path to local cities5000.txt")
    parser.add_argument("--admin1", default="", help="Path to local admin1CodesASCII.txt")
    parser.add_argument("--countries", default="", help="Path to local countryInfo.txt")
    parser.add_argument("--output", required=True, help="Output .db.gz path")
    parser.add_argument("--sha256-output", default="", help="Optional path to write uncompressed SHA-256 checksum")
    args = parser.parse_args()
    build_db(args.cities, args.admin1, args.countries, args.output, args.sha256_output)


if __name__ == "__main__":
    main()
