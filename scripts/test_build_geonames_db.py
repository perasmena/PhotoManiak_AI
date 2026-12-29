import gzip
import hashlib
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest


SCRIPT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "build_geonames_db.py")


class BuildGeoNamesDbTest(unittest.TestCase):
    def test_builds_schema_and_clamps_extreme_buckets(self):
        with tempfile.TemporaryDirectory() as tmp:
            cities_txt = os.path.join(tmp, "cities5000.txt")
            admin1_txt = os.path.join(tmp, "admin1CodesASCII.txt")
            country_txt = os.path.join(tmp, "countryInfo.txt")
            out_gz = os.path.join(tmp, "geonames_cities5000.db.gz")
            out_sha = os.path.join(tmp, "geonames_cities5000.db.sha256")

            # 5-row TSV matching GeoNames cities5000 column layout (19 tab-separated cols)
            rows = [
                # geoname_id, name, asciiname, alt, lat, lon, fclass, fcode, cc, cc2, a1, a2, a3, a4, pop, elev, dem, tz, mod
                ("1", "North Pole Test", "North Pole Test", "", "90.0", "180.0", "P", "PPL", "ZZ", "", "01", "", "", "", "5001", "", "", "UTC", "2026-01-01"),
                ("2", "South Pole Test", "South Pole Test", "", "-90.0", "-180.0", "P", "PPL", "ZZ", "", "01", "", "", "", "5002", "", "", "UTC", "2026-01-01"),
                ("3", "Savusavu", "Savusavu", "", "-16.7789", "179.3331", "P", "PPL", "FJ", "", "03", "", "", "", "7000", "", "", "Pacific/Fiji", "2026-01-01"),
                ("4", "Troms\u00f8", "Tromso", "", "69.6492", "18.9553", "P", "PPLA", "NO", "", "54", "", "", "", "76000", "", "", "Europe/Oslo", "2026-01-01"),
                ("5", "Paris", "Paris", "", "48.85341", "2.3488", "P", "PPLC", "FR", "", "11", "", "", "", "2138551", "", "", "Europe/Paris", "2026-01-01"),
            ]
            with open(cities_txt, "w", encoding="utf-8", newline="\n") as f:
                for r in rows:
                    f.write("\t".join(r) + "\n")

            with open(admin1_txt, "w", encoding="utf-8", newline="\n") as f:
                f.write("FJ.03\tNorthern\tNorthern\t100\n")
                f.write("NO.54\tTroms og Finnmark\tTroms og Finnmark\t200\n")
                f.write("FR.11\t\u00cele-de-France\tIle-de-France\t300\n")

            with open(country_txt, "w", encoding="utf-8", newline="\n") as f:
                f.write("#ISO\tISO3\tISO-Numeric\tfips\tCountry\n")
                f.write("FJ\tFJI\t242\tFJ\tFiji\n")
                f.write("NO\tNOR\t578\tNO\tNorway\n")
                f.write("FR\tFRA\t250\tFR\tFrance\n")
                f.write("ZZ\tZZZ\t999\tZZ\tTestland\n")

            proc = subprocess.run(
                [
                    sys.executable,
                    SCRIPT_PATH,
                    "--cities", cities_txt,
                    "--admin1", admin1_txt,
                    "--countries", country_txt,
                    "--output", out_gz,
                    "--sha256-output", out_sha,
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")
            self.assertTrue(os.path.isfile(out_gz))
            self.assertTrue(os.path.isfile(out_sha))

            with gzip.open(out_gz, "rb") as gz:
                db_bytes = gz.read()
            expected_sha = hashlib.sha256(db_bytes).hexdigest()
            with open(out_sha, "r", encoding="utf-8") as f:
                recorded_sha = f.read().strip().split()[0]
            self.assertEqual(recorded_sha, expected_sha)

            db_path = os.path.join(tmp, "extracted.db")
            with open(db_path, "wb") as f:
                f.write(db_bytes)

            conn = sqlite3.connect(db_path)
            try:
                cur = conn.cursor()
                # Check schema columns
                cur.execute("PRAGMA table_info(cities)")
                cols = [row[1] for row in cur.fetchall()]
                self.assertEqual(
                    cols,
                    [
                        "geoname_id", "name", "ascii_name", "admin1_name",
                        "country_code", "country_name", "lat", "lon",
                        "population", "lat_bucket", "lon_bucket",
                    ],
                )
                # Check grid index exists
                cur.execute("SELECT name FROM sqlite_master WHERE type='index' AND name='idx_cities_grid'")
                self.assertIsNotNone(cur.fetchone())

                # Check clamping at lat=90, lon=180 and lat=-90, lon=-180
                cur.execute("SELECT geoname_id, lat_bucket, lon_bucket, country_name, admin1_name FROM cities ORDER BY geoname_id")
                data = {row[0]: row for row in cur.fetchall()}
                self.assertEqual(len(data), 5)
                self.assertEqual((data[1][1], data[1][2]), (179, 359))
                self.assertEqual((data[2][1], data[2][2]), (-180, -360))
                self.assertEqual((data[3][1], data[3][2]), (-34, 358))
                self.assertEqual(data[3][3], "Fiji")
                self.assertEqual(data[3][4], "Northern")
                self.assertEqual(data[4][3], "Norway")
                self.assertEqual(data[5][3], "France")
            finally:
                conn.close()


if __name__ == "__main__":
    unittest.main()
