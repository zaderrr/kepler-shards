import os
import sys
import argparse
import glob
import shutil
import time
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


def process_star_fits(star_dir):
    from astropy.io import fits

    fits_files = sorted(glob.glob(os.path.join(star_dir, "*_llc.fits")))
    if not fits_files:
        return None, None

    all_time = []
    all_flux = []

    for fpath in fits_files:
        try:
            with fits.open(fpath, memmap=True) as hdul:
                data = hdul[1].data
                t = np.array(data['TIME'], dtype=np.float64)
                f = np.array(data['PDCSAP_FLUX'], dtype=np.float32)
                q = np.array(data['SAP_QUALITY'], dtype=np.int32)

                good = ~np.isnan(t) & ~np.isnan(f) & (q == 0)
                all_time.append(t[good])
                all_flux.append(f[good])
        except Exception:
            continue

    if not all_time:
        return None, None

    time_arr = np.concatenate(all_time)
    flux_arr = np.concatenate(all_flux)

    sort_idx = np.argsort(time_arr)
    time_arr = time_arr[sort_idx]
    flux_arr = flux_arr[sort_idx]

    _, unique_idx = np.unique(time_arr, return_index=True)
    time_arr = time_arr[unique_idx]
    flux_arr = flux_arr[unique_idx]

    if len(flux_arr) < 100:
        return None, None

    median = np.median(flux_arr)
    if median <= 0:
        return None, None

    return time_arr, flux_arr / median


SCHEMA_FIELDS = [
    ('target_id', pa.int64()),
    ('flux', pa.list_(pa.float32())),
    ('time', pa.list_(pa.float64())),
    ('n_points', pa.int32()),
    ('duration_days', pa.float64()),
]


class ShardWriter:
    def __init__(self, output_dir, pool_name):
        self.output_dir = os.path.join(output_dir, pool_name)
        self.pool_name = pool_name
        self.records = []
        self.total_stars = 0
        self.shard_idx = 0

        os.makedirs(self.output_dir, exist_ok=True)

        # Resume: scan existing shards for already-processed IDs
        self.processed_ids = set()
        existing = sorted(glob.glob(
            os.path.join(self.output_dir, f"{pool_name}-*.parquet")
        ))

        if existing:
            print(f"  Found {len(existing)} existing shards, scanning for resume...")
            for path in existing:
                try:
                    ids = pq.read_table(path, columns=['target_id']).column('target_id').to_pylist()
                    self.processed_ids.update(ids)
                except Exception as e:
                    print(f"  WARNING: Could not read {path}: {e}")

            last_num = int(os.path.basename(existing[-1]).split('-')[-1].split('.')[0])
            self.shard_idx = last_num + 1
            print(f"  Resuming from shard {self.shard_idx}, {len(self.processed_ids)} stars done")

    def add(self, record):
        self.records.append(record)
        self.total_stars += 1
        self.processed_ids.add(record['target_id'])
        if len(self.records) >= 500:
            self.flush()

    def flush(self):
        if not self.records:
            return

        param_keys = [k for k in self.records[0] if k not in dict(SCHEMA_FIELDS)]

        fields = SCHEMA_FIELDS + [(k, pa.float64()) for k in param_keys]
        schema = pa.schema([pa.field(name, typ) for name, typ in fields])

        columns = {}
        for name, typ in fields:
            if name == 'flux':
                columns[name] = pa.array([r['flux'].tolist() for r in self.records], type=typ)
            elif name == 'time':
                columns[name] = pa.array([r['time'].tolist() for r in self.records], type=typ)
            else:
                columns[name] = pa.array([r.get(name) for r in self.records], type=typ)

        table = pa.table(columns, schema=schema)

        shard_path = os.path.join(self.output_dir, f"{self.pool_name}-{self.shard_idx:05d}.parquet")
        pq.write_table(table, shard_path, compression='zstd')

        size_mb = os.path.getsize(shard_path) / 1024 / 1024
        print(f"  Shard {self.shard_idx}: {len(self.records)} stars, {size_mb:.1f} MB")

        self.shard_idx += 1
        self.records = []

    def close(self):
        self.flush()
        print(f"  {self.pool_name}: {self.total_stars} stars in {self.shard_idx} shards")


def load_stellar_params(csv_path):
    df = pd.read_csv(csv_path)
    param_cols = [c for c in df.columns if c != 'target_id']

    params = {}
    for _, row in df.iterrows():
        try:
            tid = int(float(row['target_id']))
            params[tid] = {col: float(row[col]) if pd.notna(row[col]) else None
                           for col in param_cols}
        except (ValueError, KeyError):
            continue

    print(f"  Loaded params for {len(params)} stars ({param_cols})")
    return params


def find_star_dirs(fits_dir):
    star_dirs = {}
    for entry in os.listdir(fits_dir):
        full_path = os.path.join(fits_dir, entry)
        if not os.path.isdir(full_path):
            continue
        try:
            target_id = int(entry)
            if glob.glob(os.path.join(full_path, "*_llc.fits")):
                star_dirs[target_id] = full_path
        except ValueError:
            continue
    return star_dirs


def main():
    parser = argparse.ArgumentParser(description="Kepler Dataset Builder")
    parser.add_argument("--fits-dir", required=True)
    parser.add_argument("--stellar-params", required=True)
    parser.add_argument("--output-dir", default="genesis_dataset")
    parser.add_argument("--dataset-name", default="kepler")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print("Loading stellar parameters...")
    stellar_params = load_stellar_params(args.stellar_params)

    print(f"Scanning {args.fits_dir}...")
    star_dirs = find_star_dirs(args.fits_dir)
    print(f"  Found {len(star_dirs)} stars with FITS data")

    if not star_dirs:
        print(f"ERROR: No star dirs found. Expected: {args.fits_dir}/008912942/*.fits")
        sys.exit(1)

    # Build work list
    work_items = []
    for tid, sdir in star_dirs.items():
        params = stellar_params.get(tid, {})
        work_items.append((tid, sdir, params))

    writer = ShardWriter(args.output_dir, args.dataset_name)

    # Skip already-processed
    if writer.processed_ids:
        before = len(work_items)
        work_items = [(t, s, p) for t, s, p in work_items if t not in writer.processed_ids]
        print(f"  Skipping {before - len(work_items)} already-processed stars")

    success = 0
    failed = 0
    total = len(work_items)
    start = time.time()

    for tid, star_dir, params in work_items:
        try:
            time_arr, flux_arr = process_star_fits(star_dir)
            if flux_arr is None:
                failed += 1
                continue

            record = {
                'target_id': int(tid),
                'flux': flux_arr,
                'time': time_arr,
                'n_points': len(flux_arr),
                'duration_days': float(time_arr[-1] - time_arr[0]),
                **params,
            }
            writer.add(record)
            success += 1
        except Exception as e:
            failed += 1
            if failed <= 5:
                print(f"  ERROR KIC {tid}: {e}")

        done = success + failed
        if done % 500 == 0 or done == total:
            elapsed = time.time() - start
            rate = done / elapsed if elapsed > 0 else 0
            eta = (total - done) / rate / 60 if rate > 0 else 0
            print(f"  [{done:>6}/{total}] ok={success} fail={failed} ({rate:.1f}/s, ~{eta:.0f}min left)")

    writer.close()

    shutil.copy2(args.stellar_params, os.path.join(args.output_dir, "stellar_params.csv"))

    print(f"\nDone in {(time.time() - start)/60:.1f}min — {success} stars, {failed} failed")


if __name__ == "__main__":
    main()
