#!/usr/bin/env python3
"""Profile one official TLC month; preserve raw data, report quality flags.

On the Pi: source /mnt/cloudpulse-data/app/bigdata/env.sh
           python3 -B /mnt/cloudpulse-data/app/cloudpulse_tlc_first_month.py
No model is trained, and no measured road-congestion claim is made.
"""
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid

ROOT = Path(os.environ.get('CLOUDPULSE_ROOT', '/mnt/cloudpulse-data')).resolve()
BASE = ROOT / 'app/bigdata'
EXPECTED_UUID = os.environ.get('CLOUDPULSE_DISK_UUID', '')
MONTH = '2025-01'
NEXT_MONTH = '2025-02'
SOURCE_PAGE = 'https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page'
DATA_URL = 'https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2025-01.parquet'
ZONES_URL = 'https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv'


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def guard():
    subprocess.run(['mountpoint', '-q', str(ROOT)], check=True)
    disk = json.loads(subprocess.check_output(
        ['findmnt', '-J', '-o', 'TARGET,UUID,FSTYPE,OPTIONS', '--target', str(ROOT)],
        text=True))['filesystems']
    require(len(disk) == 1 and disk[0]['target'] == str(ROOT)
            and disk[0]['uuid'] == EXPECTED_UUID and disk[0]['fstype'] == 'ext4'
            and 'rw' in disk[0]['options'].split(','), 'CloudVision disk check failed.')


def check_path(path):
    require(path.resolve() == path, f'Redirected path: {path}')
    parent = path
    while not parent.exists():
        parent = parent.parent
    require(parent.stat().st_dev == ROOT.stat().st_dev, f'Wrong filesystem: {path}')


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def parquet_header(path):
    require(path.stat().st_size > 12, 'Parquet file is empty or too small.')
    with path.open('rb') as handle:
        first = handle.read(4)
        handle.seek(-4, 2)
        last = handle.read(4)
    require(first == b'PAR1' and last == b'PAR1', 'Download is not standard Parquet.')


def zone_rows(path):
    require(path.stat().st_size < 1024**2, 'Unexpectedly large zone lookup.')
    with path.open(newline='', encoding='utf-8-sig') as handle:
        reader = csv.DictReader(handle)
        required = {'LocationID', 'Borough', 'Zone', 'service_zone'}
        require(required.issubset(reader.fieldnames or []), 'Unexpected zone CSV columns.')
        rows = list(reader)
    ids = [int(row['LocationID']) for row in rows]
    require(200 <= len(rows) <= 1000 and len(set(ids)) == len(ids),
            'Zone lookup is incomplete or contains duplicate IDs.')
    require(all(i > 0 for i in ids), 'Zone lookup has invalid IDs.')
    return rows


def fetch(url, path, validate):
    guard()
    check_path(path)
    record_path = path.with_name(path.name + '.source.json')
    check_path(record_path)
    if path.exists():
        require(record_path.is_file(), f'Existing input has no provenance record: {path}')
        record = json.loads(record_path.read_text())
        require(record['url'] == url and record['sha256'] == digest(path),
                f'Existing input changed: {path}. It has been preserved.')
        validate(path)
        print(f'Reusing verified local input: {path.name}', flush=True)
        return record
    require(not record_path.exists(), f'Orphan provenance record: {record_path}')
    partial = path.with_name(path.name + '.partial-' + uuid.uuid4().hex)
    print(f'Downloading official input: {path.name}', flush=True)
    subprocess.run(['curl', '--fail', '--location', '--show-error', '--progress-bar',
                    '--proto', '=https', '--proto-redir', '=https',
                    '--retry', '3', '--connect-timeout', '30', '--max-time', '1800',
                    '--max-filesize', str(1024**3), '--output', str(partial), url], check=True)
    validate(partial)
    record = {'source_page': SOURCE_PAGE, 'url': url, 'local_path': str(path),
              'retrieved_at_utc': datetime.now(timezone.utc).isoformat(),
              'size_bytes': partial.stat().st_size, 'sha256': digest(partial),
              'hash_note': 'Computed locally for reproducibility; not a publisher checksum.'}
    guard()
    partial.rename(path)
    with record_path.open('x') as handle:
        json.dump(record, handle, indent=2)
        handle.write('\n')
    return record


def write_csv(path, fields, rows):
    with path.open('x', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    require(os.geteuid() != 0, 'Run as a non-root project user without sudo.')
    require(Path(sys.prefix) == ROOT / 'envs/bigdata', 'Source the Big Data env.sh first.')
    guard()
    for path in (BASE, BASE / 'datasets', BASE / 'outputs', BASE / 'tmp'):
        check_path(path)
        require(path.is_dir(), f'Missing setup directory: {path}')
    require(shutil.disk_usage(ROOT).free >= 2 * 1024**3, 'At least 2 GiB free is required.')
    require(os.environ.get('JAVA_HOME') == str(BASE / 'jdk-21'), 'Source env.sh first.')
    lock_path = BASE / 'tlc_first_month.lock'
    check_path(lock_path)
    lock = lock_path.open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    raw = BASE / 'datasets/nyc_tlc/raw'
    check_path(raw)
    raw.mkdir(parents=True, exist_ok=True, mode=0o700)
    trip_path = raw / f'yellow_tripdata_{MONTH}.parquet'
    zones_path = raw / 'taxi_zone_lookup.csv'
    inputs = [fetch(DATA_URL, trip_path, parquet_header), fetch(ZONES_URL, zones_path, zone_rows)]
    zones = zone_rows(zones_path)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    out = BASE / 'outputs' / f'tlc_first_month_{stamp}'
    out.mkdir(mode=0o700)
    (out / 'input_manifest.json').write_text(json.dumps(inputs, indent=2) + '\n')

    from pyspark.sql import SparkSession, functions as F, types as T
    started = time.monotonic()
    spark = (SparkSession.builder.appName('CloudPulse TLC first month')
        .master('local[2]')
        .config('spark.driver.host', '127.0.0.1')
        .config('spark.driver.bindAddress', '127.0.0.1')
        .config('spark.ui.enabled', 'false')
        .config('spark.sql.session.timeZone', 'America/New_York')
        .config('spark.sql.shuffle.partitions', '4')
        .config('spark.sql.files.maxPartitionBytes', str(64 * 1024**2))
        .config('spark.sql.warehouse.dir', (out / 'warehouse').as_uri()).getOrCreate())
    try:
        spark.sparkContext.setLogLevel('WARN')
        print('Reading the real Parquet file and checking its schema...', flush=True)
        frame = spark.read.parquet(str(trip_path))
        (out / 'input_schema.json').write_text(frame.schema.json() + '\n')
        types = {field.name: field.dataType for field in frame.schema.fields}
        for name in ('tpep_pickup_datetime', 'tpep_dropoff_datetime'):
            require(name in types and isinstance(types[name], (T.TimestampType, T.TimestampNTZType)),
                    f'Unexpected timestamp schema for {name}; raw input preserved.')
        for name in ('PULocationID', 'DOLocationID'):
            require(name in types and isinstance(types[name], (T.ByteType, T.ShortType, T.IntegerType, T.LongType)),
                    f'Unexpected zone-ID schema for {name}.')
        for name in ('trip_distance', 'fare_amount', 'total_amount'):
            require(name in types and isinstance(types[name], T.NumericType),
                    f'Unexpected numeric schema for {name}.')

        pickup = F.col('tpep_pickup_datetime')
        dropoff = F.col('tpep_dropoff_datetime')
        in_month = ((pickup >= F.lit(MONTH + '-01').cast(types['tpep_pickup_datetime'])) &
                    (pickup < F.lit(NEXT_MONTH + '-01').cast(types['tpep_pickup_datetime'])))
        zone_ids = [int(row['LocationID']) for row in zones]
        conditions = {
            'pickup_missing': pickup.isNull(),
            'pickup_outside_requested_month': pickup.isNotNull() & ~in_month,
            'pickups_in_requested_month': in_month,
            'dropoff_missing': dropoff.isNull(),
            'dropoff_not_after_pickup': dropoff <= pickup,
            'distance_missing_nan_or_nonpositive': F.col('trip_distance').isNull() |
                F.isnan('trip_distance') | (F.col('trip_distance') <= 0),
            'fare_negative': F.col('fare_amount') < 0,
            'total_amount_negative': F.col('total_amount') < 0,
            'pickup_zone_missing_or_unmapped': F.col('PULocationID').isNull() |
                ~F.col('PULocationID').isin(zone_ids),
            'dropoff_zone_missing_or_unmapped': F.col('DOLocationID').isNull() |
                ~F.col('DOLocationID').isin(zone_ids),
            'pickup_zone_unknown_264_or_265': F.col('PULocationID').isin(264, 265),
        }
        metrics = frame.agg(F.count('*').alias('raw_rows'),
            F.min(pickup).alias('earliest_pickup'), F.max(pickup).alias('latest_pickup'),
            *[F.sum(F.when(condition, 1).otherwise(0)).alias(name)
              for name, condition in conditions.items()]).first().asDict()
        require(metrics['raw_rows'] > 0, 'Input contains zero rows.')
        require(metrics['pickups_in_requested_month'] > 0, 'No pickups belong to January 2025.')
        require(metrics['raw_rows'] == metrics['pickup_missing'] +
                metrics['pickup_outside_requested_month'] + metrics['pickups_in_requested_month'],
                'Pickup-date accounting failed.')

        print('Building bounded daily and zone summaries...', flush=True)
        monthly = frame.filter(in_month)
        daily = (monthly.withColumn('pickup_date', F.to_date(pickup))
                 .groupBy('pickup_date').agg(F.count('*').alias('pickup_count'))
                 .orderBy('pickup_date').collect())
        daily_rows = [{'pickup_date': str(r.pickup_date), 'pickup_count': r.pickup_count} for r in daily]
        require(len(daily_rows) <= 31 and sum(r['pickup_count'] for r in daily_rows) ==
                metrics['pickups_in_requested_month'], 'Daily count reconciliation failed.')
        lookup = spark.createDataFrame(
            [(int(r['LocationID']), r['Borough'], r['Zone'], r['service_zone']) for r in zones],
            'LocationID int, Borough string, Zone string, service_zone string')
        # Unknown IDs become one explicit bucket; never discard their pickups.
        zone_counts = (monthly.withColumn('LocationID',
                        F.when(F.col('PULocationID').isin(zone_ids), F.col('PULocationID')).otherwise(-1))
                       .groupBy('LocationID').agg(F.count('*').alias('pickup_count')))
        joined = (zone_counts.join(F.broadcast(lookup), 'LocationID', 'left')
                  .fillna({'Borough':'Unmapped', 'Zone':'Unmapped', 'service_zone':'Unmapped'})
                  .orderBy(F.desc('pickup_count'), 'LocationID').collect())
        zone_output = [r.asDict() for r in joined]
        require(len(zone_output) <= len(zones)+1 and sum(r['pickup_count'] for r in zone_output) ==
                metrics['pickups_in_requested_month'], 'Zone join changed total pickup counts.')
        guard()
        write_csv(out / 'daily_pickup_counts.csv', ['pickup_date', 'pickup_count'], daily_rows)
        write_csv(out / 'pickup_zone_counts.csv',
                  ['LocationID', 'Borough', 'Zone', 'service_zone', 'pickup_count'], zone_output)
        report = {'status':'passed', 'dataset':'NYC TLC Yellow Taxi', 'month':MONTH,
            'source_page':SOURCE_PAGE, 'inputs':inputs, 'spark':spark.version,
            'master':spark.sparkContext.master, 'session_timezone':'America/New_York',
            'metrics':metrics, 'zone_lookup_rows':len(zones),
            'runtime_seconds':round(time.monotonic()-started, 3),
            'summary_rule':'Only pickup timestamps within the requested month are included. '
                'All other flags are reported, not filtered. Unknown pickup zones are retained.',
            'quality_note':'Quality flags may overlap. Passed means readable and reconciled, not error-free data.',
            'duplicates':'No deduplication performed; row counts may include duplicate source records.',
            'interpretation':'Historical taxi pickup activity; not ground-truth road congestion.',
            'next_phase':'Review quality flags; scale to at least 10 million real rows; design cleaning and temporal ML evaluation.'}
        (out / 'validation_report.json').write_text(json.dumps(report, indent=2, default=str) + '\n')
        print('\nREAL DATA CHECK PASSED', flush=True)
        print(f"Raw trip records: {metrics['raw_rows']:,}")
        print(f"January 2025 pickups: {metrics['pickups_in_requested_month']:,}")
        print(f"Missing/out-of-month pickups: {metrics['pickup_missing']:,} / {metrics['pickup_outside_requested_month']:,}")
        print(f"Distance missing/NaN/nonpositive: {metrics['distance_missing_nan_or_nonpositive']:,}")
        print(f"Dropoff not after pickup: {metrics['dropoff_not_after_pickup']:,}")
        print(f"Negative fare / negative total: {metrics['fare_negative']:,} / {metrics['total_amount_negative']:,}")
        print(f"Unmapped pickup zones: {metrics['pickup_zone_missing_or_unmapped']:,}")
        print(f"Unknown pickup zones 264/265: {metrics['pickup_zone_unknown_264_or_265']:,}")
        print(f'Daily and zone totals reconcile; {len(zones)} lookup rows.')
        print(f"Spark processing seconds: {report['runtime_seconds']}")
        print(f'Report and CSVs: {out}')
        print('Historical taxi activity only; full cleaning and ML evaluation remain next.')
    finally:
        spark.stop()


if __name__ == '__main__':
    try:
        main()
    except (Exception, KeyboardInterrupt) as error:
        import traceback
        traceback.print_exc()
        print(f'\nDATA CHECK STOPPED: {error}', flush=True)
        sys.exit(1)
