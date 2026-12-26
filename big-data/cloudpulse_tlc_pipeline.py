#!/usr/bin/env python3
"""CloudPulse: January-April 2025 taxi pickup preprocessing, policy v1.

Run on the Pi after sourcing /mnt/cloudpulse-data/app/bigdata/env.sh.
Requires cloudpulse_tlc_first_month.py in the same directory.
All output is versioned; source files and previous results are preserved.
Use --self-test to exercise transformation fixtures without downloading data.
"""
import argparse
import calendar
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import sys
import time

import cloudpulse_tlc_first_month as common

MONTHS = ('2025-01', '2025-02', '2025-03', '2025-04')
BOROUGHS = ('Bronx', 'Brooklyn', 'Manhattan', 'Queens', 'Staten Island')
TARGET = 10_000_000
REASONS = (
    'pickup_missing', 'pickup_outside_source_month', 'dropoff_missing',
    'nonexistent_local_time', 'dropoff_not_after_pickup',
    'pickup_zone_not_known_NYC', 'voided_payment_type_6',
    'distance_missing_nonfinite_or_nonpositive',
    'fare_or_total_missing_nonfinite_or_negative',
)
POLICY = {
    'version': 'nyc_quality_filtered_pickups_v1',
    'months': list(MONTHS),
    'ordered_exclusion_reasons': list(REASONS),
    'purpose': 'Quality-filtered NYC taxi pickup activity, a demand proxy, not measured road congestion.',
    'authority': 'Project analysis choices. These are not TLC-mandated rules or proof of erroneous records.',
    'month_rule': 'Require pickup in its source file month; report all out-of-month rows.',
    'time_rule': 'Require nonmissing pickup/dropoff, existing New York wall-clock times, and positive elapsed duration.',
    'zone_rule': 'Require a pickup zone mapped to one of the five NYC boroughs. Unknown, unmapped and EWR pickups are excluded.',
    'payment_rule': 'Exclude payment type 6 (voided). Other and missing payment types are retained.',
    'distance_rule': 'Require finite, strictly positive miles. No upper limit is imposed.',
    'fare_rule': 'Require finite, nonnegative fare_amount and total_amount. Zero charges are retained.',
    'deduplication': 'After filtering, remove exact duplicates on ALL original source columns within each month. No unique trip identifier exists in these inputs; uniqueness of physical trips is not proven.',
    'preservation': 'Raw source files remain intact. Quarantine contains projected records failing filters. Duplicate rows remain recoverable in raw files; their removed count is reported separately.',
    'retained_flags': 'Unknown dropoff zones, missing passenger counts, unknown payment types, and extreme positive distance/duration are not additional exclusions.',
    'hourly_series': 'Observed hours only. Missing zone-hours are not yet filled with zeros. Temporal feature generation and ML evaluation are a later phase.',
    'dst': 'Local timestamps are interpreted in America/New_York. Nonexistent spring-forward times are excluded; pickup_hour stores an instant. This Jan-Apr scope avoids the ambiguous autumn repeated hour.',
    'interpretation_limit': 'Filters change the population being measured; report counts as quality-filtered pickup records, not all NYC demand or verified congestion.',
}


def next_month(month):
    year, number = map(int, month.split('-'))
    return f'{year + (number == 12):04d}-{number % 12 + 1:02d}'


def dump(path, value):
    with path.open('x') as handle:
        json.dump(value, handle, indent=2, default=str)
        handle.write('\n')


def classify(frame, month, nyc_ids):
    from pyspark.sql import functions as F, types as T
    types = {f.name: f.dataType for f in frame.schema.fields}
    for name in ('tpep_pickup_datetime', 'tpep_dropoff_datetime'):
        common.require(name in types and isinstance(types[name], (T.TimestampType, T.TimestampNTZType)),
                       f'Unexpected timestamp schema: {name}')
    for name in ('PULocationID', 'DOLocationID', 'payment_type'):
        common.require(name in types and isinstance(types[name], (T.ByteType, T.ShortType, T.IntegerType, T.LongType)),
                       f'Unexpected integer schema: {name}')
    for name in ('trip_distance', 'fare_amount', 'total_amount'):
        common.require(name in types and isinstance(types[name], T.NumericType),
                       f'Unexpected numeric schema: {name}')
    if 'passenger_count' in types:
        common.require(isinstance(types['passenger_count'], T.NumericType), 'Unexpected passenger_count schema.')
    common.require(not any(c.startswith('_cv_') for c in frame.columns), 'Input uses reserved _cv_ columns.')
    raw_columns = frame.columns
    result = (frame.withColumn('_cv_pickup_local', F.col('tpep_pickup_datetime').cast('timestamp_ntz'))
              .withColumn('_cv_dropoff_local', F.col('tpep_dropoff_datetime').cast('timestamp_ntz'))
              .withColumn('_cv_pickup_ts', F.col('_cv_pickup_local').cast('timestamp'))
              .withColumn('_cv_dropoff_ts', F.col('_cv_dropoff_local').cast('timestamp')))
    pickup = F.col('_cv_pickup_local')
    dropoff = F.col('_cv_dropoff_local')
    inside = ((pickup >= F.lit(month+'-01').cast('timestamp_ntz')) &
              (pickup < F.lit(next_month(month)+'-01').cast('timestamp_ntz')))

    def nonfinite(column):
        c = F.col(column).cast('double')
        return c.isNull() | F.isnan(c) | (F.abs(c) == F.lit(float('inf')))

    flags = [pickup.isNull(), pickup.isNotNull() & ~inside, dropoff.isNull(),
        (F.col('_cv_pickup_ts').cast('timestamp_ntz') != pickup) |
            (F.col('_cv_dropoff_ts').cast('timestamp_ntz') != dropoff),
        F.col('_cv_dropoff_ts') <= F.col('_cv_pickup_ts'),
        F.col('PULocationID').isNull() | ~F.col('PULocationID').isin(nyc_ids),
        F.col('payment_type') == 6,
        nonfinite('trip_distance') | (F.col('trip_distance') <= 0),
        nonfinite('fare_amount') | nonfinite('total_amount') |
            (F.col('fare_amount') < 0) | (F.col('total_amount') < 0)]
    reason = F.lit('accepted_before_dedup')
    for name, flag in reversed(list(zip(REASONS, flags))):
        reason = F.when(flag, F.lit(name)).otherwise(reason)
    return result.withColumn('_cv_reason', reason), raw_columns


def project(frame):
    from pyspark.sql import functions as F
    passenger = F.col('passenger_count').cast('double') if 'passenger_count' in frame.columns else F.lit(None).cast('double')
    return frame.select(
        F.col('_cv_pickup_local').alias('pickup_local'),
        F.col('_cv_dropoff_local').alias('dropoff_local'),
        F.col('_cv_pickup_ts').alias('pickup_instant'),
        F.col('_cv_dropoff_ts').alias('dropoff_instant'),
        F.col('PULocationID').cast('long').alias('pickup_zone_id'),
        F.col('DOLocationID').cast('long').alias('dropoff_zone_id'),
        F.col('payment_type').cast('long').alias('payment_type'),
        passenger.alias('passenger_count'),
        F.col('trip_distance').cast('double').alias('trip_distance_miles'),
        F.col('fare_amount').cast('double').alias('fare_amount'),
        F.col('total_amount').cast('double').alias('total_amount'),
        ((F.col('_cv_dropoff_ts').cast('double')-F.col('_cv_pickup_ts').cast('double'))/60).alias('duration_minutes'),
        F.date_trunc('hour', F.col('_cv_pickup_ts')).alias('pickup_hour'),
        F.to_date(F.col('_cv_pickup_ts')).alias('pickup_date'),
        F.col('_cv_reason').alias('exclusion_reason'))


def enrich(frame, lookup):
    from pyspark.sql import functions as F
    pickup = lookup.select(F.col('LocationID').alias('pickup_zone_id'),
                           F.col('Borough').alias('pickup_borough'), F.col('Zone').alias('pickup_zone'))
    dropoff = lookup.select(F.col('LocationID').alias('dropoff_zone_id'),
                            F.col('Borough').alias('dropoff_borough'), F.col('Zone').alias('dropoff_zone'))
    return (frame.join(F.broadcast(pickup), 'pickup_zone_id', 'left')
            .join(F.broadcast(dropoff), 'dropoff_zone_id', 'left')
            .fillna({'dropoff_borough':'Unmapped', 'dropoff_zone':'Unmapped'}))


def aggregate_hours(frame):
    from pyspark.sql import functions as F
    return frame.groupBy('pickup_hour', 'pickup_date', 'pickup_zone_id', 'pickup_borough', 'pickup_zone').agg(
        F.count('*').alias('pickup_count'), F.sum('trip_distance_miles').alias('total_trip_miles'),
        F.sum('duration_minutes').alias('total_duration_minutes'),
        F.sum('fare_amount').alias('total_fare_amount'), F.sum('total_amount').alias('total_charged_amount'))


def self_test(spark, destination):
    """Real Spark checks on explicitly synthetic fixtures, excluded from real totals."""
    from pyspark.sql import functions as F, types as T
    schema = T.StructType([
        T.StructField('tpep_pickup_datetime', T.TimestampNTZType()),
        T.StructField('tpep_dropoff_datetime', T.TimestampNTZType()),
        T.StructField('PULocationID', T.LongType()), T.StructField('DOLocationID', T.LongType()),
        T.StructField('payment_type', T.LongType()), T.StructField('trip_distance', T.DoubleType()),
        T.StructField('fare_amount', T.DoubleType()), T.StructField('total_amount', T.DoubleType()),
        T.StructField('VendorID', T.LongType())])
    base = [datetime(2025,1,8,10),datetime(2025,1,8,10,10),10,20,1,1.0,5.0,7.0,1]
    rows = [base.copy(), base.copy()]
    changes = [(0,None), (0,datetime(2024,12,1)), (1,None), (1,base[0]),
               (2,264), (4,6), (5,0.0), (6,-5.0), (5,float('nan')), (7,float('inf'))]
    for index,value in changes:
        row=base.copy(); row[index]=value; rows.append(row)
    other=base.copy(); other[8]=2; rows.append(other)  # Different raw VendorID is not an exact duplicate.
    flagged, raw_columns = classify(spark.createDataFrame(rows, schema), '2025-01', [10,20])
    counts={r['_cv_reason']:r['count'] for r in flagged.groupBy('_cv_reason').count().collect()}
    expected={'accepted_before_dedup':3,'pickup_missing':1,'pickup_outside_source_month':1,
              'dropoff_missing':1,'dropoff_not_after_pickup':1,'pickup_zone_not_known_NYC':1,
              'voided_payment_type_6':1,'distance_missing_nonfinite_or_nonpositive':2,
              'fare_or_total_missing_nonfinite_or_negative':2}
    common.require(counts==expected, f'Synthetic exclusion test failed: {counts}')
    unique = flagged.filter(F.col('_cv_reason')=='accepted_before_dedup').dropDuplicates(raw_columns)
    lookup = spark.createDataFrame([(10,'Manhattan','Test A'),(20,'Queens','Test B')],
                                   'LocationID long, Borough string, Zone string')
    enriched=enrich(project(unique).drop('exclusion_reason'),lookup)
    common.require(enriched.count()==2,'Synthetic dedup/join test failed.')
    enriched.write.mode('errorifexists').parquet(str(destination/'parquet'))
    restored=spark.read.parquet(str(destination/'parquet'))
    common.require(restored.count()==2,'Synthetic Parquet round-trip failed.')
    hourly=aggregate_hours(restored).collect()
    common.require(len(hourly)==1 and hourly[0].pickup_count==2,'Synthetic aggregate test failed.')
    common.require(abs(hourly[0].total_duration_minutes-20.0)<1e-6,'Synthetic duration test failed.')
    # Spring-forward skips 02:00; 01:30 to 03:30 is one elapsed hour.
    gap=base.copy(); gap[0]=datetime(2025,3,9,2,10); gap[1]=datetime(2025,3,9,3,30)
    valid=base.copy(); valid[0]=datetime(2025,3,9,1,30); valid[1]=datetime(2025,3,9,3,30)
    dst,_=classify(spark.createDataFrame([gap,valid],schema),'2025-03',[10,20])
    dst_rows=project(dst).select('exclusion_reason','duration_minutes').collect()
    common.require(sum(r.exclusion_reason=='nonexistent_local_time' for r in dst_rows)==1,
                   'Synthetic DST rejection test failed.')
    common.require(any(r.exclusion_reason=='accepted_before_dedup' and abs(r.duration_minutes-60)<1e-6
                       for r in dst_rows),'Synthetic DST duration test failed.')
    dump(destination/'self_test.json',{'status':'passed','data':'synthetic fixtures only',
        'input_rows':len(rows),'retained_rows':2,'dst_rows':2,
        'checks':['exclusive reasons','finite numbers','exact deduplication','zone joins',
                  'Parquet round-trip','hourly totals','New York spring-forward handling']})
    print('Transformation self-test passed (synthetic fixtures only).',flush=True)


def process_month(spark, month, trip_path, nyc_ids, lookup, out):
    from pyspark import StorageLevel
    from pyspark.sql import functions as F
    started=time.monotonic()
    source=spark.read.parquet(str(trip_path))
    dump(out/'reports'/f'schema_{month}.json',source.schema.jsonValue())
    flagged,raw_columns=classify(source,month,nyc_ids)
    flagged=flagged.persist(StorageLevel.DISK_ONLY)
    accepted=None
    try:
        counts={r['_cv_reason']:int(r['count']) for r in flagged.groupBy('_cv_reason').count().collect()}
        raw_count=sum(counts.values())
        pre_dedup=counts.get('accepted_before_dedup',0)
        common.require(raw_count>0 and pre_dedup>0,f'No usable records for {month}.')
        accepted=(flagged.filter(F.col('_cv_reason')=='accepted_before_dedup')
                  .dropDuplicates(raw_columns).persist(StorageLevel.DISK_ONLY))
        retained_count=accepted.count()
        duplicate_count=pre_dedup-retained_count
        rejected_count=raw_count-pre_dedup
        common.require(duplicate_count>=0,'Invalid duplicate accounting.')
        clean_path=out/'eligible_trips'/f'source_month={month}'
        quarantine_path=out/'excluded_trips'/f'source_month={month}'
        common.guard()
        (enrich(project(accepted).drop('exclusion_reason'),lookup).repartition(8)
         .write.mode('errorifexists').parquet(str(clean_path)))
        (project(flagged.filter(F.col('_cv_reason')!='accepted_before_dedup')).repartition(2)
         .write.mode('errorifexists').parquet(str(quarantine_path)))
        restored=spark.read.parquet(str(clean_path))
        common.require(restored.count()==retained_count,'Zone joins or Parquet output changed row count.')
        common.require(spark.read.parquet(str(quarantine_path)).count()==rejected_count,
                       'Excluded-row Parquet count mismatch.')
        hourly=aggregate_hours(restored)
        hourly_path=out/'zone_hour_counts'/f'source_month={month}'
        hourly.repartition(4).write.mode('errorifexists').parquet(str(hourly_path))
        check=spark.read.parquet(str(hourly_path)).agg(F.sum('pickup_count').alias('total'),
                                                     F.count('*').alias('groups')).first()
        common.require(check.total==retained_count,'Hourly totals do not match retained records.')
        year,number=map(int,month.split('-'))
        common.require(check.groups<=calendar.monthrange(year,number)[1]*24*len(nyc_ids),
                       'Unexpected number of zone-hours.')
        common.require(raw_count==rejected_count+duplicate_count+retained_count,'Row accounting mismatch.')
        summary={'month':month,'raw_rows':raw_count,'excluded_by_rules':rejected_count,
            'exclusive_rule_counts':{reason:counts.get(reason,0) for reason in REASONS},
            'accepted_before_dedup':pre_dedup,'exact_duplicate_rows_removed':duplicate_count,
            'retained_rows':retained_count,'observed_zone_hours':check.groups,
            'processing_seconds':round(time.monotonic()-started,3)}
        dump(out/'reports'/f'quality_{month}.json',summary)
        print(f"{month}: raw={raw_count:,} | excluded={rejected_count:,} | "
              f"exact duplicates removed={duplicate_count:,} | retained={retained_count:,}",flush=True)
        return summary
    finally:
        if accepted is not None: accepted.unpersist(blocking=True)
        flagged.unpersist(blocking=True)


def main():
    from pyspark.sql import SparkSession, functions as F
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test',action='store_true',help='Only run synthetic transformation tests on the Pi.')
    args=parser.parse_args()
    common.require(os.geteuid()!=0,'Run as a non-root project user without sudo.')
    common.require(Path(sys.prefix)==common.ROOT/'envs/bigdata','Source the Big Data env.sh first.')
    common.require(os.environ.get('JAVA_HOME')==str(common.BASE/'jdk-21'),'Source env.sh first.')
    common.guard()
    for path in (common.BASE,common.BASE/'outputs',common.BASE/'tmp',common.BASE/'datasets'):
        common.check_path(path)
        common.require(path.is_dir(),f'Missing setup directory: {path}')
    common.require(shutil.disk_usage(common.ROOT).free>=25*1024**3,'At least 25 GiB free is required for this batch.')
    lock_path=common.BASE/'tlc_first_month.lock'
    common.check_path(lock_path)
    lock=lock_path.open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    out=common.BASE/'outputs'/f'tlc_pipeline_{stamp}'
    out.mkdir(mode=0o700)
    for name in ('reports','self_test','powerbi'):(out/name).mkdir()
    dump(out/'policy.json',POLICY)
    dump(out/'run_started.json',{'started_utc':datetime.now(timezone.utc).isoformat(),
        'script_sha256':common.digest(Path(__file__)),
        'helper_sha256':common.digest(Path(common.__file__)), 'spark_version_requested':'4.3.0'})
    print(f'Run directory: {out}',flush=True)
    spark=(SparkSession.builder.appName('CloudPulse four-month preprocessing').master('local[2]')
        .config('spark.driver.host','127.0.0.1').config('spark.driver.bindAddress','127.0.0.1')
        .config('spark.ui.enabled','false').config('spark.sql.session.timeZone','America/New_York')
        .config('spark.sql.shuffle.partitions','32')
        .config('spark.sql.files.maxPartitionBytes',str(64*1024**2))
        .config('spark.sql.warehouse.dir',(out/'warehouse').as_uri()).getOrCreate())
    started=time.monotonic()
    try:
        spark.sparkContext.setLogLevel('WARN')
        common.require(spark.version=='4.3.0',f'Unexpected Spark version: {spark.version}')
        self_test(spark,out/'self_test')
        if args.self_test:return
        raw=common.BASE/'datasets/nyc_tlc/raw'
        common.check_path(raw)
        raw.mkdir(parents=True,exist_ok=True)
        zones_path=raw/'taxi_zone_lookup.csv'
        inputs=[common.fetch(common.ZONES_URL,zones_path,common.zone_rows)]
        zones=common.zone_rows(zones_path)
        nyc_ids=[int(r['LocationID']) for r in zones if r['Borough'] in BOROUGHS]
        common.require(len(nyc_ids)>200,'Unexpected NYC zone mapping.')
        lookup=spark.createDataFrame([(int(r['LocationID']),r['Borough'],r['Zone']) for r in zones],
                                     'LocationID long, Borough string, Zone string')
        monthly=[]
        for month in MONTHS:
            common.guard()
            common.require(shutil.disk_usage(common.ROOT).free>=10*1024**3,'Free space fell below 10 GiB; stopping.')
            path=raw/f'yellow_tripdata_{month}.parquet'
            url=f'https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_{month}.parquet'
            inputs.append(common.fetch(url,path,common.parquet_header))
            print(f'Processing {month}; two local threads, disk-backed intermediate data...',flush=True)
            monthly.append(process_month(spark,month,path,nyc_ids,lookup,out))
        dump(out/'input_manifest.json',inputs)
        hourly=spark.read.parquet(str(out/'zone_hour_counts'))
        total_raw=sum(m['raw_rows'] for m in monthly)
        total_kept=sum(m['retained_rows'] for m in monthly)
        common.require(hourly.agg(F.sum('pickup_count')).first()[0]==total_kept,'Cross-month hourly count mismatch.')
        daily=(hourly.groupBy('pickup_date').agg(F.sum('pickup_count').alias('pickup_count'))
               .orderBy('pickup_date').collect())
        zone_totals=(hourly.groupBy('pickup_zone_id','pickup_borough','pickup_zone')
                     .agg(F.sum('pickup_count').alias('pickup_count')).orderBy(F.desc('pickup_count')).collect())
        common.require(len(daily)<=120 and sum(r.pickup_count for r in daily)==total_kept,'Daily totals mismatch.')
        common.require(len(zone_totals)<=len(nyc_ids) and sum(r.pickup_count for r in zone_totals)==total_kept,
                       'Zone totals mismatch.')
        common.write_csv(out/'powerbi/daily_pickup_counts.csv',['pickup_date','pickup_count'],[r.asDict() for r in daily])
        common.write_csv(out/'powerbi/pickup_zone_counts.csv',
            ['pickup_zone_id','pickup_borough','pickup_zone','pickup_count'],[r.asDict() for r in zone_totals])
        common.write_csv(out/'powerbi/monthly_quality_counts.csv',
            ['month','raw_rows','excluded_by_rules','exact_duplicate_rows_removed','retained_rows'],
            [{k:m[k] for k in ('month','raw_rows','excluded_by_rules','exact_duplicate_rows_removed','retained_rows')}
             for m in monthly])
        report={'status':'completed','policy':POLICY,'monthly':monthly,'raw_rows':total_raw,
            'retained_rows':total_kept,'excluded_by_rules':sum(m['excluded_by_rules'] for m in monthly),
            'exact_duplicate_rows_removed':sum(m['exact_duplicate_rows_removed'] for m in monthly),
            'raw_10m_target_met':total_raw>=TARGET,'retained_10m_target_met':total_kept>=TARGET,
            'spark':spark.version,'master':spark.sparkContext.master,
            'elapsed_seconds_including_downloads':round(time.monotonic()-started,3),
            'outputs':{'eligible_trips':str(out/'eligible_trips'),'excluded_trips':str(out/'excluded_trips'),
                       'zone_hour_counts':str(out/'zone_hour_counts'),'powerbi_csvs':str(out/'powerbi')},
            'not_completed':['ML training/evaluation','Power BI .pbix dashboard','Big Data website integration']}
        common.require(report['raw_rows']==report['retained_rows']+report['excluded_by_rules']+
                       report['exact_duplicate_rows_removed'],'Final accounting mismatch.')
        dump(out/'pipeline_report.json',report)
        print('\nFOUR-MONTH PIPELINE PASSED',flush=True)
        print(f'Official raw records processed: {total_raw:,}')
        print(f"Excluded by documented rules: {report['excluded_by_rules']:,}")
        print(f"Exact duplicate records removed: {report['exact_duplicate_rows_removed']:,}")
        print(f'Quality-filtered pickup records retained: {total_kept:,}')
        print(f"10-million retained-record target: {'MET' if total_kept>=TARGET else 'NOT YET MET'}")
        print('Monthly, daily, zone and hourly counts reconcile.')
        print(f'Partitioned Parquet: {out}/eligible_trips')
        print(f'Power BI CSVs: {out}/powerbi')
        print(f'Final report: {out}/pipeline_report.json')
        print('Next: temporal demand features, baselines and Random Forest evaluation.')
    except (Exception,KeyboardInterrupt) as error:
        dump(out/'failure.json',{'error':str(error),'completed':False})
        raise
    finally:spark.stop()


if __name__=='__main__':
    try:main()
    except (Exception,KeyboardInterrupt) as error:
        import traceback
        traceback.print_exc()
        print(f'\nPIPELINE STOPPED: {error}',flush=True)
        sys.exit(1)
