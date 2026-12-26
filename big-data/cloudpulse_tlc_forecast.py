#!/usr/bin/env python3
"""Historical zone-hour demand-tier benchmark on CloudPulse's four-month output.

Source /mnt/cloudpulse-data/app/bigdata/env.sh, then run this script on the Pi.
The first-month helper must remain in the same directory. No downloads required.
"""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
from zoneinfo import ZoneInfo

import cloudpulse_tlc_first_month as common

NY = ZoneInfo('America/New_York')
DEFAULT_RUN = common.BASE / 'outputs/tlc_pipeline_20261117T180712_438764Z'
LABELS = ['Low', 'Medium', 'High']
FEATURES = ['zone_index', 'borough_index', 'hour_sin', 'hour_cos',
            'weekday_sin', 'weekday_cos', 'weekend', 'lag_25', 'lag_48', 'lag_168',
            'mean_6_delayed', 'mean_24_delayed', 'mean_168_delayed']
CANDIDATES = [dict(name='rf_32_depth6', numTrees=32, maxDepth=6),
              dict(name='rf_48_depth8', numTrees=48, maxDepth=8)]


def epoch(text):
    return int(datetime.fromisoformat(text).replace(tzinfo=NY).timestamp())


START = epoch('2025-01-01T00:00:00')
END = epoch('2025-05-01T00:00:00')
TRAIN_END = epoch('2025-02-28T00:00:00')
VALID_START = epoch('2025-03-01T00:00:00')
VALID_END = epoch('2025-03-31T00:00:00')
TEST_START = epoch('2025-04-01T00:00:00')
PROTOCOL = {
    'version': 'delayed_pickup_forecast_v1',
    'task': 'Predict Low/Medium/High quality-filtered taxi pickup activity in one upcoming zone-hour.',
    'meaning': 'Historical demand-based congestion-likelihood proxy, not measured road congestion.',
    'scope': 'January-April 2025, NYC zones with at least one model-cohort pickup before the training cutoff.',
    'model_cohort': 'Use existing eligible trips with duration_minutes > 0 and <= 1440. Report all extra exclusions. Existing preprocessing outputs are preserved.',
    'forecast_origin': 'Start of target hour h. Latest pickup-count feature bucket is h-25, whose end is h-24.',
    'availability_assumption': 'For this retrospective benchmark, a valid record is assumed known at dropoff. With trips capped at 24 hours, h-25 buckets finish by h. Actual TLC files are published monthly; this is not a live forecast or a claim about real ingestion latency/revisions.',
    'features': FEATURES,
    'lag_units': 'Elapsed hours. lag_168 means 168 elapsed hours, not always the same local clock hour across DST.',
    'rolling_windows': {'mean_6_delayed': [-30,-25], 'mean_24_delayed': [-48,-25],
                        'mean_168_delayed': [-192,-25]},
    'warmup': 'Discard first 192 elapsed hours so every feature window is complete.',
    'training_targets': '[2025-01-09 00:00, 2025-02-28 00:00) America/New_York',
    'validation_targets': '[2025-03-01 00:00, 2025-03-31 00:00) America/New_York',
    'test_targets': '[2025-04-01 00:00, 2025-05-01 00:00) America/New_York',
    'embargo': 'February 28 and March 31 labels are not used for training/selection. This leaves 24 hours for all prior target-hour trips to complete before March 1/April 1 decisions.',
    'walk_forward': 'Past observed counts can enter later validation/test features as time progresses; models are not refitted. This is rolling hourly evaluation, not a whole-month forecast made on its first day.',
    'zeros': 'Missing zone-hours mean zero retained pickups, conditional on archive completeness. Require at least one cohort pickup citywide in every elapsed hour; this does not prove per-zone source completeness.',
    'thresholds': 'Global count cutoffs learned only from training targets using approximate 1/3 and 2/3 quantiles. If tied, use Low=0, Medium=1..training-positive median, High above that. Stop if three supported classes cannot be formed.',
    'selection': 'Two prespecified weighted Random Forest candidates; select by validation macro-F1, tie-break to first/smaller candidate. Keep test data out of fitting and selection.',
    'weights': 'Inverse training class frequencies, normalized N/(3*class_count), RF only.',
    'metrics': 'Unweighted accuracy, macro precision/recall/F1 over fixed classes 0/1/2, weighted F1, per-class support and confusion matrix. Zero denominators yield zero.',
    'baselines': ['global training majority','per-zone training majority','lag-25 count tier','lag-168 count tier'],
    'probabilities': 'Random Forest class probabilities are uncalibrated scores.',
    'remaining': ['Native Power BI .pbix dashboard', 'Big Data web integration', 'Broader temporal/external validation'],
}


def dump(path, value):
    with path.open('x') as handle:
        json.dump(value, handle, indent=2, default=str)
        handle.write('\n')


def tier(column, low, high):
    from pyspark.sql import functions as F
    return F.when(column <= low, 0.0).when(column <= high, 1.0).otherwise(2.0)


def features_from_grid(grid):
    from pyspark.sql import Window, functions as F
    window = Window.partitionBy('pickup_zone_id').orderBy('hour_epoch')
    result = grid.withColumn('target_hour', F.col('hour_epoch').cast('timestamp'))
    for lag in (25,48,168):
        result = result.withColumn(f'lag_{lag}', F.lag('pickup_count',lag).over(window).cast('double'))
    for name,start,stop in (('mean_6_delayed',-30,-25),('mean_24_delayed',-48,-25),
                            ('mean_168_delayed',-192,-25)):
        result = result.withColumn(name,F.avg('pickup_count').over(window.rowsBetween(start,stop)))
    result = result.withColumn('_history_count', F.count('*').over(window.rowsBetween(-192,-25)))
    result = result.filter(F.col('_history_count')==168).drop('_history_count')
    hour=F.hour('target_hour')
    weekday=F.dayofweek('target_hour')-1
    result=(result.withColumn('hour_sin',F.sin(hour*(2*math.pi/24)))
        .withColumn('hour_cos',F.cos(hour*(2*math.pi/24)))
        .withColumn('weekday_sin',F.sin(weekday*(2*math.pi/7)))
        .withColumn('weekday_cos',F.cos(weekday*(2*math.pi/7)))
        .withColumn('weekend',weekday.isin(0,6).cast('double'))
        .withColumn('zone_string',F.col('pickup_zone_id').cast('string'))
        .withColumn('target_hour_local',F.date_format('target_hour',"yyyy-MM-dd'T'HH:mm:ssXXX"))
        .withColumn('target_date',F.to_date('target_hour'))
        .withColumn('split',F.when(F.col('hour_epoch')<TRAIN_END,'train')
            .when((F.col('hour_epoch')>=VALID_START)&(F.col('hour_epoch')<VALID_END),'validation')
            .when(F.col('hour_epoch')>=TEST_START,'test').otherwise('embargo')))
    return result


def learn_thresholds(train):
    from pyspark.sql import functions as F
    q=train.approxQuantile('pickup_count',[1/3,2/3],0.001)
    common.require(len(q)==2,'Training quantiles are missing.')
    low,high=map(int,q)
    method='training approximate tertiles (relative error 0.001)'
    if high<=low:
        positive=train.filter(F.col('pickup_count')>0).approxQuantile('pickup_count',[0.5],0.001)
        common.require(bool(positive),'Training data has no positive pickup counts.')
        low,high=0,max(1,int(positive[0]))
        method='training-only tied-quantile fallback: zero / positive median / above median'
    counts={int(r.label):int(r['count']) for r in
            train.withColumn('label',tier(F.col('pickup_count'),low,high)).groupBy('label').count().collect()}
    common.require(set(counts)=={0,1,2} and all(n>0 for n in counts.values()),
                   f'Three supported demand tiers could not be formed: {counts}')
    return {'low_max':low,'medium_max':high,'method':method,'training_class_counts':counts,
            'labels':{'Low':f'0..{low}','Medium':f'{low+1}..{high}','High':f'>{high}'}}


def scores_from_matrix(matrix):
    total=sum(sum(row) for row in matrix)
    common.require(total>0,'No evaluation examples.')
    classes=[]
    for i,name in enumerate(LABELS):
        support=sum(matrix[i]); predicted=sum(row[i] for row in matrix); tp=matrix[i][i]
        precision=tp/predicted if predicted else 0.0
        recall=tp/support if support else 0.0
        f1=2*precision*recall/(precision+recall) if precision+recall else 0.0
        classes.append(dict(label=i,name=name,support=support,predicted=predicted,
                            precision=precision,recall=recall,f1=f1))
    return {'rows':total,'accuracy':sum(matrix[i][i] for i in range(3))/total,
        'macro_precision':sum(c['precision'] for c in classes)/3,
        'macro_recall':sum(c['recall'] for c in classes)/3,
        'macro_f1':sum(c['f1'] for c in classes)/3,
        'weighted_f1':sum(c['f1']*c['support'] for c in classes)/total,
        'per_class':classes,'confusion_matrix':matrix,
        'matrix_axes':'rows=actual; columns=predicted; order=Low,Medium,High'}


def evaluate(frame, prediction, expected_rows):
    from pyspark.sql import functions as F
    cells=frame.select(F.col('label').cast('int').alias('actual'),
                       F.col(prediction).cast('int').alias('predicted')).groupBy('actual','predicted').count().collect()
    matrix=[[0]*3 for _ in range(3)]
    for cell in cells:
        common.require(cell.actual in (0,1,2) and cell.predicted in (0,1,2),'Invalid evaluation class.')
        matrix[cell.actual][cell.predicted]+=int(cell['count'])
    result=scores_from_matrix(matrix)
    common.require(result['rows']==expected_rows,'Evaluation row count changed.')
    return result


def single_csv(frame, path):
    staging=path.parent/(path.stem+'_spark_parts')
    frame.coalesce(1).write.mode('errorifexists').option('header',True).csv(str(staging))
    parts=list(staging.glob('part-*.csv'))
    common.require(len(parts)==1 and not path.exists(),'Unexpected CSV export layout.')
    parts[0].rename(path)


def prepare_data(spark, pipeline_dir, out):
    from pyspark import StorageLevel
    from pyspark.sql import functions as F
    source_report=json.loads((pipeline_dir/'pipeline_report.json').read_text())
    common.require(source_report['status']=='completed' and source_report['retained_10m_target_met'],
                   'The source pipeline must be completed with at least 10 million retained records.')
    common.require([x['month'] for x in source_report['monthly']]==['2025-01','2025-02','2025-03','2025-04'],
                   'This protocol requires January-April 2025.')
    manifest=json.loads((pipeline_dir/'input_manifest.json').read_text())
    zone_record=[m for m in manifest if m['url']==common.ZONES_URL]
    common.require(len(zone_record)==1,'Source zone manifest is missing.')
    zone_path=common.BASE/'datasets/nyc_tlc/raw/taxi_zone_lookup.csv'
    common.check_path(zone_path)
    common.require(common.digest(zone_path)==zone_record[0]['sha256'],'Zone lookup has changed.')
    zones=common.zone_rows(zone_path)
    lookup=spark.createDataFrame([(int(z['LocationID']),z['Borough'],z['Zone']) for z in zones],
                                 'pickup_zone_id long, pickup_borough string, pickup_zone string')
    data_path=pipeline_dir/'eligible_trips'
    common.check_path(data_path)
    input_parts=sorted(data_path.rglob('*.parquet'))
    common.require(bool(input_parts),'No eligible-trip Parquet files found.')
    input_hashes=[]
    for part in input_parts:
        common.check_path(part)
        input_hashes.append({'relative_path':str(part.relative_to(pipeline_dir)),
                             'bytes':part.stat().st_size,'sha256':common.digest(part)})
    dump(out/'model_input_hashes.json',{'pipeline_report_sha256':common.digest(pipeline_dir/'pipeline_report.json'),
        'zone_lookup_sha256':common.digest(zone_path),'parquet_files':input_hashes})
    source=spark.read.parquet(str(data_path))
    required={'pickup_instant','pickup_hour','dropoff_instant','duration_minutes','pickup_zone_id'}
    common.require(required.issubset(source.columns),'Source trip schema is incompatible.')
    valid=(F.col('duration_minutes')>0)&(F.col('duration_minutes')<=1440)&~F.isnan('duration_minutes')
    accounting=source.agg(F.count('*').alias('retained_input'),
        F.sum(F.when(valid,1).otherwise(0)).alias('model_records')).first()
    common.require(accounting.retained_input==source_report['retained_rows'],'Retained input count changed.')
    # Regroup model-cohort trips; previous full-cohort hourly outputs remain unchanged.
    cohort=source.filter(valid)
    consistency=cohort.filter(F.col('pickup_instant').isNull()|F.col('dropoff_instant').isNull()|
        F.col('pickup_hour').isNull()|(F.col('dropoff_instant')<=F.col('pickup_instant'))|
        (F.col('dropoff_instant').cast('double')-F.col('pickup_instant').cast('double')>86400)).limit(1).count()
    common.require(consistency==0,'Duration metadata disagrees with trip timestamps.')
    hourly=(cohort.groupBy(F.col('pickup_hour').cast('long').alias('hour_epoch'),'pickup_zone_id')
            .agg(F.count('*').alias('pickup_count')))
    hourly.write.mode('errorifexists').parquet(str(out/'model_cohort_hourly'))
    hourly=spark.read.parquet(str(out/'model_cohort_hourly'))
    hours=(END-START)//3600
    coverage=hourly.agg(F.sum('pickup_count').alias('total'),F.min('hour_epoch').alias('first'),
        F.max('hour_epoch').alias('last'),F.countDistinct('hour_epoch').alias('hours')).first()
    common.require(coverage.total==accounting.model_records and coverage.first==START and
                   coverage.last==END-3600 and coverage.hours==hours,'Incomplete citywide hour coverage.')
    common.require(hourly.filter((F.col('hour_epoch')%3600!=0)|F.col('pickup_zone_id').isNull()).limit(1).count()==0,
                   'Invalid zone-hour key.')
    active=hourly.filter(F.col('hour_epoch')<TRAIN_END).select('pickup_zone_id').distinct()
    zone_table=active.join(lookup,'pickup_zone_id','left')
    common.require(zone_table.filter(F.col('pickup_borough').isNull()|
        ~F.col('pickup_borough').isin('Bronx','Brooklyn','Manhattan','Queens','Staten Island')).count()==0,
        'Unknown or non-NYC modelling zone.')
    zone_count=zone_table.count()
    common.require(1<=zone_count<=300,'Unexpected modelling zone count.')
    calendar_grid=spark.range(START,END,3600).select(F.col('id').alias('hour_epoch'))
    grid=(zone_table.crossJoin(calendar_grid).join(hourly,['pickup_zone_id','hour_epoch'],'left')
          .withColumn('zero_filled',F.col('pickup_count').isNull()).fillna({'pickup_count':0})
          .persist(StorageLevel.DISK_ONLY))
    stats=grid.agg(F.count('*').alias('rows'),F.sum('pickup_count').alias('pickups'),
                  F.sum(F.col('zero_filled').cast('long')).alias('zero_filled')).first()
    common.require(stats.rows==zone_count*hours,'Hourly grid size mismatch.')
    excluded_zone_counts=hourly.join(active,'pickup_zone_id','left_anti').groupBy('pickup_zone_id')
    omitted=[r.asDict() for r in excluded_zone_counts.agg(F.sum('pickup_count').alias('pickups')).collect()]
    common.require(stats.pickups+sum(r['pickups'] for r in omitted)==accounting.model_records,
                   'Modelling zone coverage does not reconcile.')
    print(f'Model cohort records: {accounting.model_records:,}; active training zones: {zone_count}',flush=True)
    frame=features_from_grid(grid)
    frame.write.mode('errorifexists').partitionBy('split').parquet(str(out/'temporal_features'))
    grid.unpersist(blocking=True)
    frame=spark.read.parquet(str(out/'temporal_features'))
    split_rows={r.split:int(r['count']) for r in frame.groupBy('split').count().collect()}
    common.require(all(split_rows.get(k,0)>0 for k in ('train','validation','test')),'Empty chronological split.')
    expected_hours={'train':(TRAIN_END-START)//3600-192,'validation':(VALID_END-VALID_START)//3600,
                    'test':(END-TEST_START)//3600,'embargo':48}
    common.require(split_rows=={k:v*zone_count for k,v in expected_hours.items()},'Temporal split accounting failed.')
    # These sums describe the data cohort, not evaluation accuracy.
    audit={'source_pipeline':str(pipeline_dir),'source_report_sha256':common.digest(pipeline_dir/'pipeline_report.json'),
        'input_retained_records':int(accounting.retained_input),'model_cohort_records':int(accounting.model_records),
        'additional_duration_exclusions':int(accounting.retained_input-accounting.model_records),
        'active_training_zones':zone_count,'excluded_unseen_training_zones':omitted,
        'grid_rows':int(stats.rows),'grid_elapsed_hours':hours,'zero_filled_zone_hours':int(stats.zero_filled),
        'covered_model_pickups':int(stats.pickups),'split_rows':split_rows,
        'audit_stage':'data preparation, before threshold fitting'}
    dump(out/'data_audit.json',audit)
    return frame,audit


def fit_and_evaluate(frame, out, candidate_specs=None):
    from pyspark import StorageLevel
    from pyspark.ml import Pipeline,PipelineModel
    from pyspark.ml.classification import RandomForestClassifier
    from pyspark.ml.feature import StringIndexer,VectorAssembler
    from pyspark.ml.functions import vector_to_array
    from pyspark.sql import Window,functions as F
    specs=candidate_specs or CANDIDATES
    train0=frame.filter(F.col('split')=='train')
    thresholds=learn_thresholds(train0)
    low,high=thresholds['low_max'],thresholds['medium_max']
    dump(out/'demand_thresholds.json',thresholds)
    print(f'Training-derived tiers: Low <= {low}; Medium {low+1}..{high}; High > {high}',flush=True)
    labeled=frame.withColumn('label',tier(F.col('pickup_count'),low,high))
    train=labeled.filter(F.col('split')=='train')
    validation=labeled.filter(F.col('split')=='validation')
    test=labeled.filter(F.col('split')=='test')
    counts=thresholds['training_class_counts']; n=sum(counts.values())
    weights={i:n/(3*counts[i]) for i in range(3)}
    weight=F.when(F.col('label')==0,weights[0]).when(F.col('label')==1,weights[1]).otherwise(weights[2])
    train=train.withColumn('class_weight',weight)
    majority=min(counts,key=lambda k:(-counts[k],k))
    zone_majority=(train.groupBy('pickup_zone_id','label').count()
        .withColumn('rank',F.row_number().over(Window.partitionBy('pickup_zone_id').orderBy(F.desc('count'),F.asc('label'))))
        .filter(F.col('rank')==1).select('pickup_zone_id',F.col('label').alias('zone_majority')))
    prep=Pipeline(stages=[StringIndexer(inputCol='zone_string',outputCol='zone_index',handleInvalid='error'),
        StringIndexer(inputCol='pickup_borough',outputCol='borough_index',handleInvalid='error'),
        VectorAssembler(inputCols=FEATURES,outputCol='features',handleInvalid='error')]).fit(train)
    common.require('pickup_count' not in FEATURES and 'label' not in FEATURES,'Target leakage in feature list.')
    zones=len(prep.stages[0].labels); max_bins=2**math.ceil(math.log2(max(32,zones+1)))
    fit_data=prep.transform(train).select('features','label','class_weight').persist(StorageLevel.DISK_ONLY)
    fit_rows=fit_data.count()
    common.require(fit_rows==n,'Training preprocessing changed row count.')
    validation_vector=prep.transform(validation).persist(StorageLevel.DISK_ONLY)
    val_rows=validation_vector.count()
    all_metrics=[]
    def baseline_table(part):
        return (part.join(zone_majority,'pickup_zone_id','left')
            .withColumn('global_majority',F.lit(float(majority)))
            .withColumn('lag25_baseline',tier(F.col('lag_25'),low,high))
            .withColumn('lag168_baseline',tier(F.col('lag_168'),low,high)))
    baseline_names=['global_majority','zone_majority','lag25_baseline','lag168_baseline']
    val_baselines=baseline_table(validation).persist(StorageLevel.DISK_ONLY)
    for name in baseline_names:
        result=evaluate(val_baselines,name,val_rows)
        all_metrics.append({'split':'validation','model':name,**result})
    val_baselines.unpersist(blocking=True)
    models={}; candidate_metrics=[]
    try:
        for spec in specs:
            print(f"Training {spec['name']} on {fit_rows:,} zone-hour examples...",flush=True)
            start=time.monotonic()
            model=RandomForestClassifier(numTrees=spec['numTrees'],maxDepth=spec['maxDepth'],
                maxBins=max_bins,minInstancesPerNode=10,maxMemoryInMB=128,cacheNodeIds=False,
                featureSubsetStrategy='sqrt',seed=20261117,weightCol='class_weight').fit(fit_data)
            fit_seconds=round(time.monotonic()-start,3)
            evaluation_started=time.monotonic()
            result=evaluate(model.transform(validation_vector),'prediction',val_rows)
            result.update(split='validation',model=spec['name'],fit_seconds=fit_seconds,
                          validation_seconds=round(time.monotonic()-evaluation_started,3))
            candidate_metrics.append(result); all_metrics.append(result);models[spec['name']]=model
            dump(out/f"validation_{spec['name']}.json",result)
            print(f"{spec['name']}: validation macro-F1={result['macro_f1']:.4f}",flush=True)
        # Select before inspecting any test metrics. Ties preserve candidate order.
        selected=max(candidate_metrics,key=lambda r:r['macro_f1'])['model']
        rf=models[selected]
        selected_pipeline=PipelineModel(stages=prep.stages+[rf])
        selected_pipeline.write().save(str(out/'random_forest_pipeline'))
        selection={'selected_random_forest':selected,'selection_metric':'validation macro-F1',
            'selected_before_test':True,'candidates':specs,'max_bins':max_bins,'class_weights':weights,
            'training_rows':fit_rows,'validation_rows':val_rows,
            'strongest_validation_method':max(all_metrics,key=lambda r:r['macro_f1'])['model']}
        dump(out/'model_selection.json',selection)
        # Test data first enters evaluation after model/threshold/selection artifacts are frozen.
        test_rows=test.count()
        predictions=(baseline_table(selected_pipeline.transform(test))
                     .withColumn('rf_probability',vector_to_array('probability'))
                     .persist(StorageLevel.DISK_ONLY))
        try:
            for name,column in [(selected,'prediction')]+[(name,name) for name in baseline_names]:
                result=evaluate(predictions,column,test_rows)
                all_metrics.append({'split':'test','model':name,**result})
            export=predictions.select('pickup_zone_id','pickup_borough','pickup_zone','hour_epoch',
                'target_hour_local','target_date','pickup_count',F.col('label').alias('actual_tier'),
                F.col('prediction').alias('rf_tier'),'global_majority','zone_majority','lag25_baseline','lag168_baseline',
                F.col('rf_probability')[0].alias('rf_score_low'),F.col('rf_probability')[1].alias('rf_score_medium'),
                F.col('rf_probability')[2].alias('rf_score_high'),'lag_25','lag_48','lag_168')
            export.write.mode('errorifexists').parquet(str(out/'test_predictions'))
            single_csv(export.orderBy('hour_epoch','pickup_zone_id'),out/'powerbi/test_predictions.csv')
        finally:predictions.unpersist(blocking=True)
        importance=[{'feature':name,'importance':float(value)} for name,value in zip(FEATURES,rf.featureImportances)]
        common.write_csv(out/'powerbi/feature_importance.csv',['feature','importance'],importance)
        dump(out/'metrics.json',all_metrics)
        common.write_csv(out/'powerbi/model_metrics.csv',
            ['split','model','rows','accuracy','macro_precision','macro_recall','macro_f1','weighted_f1'],
            [{k:r[k] for k in ('split','model','rows','accuracy','macro_precision','macro_recall','macro_f1','weighted_f1')}
             for r in all_metrics])
        common.write_csv(out/'powerbi/confusion_matrices.csv',
            ['split','model','actual','predicted','count'],
            [dict(split=r['split'],model=r['model'],actual=LABELS[i],predicted=LABELS[j],count=r['confusion_matrix'][i][j])
             for r in all_metrics for i in range(3) for j in range(3)])
        common.write_csv(out/'powerbi/per_class_metrics.csv',
            ['split','model','label','name','support','predicted','precision','recall','f1'],
            [{'split':r['split'],'model':r['model'],**c} for r in all_metrics for c in r['per_class']])
        return {'selection':selection,'thresholds':thresholds,'metrics':all_metrics,'test_rows':test_rows}
    finally:
        validation_vector.unpersist(blocking=True);fit_data.unpersist(blocking=True)


def self_test(spark, out):
    """Synthetic tests never contribute to reported real-data counts or model scores."""
    from pyspark.sql import functions as F
    # Dense elapsed-hour fixture: change target/future values; earlier features must stay unchanged.
    base=spark.range(230).select(F.lit(10).cast('long').alias('pickup_zone_id'),
        (F.lit(START)+F.col('id')*3600).alias('hour_epoch'),F.col('id').alias('pickup_count'),
        F.lit('Manhattan').alias('pickup_borough'),F.lit('Fixture').alias('pickup_zone'))
    f=features_from_grid(base)
    original=f.filter(F.col('hour_epoch')==START+210*3600).first()
    common.require(original.lag_25==185 and original.lag_48==162 and original.lag_168==42,
                   'Lag timing test failed.')
    common.require(abs(original.mean_6_delayed-182.5)<1e-9 and abs(original.mean_168_delayed-101.5)<1e-9,
                   'Rolling window exclusion test failed.')
    changed=base.withColumn('pickup_count',F.when(F.col('hour_epoch')>=START+210*3600,99999).otherwise(F.col('pickup_count')))
    updated=features_from_grid(changed).filter(F.col('hour_epoch')==START+210*3600).first()
    for field in ('lag_25','lag_48','lag_168','mean_6_delayed','mean_24_delayed','mean_168_delayed'):
        common.require(original[field]==updated[field],f'Future information leaked into {field}.')
    common.require(f.count()==38,'Warmup removal failed.')
    dst_start=epoch('2025-03-09T00:00:00');dst_end=epoch('2025-03-10T00:00:00')
    common.require((dst_end-dst_start)//3600==23,'DST calendar grid is incorrect.')
    common.require((END-START)//3600==2879,'January-April grid is incorrect.')
    labels=range(3)
    # Hand-calculated asymmetric matrix catches accidental weighted-F1-as-macro-F1.
    result=scores_from_matrix([[8,2,0],[1,1,0],[0,1,1]])
    expected=((16/19)+(2/6)+(2/3))/3
    common.require(abs(result['macro_f1']-expected)<1e-12,'Macro-F1 calculation failed.')
    counts=spark.createDataFrame([(0,),(0,),(1,),(2,),(10,),(20,)],'pickup_count long')
    cut=learn_thresholds(counts)
    common.require(cut['low_max']<cut['medium_max'],'Tier threshold test failed.')
    fixture=[]
    for split,offset in [('train',0),('validation',10000),('test',20000)]:
        for i in range(180):
            count=(0,2,10)[i%3]
            fixture.append((10,'Manhattan','Fixture',START+(offset+i)*3600,count,'10',split,
                0.0,1.0,0.0,1.0,0.0,float(count),float(count),float(count),float(count),float(count),float(count)))
    schema=('pickup_zone_id long, pickup_borough string, pickup_zone string, hour_epoch long, pickup_count long, '
        'zone_string string, split string, hour_sin double, hour_cos double, weekday_sin double, weekday_cos double, '
        'weekend double, lag_25 double, lag_48 double, lag_168 double, mean_6_delayed double, mean_24_delayed double, mean_168_delayed double')
    data=spark.createDataFrame(fixture,schema).withColumn('target_hour_local',F.col('hour_epoch').cast('string'))
    data=data.withColumn('target_date',F.to_date(F.col('hour_epoch').cast('timestamp')))
    fit_dir=out/'tiny_model';fit_dir.mkdir();(fit_dir/'powerbi').mkdir()
    report=fit_and_evaluate(data,fit_dir,[dict(name='synthetic_rf',numTrees=3,maxDepth=2)])
    common.require(report['test_rows']==180,'Synthetic model evaluation lost rows.')
    from pyspark.ml import PipelineModel
    reloaded=PipelineModel.load(str(fit_dir/'random_forest_pipeline'))
    common.require(reloaded.transform(data.filter(F.col('split')=='test')).count()==180,'Model reload failed.')
    dump(out/'self_test.json',{'status':'passed','data':'synthetic only; not real forecast evidence',
        'checks':['past-only lags','delayed rolling windows','future-mutation invariance','DST hours',
                  'macro-F1 arithmetic','training thresholds','RF fit/evaluate/save/reload','CSV exports']})
    print('Forecast transformation and model self-tests passed (synthetic only).',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pipeline-run',type=Path,default=DEFAULT_RUN)
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    common.require(os.geteuid()!=0,'Run as a non-root project user without sudo.')
    common.require(Path(sys.prefix)==common.ROOT/'envs/bigdata','Source the Big Data env.sh first.')
    common.require(os.environ.get('JAVA_HOME')==str(common.BASE/'jdk-21'),'Source env.sh first.')
    common.guard()
    pipeline_dir=args.pipeline_run
    common.check_path(pipeline_dir)
    common.require(pipeline_dir.is_relative_to(common.BASE/'outputs'),'Pipeline must be inside Big Data outputs.')
    common.require((pipeline_dir/'pipeline_report.json').is_file(),'Completed pipeline report is missing.')
    common.require(shutil.disk_usage(common.ROOT).free>=15*1024**3,'At least 15 GiB free is required.')
    lock_path=common.BASE/'tlc_first_month.lock';common.check_path(lock_path)
    lock=lock_path.open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    out=common.BASE/'outputs'/f'tlc_forecast_{stamp}';out.mkdir(mode=0o700)
    for name in ('self_test','powerbi'):(out/name).mkdir()
    dump(out/'protocol.json',PROTOCOL)
    dump(out/'run_started.json',{'script_sha256':common.digest(Path(__file__)),
         'helper_sha256':common.digest(Path(common.__file__)),'pipeline_dir':str(pipeline_dir)})
    print(f'Forecast output directory: {out}',flush=True)
    from pyspark.sql import SparkSession
    spark=(SparkSession.builder.appName('CloudPulse historical taxi demand forecast').master('local[2]')
        .config('spark.driver.host','127.0.0.1').config('spark.driver.bindAddress','127.0.0.1')
        .config('spark.ui.enabled','false').config('spark.sql.session.timeZone','America/New_York')
        .config('spark.sql.shuffle.partitions','16')
        .config('spark.sql.files.maxPartitionBytes',str(64*1024**2))
        .config('spark.sql.warehouse.dir',(out/'warehouse').as_uri()).getOrCreate())
    start=time.monotonic()
    try:
        spark.sparkContext.setLogLevel('WARN')
        common.require(spark.version=='4.3.0',f'Unexpected Spark version: {spark.version}')
        self_test(spark,out/'self_test')
        if args.self_test:return
        print('Preparing the real model cohort and chronological feature grid...',flush=True)
        frame,audit=prepare_data(spark,pipeline_dir,out)
        result=fit_and_evaluate(frame,out)
        selected=result['selection']['selected_random_forest']
        test_results=[r for r in result['metrics'] if r['split']=='test']
        rf_test=next(r for r in test_results if r['model']==selected)
        best_baseline=max((r for r in test_results if r['model']!=selected),key=lambda r:r['macro_f1'])
        report={'status':'completed','protocol':PROTOCOL,'data_audit':audit,**result,
            'elapsed_seconds':round(time.monotonic()-start,3),'spark':spark.version,
            'best_test_baseline':best_baseline['model'],
            'rf_minus_best_test_baseline_macro_f1':rf_test['macro_f1']-best_baseline['macro_f1'],
            'accuracy_scope':'April 2025 demand-tier classification on covered zone-hours under the recorded protocol; not IVP detection accuracy or validated congestion accuracy.'}
        dump(out/'forecast_report.json',report)
        print('\nFORECAST EVALUATION COMPLETE',flush=True)
        print(f"Model cohort records: {audit['model_cohort_records']:,}")
        print(f"Extra duration exclusions: {audit['additional_duration_exclusions']:,}")
        print(f"Active zones: {audit['active_training_zones']}; split rows: {audit['split_rows']}")
        print(f'Selected Random Forest: {selected}')
        for r in test_results:
            print(f"TEST {r['model']}: accuracy={r['accuracy']:.4f} | macro-F1={r['macro_f1']:.4f}")
        print(f"RF minus strongest test baseline macro-F1: {report['rf_minus_best_test_baseline_macro_f1']:+.4f}")
        print(f'Report: {out}/forecast_report.json')
        print(f'Model: {out}/random_forest_pipeline')
        print(f'Power BI exports: {out}/powerbi')
        print('These are historical taxi-demand tier results, not road-congestion or IVP accuracy.')
    except (Exception,KeyboardInterrupt) as error:
        dump(out/'failure.json',{'completed':False,'error':str(error)})
        raise
    finally:spark.stop()


if __name__=='__main__':
    try:main()
    except (Exception,KeyboardInterrupt) as error:
        import traceback
        traceback.print_exc()
        print(f'\nFORECAST RUN STOPPED: {error}',flush=True)
        sys.exit(1)
