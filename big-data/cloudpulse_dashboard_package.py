#!/usr/bin/env python3
"""Build a portable Power BI project from existing CloudPulse results.

Run on the Pi after sourcing /mnt/cloudpulse-data/app/bigdata/env.sh.
No downloads, Spark jobs, retraining, service changes or source-file edits.
Power BI Desktop on Windows must refresh, verify and save the final .pbix.
"""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import sys
import uuid
import zipfile
from zoneinfo import ZoneInfo

import cloudpulse_tlc_first_month as common

VERSION = '1.0'
PIPELINE = common.BASE / 'outputs/tlc_pipeline_20261117T180712_438764Z'
FORECAST = common.BASE / 'outputs/tlc_forecast_20261117T182541_507213Z'
LABELS = ('Low', 'Medium', 'High')
BASELINES = ('global_majority', 'zone_majority', 'lag25_baseline', 'lag168_baseline')
SCHEMA = 'https://developer.microsoft.com/json-schemas/fabric/'
SCHEMAS = {
    'pbip': 'pbip/pbipProperties/1.0.0/schema.json',
    'pbir': 'item/report/definitionProperties/2.0.0/schema.json',
    'pbism': 'item/semanticModel/definitionProperties/1.0.0/schema.json',
    'report': 'item/report/definition/report/3.1.0/schema.json',
    'page': 'item/report/definition/page/2.0.0/schema.json',
    'pages': 'item/report/definition/pagesMetadata/1.0.0/schema.json',
    'visual': 'item/report/definition/visualContainer/2.0.0/schema.json',
    'version': 'item/report/definition/versionMetadata/1.0.0/schema.json',
}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def integer(value):
    number = float(value)
    require(math.isfinite(number) and number.is_integer(), f'Invalid integer: {value}')
    return int(number)


def close(a, b, label):
    require(math.isfinite(float(a)) and math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=1e-10),
            f'Mismatch in {label}: {a} != {b}')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write('\n')


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        yield from csv.DictReader(handle)


def write_csv(path, fields, data):
    with path.open('x', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(data)


def matrix_scores(matrix):
    n = sum(map(sum, matrix))
    require(n > 0, 'No prediction rows.')
    per_class = []
    for i in range(3):
        actual = sum(matrix[i])
        predicted = sum(row[i] for row in matrix)
        tp = matrix[i][i]
        per_class.append(dict(label=i, name=LABELS[i], support=actual, predicted=predicted,
            precision=tp/predicted if predicted else 0,
            recall=tp/actual if actual else 0,
            f1=2*tp/(actual+predicted) if actual+predicted else 0))
    return dict(rows=n, accuracy=sum(matrix[i][i] for i in range(3))/n,
        macro_f1=sum(r['f1'] for r in per_class)/3, per_class=per_class)


def check_unique(data, key, label):
    require(len({r[key] for r in data}) == len(data), f'Duplicate {label}.')


def prepare_data(pipeline, forecast, root):
    """Stream actual CSVs, verify accounting, and emit normalized model inputs."""
    p = read_json(pipeline/'pipeline_report.json')
    f = read_json(forecast/'forecast_report.json')
    require(p['status'] == f['status'] == 'completed', 'Both source runs must be complete.')
    audit = f['data_audit']
    require(audit['source_report_sha256'] == common.digest(pipeline/'pipeline_report.json'),
            'Forecast was not built from this exact pipeline report.')
    require(p['retained_rows'] == audit['input_retained_records'], 'Input cohort mismatch.')
    require(audit['model_cohort_records'] + audit['additional_duration_exclusions'] == p['retained_rows'],
            'Model cohort accounting mismatch.')
    require(p['raw_rows'] == p['retained_rows'] + p['excluded_by_rules'] + p['exact_duplicate_rows_removed'],
            'Preprocessing accounting mismatch.')
    require(f['selection']['selected_before_test'] is True, 'Selection protocol is not confirmed.')
    require(f['protocol']['version'] == 'delayed_pickup_forecast_v1', 'Unsupported forecast protocol.')
    selected = f['selection']['selected_random_forest']
    metrics = [r for r in f['metrics'] if r['split'] == 'test']
    require({r['model'] for r in metrics} == {selected, *BASELINES} and len(metrics) == 5,
            'Expected selected RF and four test baselines.')
    metric_map = {r['model']: r for r in metrics}
    rf = metric_map[selected]
    baseline = max((r for r in metrics if r['model'] != selected), key=lambda r:r['macro_f1'])
    close(f['rf_minus_best_test_baseline_macro_f1'], rf['macro_f1']-baseline['macro_f1'], 'baseline improvement')
    require(f['test_rows'] == audit['split_rows']['test'], 'Test split row count mismatch.')
    for item in metrics:
        require(item['rows'] == f['test_rows'], 'Model comparison uses different test populations.')

    data_dir = root/'data'
    data_dir.mkdir()
    daily = list(rows(pipeline/'powerbi/daily_pickup_counts.csv'))
    zones = list(rows(pipeline/'powerbi/pickup_zone_counts.csv'))
    monthly = list(rows(pipeline/'powerbi/monthly_quality_counts.csv'))
    check_unique(daily, 'pickup_date', 'dates')
    check_unique(zones, 'pickup_zone_id', 'zone IDs')
    check_unique(monthly, 'month', 'months')
    require({r['month'] for r in monthly} == {'2025-01','2025-02','2025-03','2025-04'}, 'Unexpected months.')
    for label, records in [('daily',daily),('zones',zones)]:
        require(sum(integer(r['pickup_count']) for r in records) == p['retained_rows'], f'{label} total mismatch.')
    for key in ('raw_rows','excluded_by_rules','exact_duplicate_rows_removed','retained_rows'):
        require(sum(integer(r[key]) for r in monthly) == p[key], f'Monthly {key} mismatch.')
    for r in monthly:
        require(integer(r['raw_rows']) == sum(integer(r[k]) for k in
                ('excluded_by_rules','exact_duplicate_rows_removed','retained_rows')), 'Monthly accounting mismatch.')
    for r in daily:
        require('2025-01-01' <= r['pickup_date'] <= '2025-04-30', 'Daily date outside study period.')
    write_csv(data_dir/'daily.csv', list(daily[0]), daily)
    write_csv(data_dir/'zones.csv', list(zones[0]), zones)
    write_csv(data_dir/'monthly_quality.csv', list(monthly[0]), monthly)

    # This inexpensive pass verifies predictions against ALL five full-precision results.
    matrices = {name:[[0]*3 for _ in range(3)] for name in metric_map}
    zone_lookup = {}
    unique = set()
    date_counts = Counter()
    low, medium = f['thresholds']['low_max'], f['thresholds']['medium_max']
    require(0 <= low < medium, 'Invalid tier thresholds.')
    fields = ['zone_id','zone','borough','target_date','target_hour_local','hour_epoch','pickup_count',
              'actual_code','rf_code','actual_tier','rf_tier','correct']
    with (data_dir/'predictions.csv').open('x', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for r in rows(forecast/'powerbi/test_predictions.csv'):
            zone, hour = integer(r['pickup_zone_id']), integer(r['hour_epoch'])
            key = (zone,hour)
            require(key not in unique, 'Duplicate zone-hour prediction.')
            unique.add(key)
            require('2025-04-01' <= r['target_date'] <= '2025-04-30', 'Test date outside April.')
            local = datetime.fromisoformat(r['target_hour_local'])
            require(local.date().isoformat() == r['target_date'], 'Local date/hour mismatch.')
            if local.tzinfo is not None:
                require(local.utcoffset() == local.replace(tzinfo=ZoneInfo('America/New_York')).utcoffset(),
                        'Local timestamp offset differs from America/New_York.')
            require(int(local.replace(tzinfo=ZoneInfo('America/New_York')).timestamp()) == hour,
                    'Timestamp/epoch mismatch.')
            require(local.minute == local.second == local.microsecond == 0, 'Target is not hourly.')
            date_counts[r['target_date']] += 1
            mapping = (r['pickup_zone'],r['pickup_borough'])
            require(zone not in zone_lookup or zone_lookup[zone] == mapping, 'Inconsistent zone metadata.')
            zone_lookup[zone] = mapping
            actual, predicted = integer(r['actual_tier']), integer(r['rf_tier'])
            count = integer(r['pickup_count'])
            require(count >= 0, 'Negative pickup count.')
            expected = 0 if count <= low else 1 if count <= medium else 2
            require(actual == expected, 'Target tier does not match frozen thresholds.')
            for name in metric_map:
                pred = predicted if name == selected else integer(r[name])
                require(0 <= actual < 3 and 0 <= pred < 3, 'Invalid demand tier.')
                matrices[name][actual][pred] += 1
            writer.writerow(dict(zone_id=zone, zone=mapping[0], borough=mapping[1], target_date=r['target_date'],
                target_hour_local=local.replace(tzinfo=None).isoformat(sep=' '), hour_epoch=hour, pickup_count=count,
                actual_code=actual, rf_code=predicted, actual_tier=LABELS[actual], rf_tier=LABELS[predicted],
                correct=int(actual == predicted)))
    require(len(unique) == f['test_rows'], 'Prediction CSV row count differs from report.')
    require(len(zone_lookup) == audit['active_training_zones'], 'Zone count mismatch.')
    require(len(date_counts) == 30 and set(date_counts.values()) == {24*len(zone_lookup)},
            'Incomplete April zone-hour grid.')
    for name, matrix in matrices.items():
        expected = metric_map[name]
        require(matrix == expected['confusion_matrix'], f'{name}: confusion matrix mismatch.')
        computed = matrix_scores(matrix)
        for key in ('accuracy','macro_f1'):
            close(computed[key], expected[key], name+' '+key)
        for a,b in zip(computed['per_class'], expected['per_class']):
            require(a['label'] == b['label'] and a['name'] == b['name'], 'Class order mismatch.')
            for key in ('support','predicted','precision','recall','f1'):
                close(a[key], b[key], name+' class '+key)

    write_csv(data_dir/'dim_zones.csv', ['zone_id','zone','borough','zone_label'],
              [dict(zone_id=k, zone=v[0], borough=v[1],zone_label=f'{k} - {v[0]}') for k,v in sorted(zone_lookup.items())])
    write_csv(data_dir/'dim_dates.csv', ['date'], [dict(date=k) for k in sorted(date_counts)])
    names = {selected:'Random Forest', 'global_majority':'Global majority', 'zone_majority':'Zone majority',
             'lag25_baseline':'Lag 25 hours', 'lag168_baseline':'Lag 168 hours'}
    write_csv(data_dir/'model_metrics.csv', ['model','accuracy','macro_f1'],
              [dict(model=names[r['model']],accuracy=r['accuracy'],macro_f1=r['macro_f1']) for r in metrics])
    write_csv(data_dir/'rf_confusion.csv', ['actual','predicted','actual_order','predicted_order','count'],
              [dict(actual=LABELS[i],predicted=LABELS[j],actual_order=i,predicted_order=j,
                    count=rf['confusion_matrix'][i][j]) for i in range(3) for j in range(3)])
    write_csv(data_dir/'rf_per_class.csv', ['label','name','support','predicted','precision','recall','f1'], rf['per_class'])
    importance = list(rows(forecast/'powerbi/feature_importance.csv'))
    check_unique(importance,'feature','feature names')
    require({r['feature'] for r in importance} == set(f['protocol']['features']), 'Feature names differ from protocol.')
    require(all(math.isfinite(float(r['importance'])) and 0 <= float(r['importance']) <= 1 for r in importance),
            'Invalid feature importance.')
    close(sum(float(r['importance']) for r in importance), 1, 'feature importance sum')
    write_csv(data_dir/'importance.csv', ['feature','importance'], importance)
    summary = dict(raw_records=p['raw_rows'], retained_records=p['retained_rows'],
        excluded_records=p['excluded_by_rules'], duplicates_removed=p['exact_duplicate_rows_removed'],
        model_records=audit['model_cohort_records'], extra_exclusions=audit['additional_duration_exclusions'],
        active_zones=audit['active_training_zones'], test_rows=f['test_rows'], accuracy=rf['accuracy'],
        macro_f1=rf['macro_f1'], baseline_macro_f1=baseline['macro_f1'],
        improvement_points=100*(rf['macro_f1']-baseline['macro_f1']))
    write_csv(data_dir/'summary.csv', list(summary), [summary])
    methods = [
        ('Outcome', 'Historical quality-filtered NYC taxi pickup tiers. Not measured congestion, IVP accuracy or a live forecast.'),
        ('Thresholds', f'Training-derived global cutoffs: Low 0..{low}; Medium {low+1}..{medium}; High >{medium} pickups per zone-hour.'),
        ('Selected model', f'{selected}; chosen by March validation macro-F1 before April evaluation.'),
        ('Counts', 'Overview uses all preprocessing-retained Jan-Apr pickups. Forecast restricts durations to <=24h and training-active zones.'),
    ]
    for key in ('training_targets','validation_targets','test_targets','forecast_origin','availability_assumption',
                'embargo','walk_forward','zeros','lag_units','metrics','probabilities'):
        methods.append((key.replace('_',' ').title(), f['protocol'][key]))
    for key in ('authority','zone_rule','payment_rule','distance_rule','fare_rule','deduplication','interpretation_limit'):
        methods.append(('Cleaning: '+key.replace('_',' '),p['policy'][key]))
    methods.extend([
        ('Source','NYC TLC official Yellow Taxi Trip Records, January-April 2025; taxi_zone_lookup.csv.'),
        ('Remaining','Verify this project in Power BI Desktop and save .pbix; integrate Big Data website; test broader periods. No further model tuning on April.'),
    ])
    write_csv(data_dir/'methods.csv', ['order','topic','detail'],
              [dict(order=i+1,topic=a,detail=b) for i,(a,b) in enumerate(methods)])
    return p,f,summary


# Table fields use explicit source types; date tables filter only the April prediction page.
TABLES = {
    'Summary': ('summary.csv', 'raw_records:i retained_records:i excluded_records:i duplicates_removed:i model_records:i extra_exclusions:i active_zones:i test_rows:i accuracy:f macro_f1:f baseline_macro_f1:f improvement_points:f'),
    'Daily': ('daily.csv', 'pickup_date:d pickup_count:i'),
    'Zones': ('zones.csv', 'pickup_zone_id:i pickup_borough:s pickup_zone:s pickup_count:i'),
    'MonthlyQuality': ('monthly_quality.csv', 'month:s raw_rows:i excluded_by_rules:i exact_duplicate_rows_removed:i retained_rows:i'),
    'ModelMetrics': ('model_metrics.csv','model:s accuracy:f macro_f1:f'),
    'RfConfusion': ('rf_confusion.csv','actual:s predicted:s actual_order:i predicted_order:i count:i'),
    'RfPerClass': ('rf_per_class.csv','label:i name:s support:i predicted:i precision:f recall:f f1:f'),
    'Importance': ('importance.csv','feature:s importance:f'),
    'Predictions': ('predictions.csv','zone_id:i zone:s borough:s target_date:d target_hour_local:t hour_epoch:i pickup_count:i actual_code:i rf_code:i actual_tier:s rf_tier:s correct:i'),
    'DimZones': ('dim_zones.csv','zone_id:i zone:s borough:s zone_label:s'),
    'DimDates': ('dim_dates.csv','date:d'),
    'Methods': ('methods.csv','order:i topic:s detail:s'),
}
TYPES = {'i':('int64','Int64.Type'), 'f':('double','type number'), 's':('string','type text'),
         'd':('dateTime','type date'), 't':('dateTime','type datetime')}


def measure(name, expression, fmt='#,0'):
    return dict(name=name, expression=expression, formatString=fmt)


def build_model(root):
    measures = {
        'Summary': [measure('Raw records',"MAX('Summary'[raw_records])"),
            measure('Retained records',"MAX('Summary'[retained_records])"),
            measure('Model cohort',"MAX('Summary'[model_records])"),
            measure('Active zones',"MAX('Summary'[active_zones])"),
            measure('April RF accuracy',"MAX('Summary'[accuracy])",'0.00%'),
            measure('April RF macro F1',"MAX('Summary'[macro_f1])",'0.0000'),
            measure('Macro F1 gain points',"MAX('Summary'[improvement_points])",'0.00'),
            measure('April zone hours',"MAX('Summary'[test_rows])")],
        'Daily':[measure('Retained pickups',"SUM('Daily'[pickup_count])")],
        'Zones':[measure('Zone pickups',"SUM('Zones'[pickup_count])")],
        'ModelMetrics':[measure('Test accuracy',"MAX('ModelMetrics'[accuracy])",'0.00%'),
                        measure('Test macro F1',"MAX('ModelMetrics'[macro_f1])",'0.0000')],
        'RfConfusion':[measure('Zone hours',"SUM('RfConfusion'[count])")],
        'Importance':[measure('Relative importance',"MAX('Importance'[importance])",'0.0%')],
        'Predictions':[measure('Filtered zone hours',"COUNTROWS('Predictions')"),
                       measure('Filtered pickups',"SUM('Predictions'[pickup_count])"),
                       measure('Filtered accuracy',"AVERAGE('Predictions'[correct])",'0.00%')],
    }
    dax = ["VAR N = COUNTROWS('Predictions')"]
    for i in range(3):
        for prefix, conditions in [('A',[f"'Predictions'[actual_code] = {i}"]),
                                  ('P',[f"'Predictions'[rf_code] = {i}"]),
                                  ('T',[f"'Predictions'[actual_code] = {i}",f"'Predictions'[rf_code] = {i}"])]:
            dax.append(f"VAR {prefix}{i} = CALCULATE(COUNTROWS('Predictions'), "+
                       ', '.join(f'KEEPFILTERS({c})' for c in conditions)+')')
    dax.append('RETURN IF(N = 0, BLANK(), ('+' + '.join(f'DIVIDE(2*T{i}, A{i}+P{i}, 0)' for i in range(3))+')/3)')
    measures['Predictions'].append(measure('Filtered macro F1','\n'.join(dax),'0.0000'))
    tables = []
    for table,(filename,definitions) in TABLES.items():
        columns, conversions = [], []
        for entry in definitions.split():
            name,kind = entry.split(':')
            c = dict(name=name, dataType=TYPES[kind][0], sourceColumn=name, summarizeBy='none')
            if kind=='i': c['formatString']='#,0'
            if kind=='f': c['formatString']='0.0000'
            if kind=='d': c['formatString']='yyyy-MM-dd'
            if kind=='t': c['formatString']='yyyy-MM-dd HH:mm'
            if table=='RfPerClass' and name in ('precision','recall','f1'): c['formatString']='0.0%'
            if table=='RfConfusion' and name in ('actual','predicted'): c['sortByColumn']=name+'_order'
            if table=='RfPerClass' and name=='name': c['sortByColumn']='label'
            columns.append(c)
            conversions.append('{"'+name+'", '+TYPES[kind][1]+'}')
        m = ['let',f'    Source = Csv.Document(File.Contents(DataFolder & "/{filename}"), [Delimiter=",", Encoding=65001, QuoteStyle=QuoteStyle.Csv]),',
            '    Headers = Table.PromoteHeaders(Source, [PromoteAllScalars=true]),',
            '    Typed = Table.TransformColumnTypes(Headers, {'+', '.join(conversions)+'}, "en-US")',
            'in', '    Typed']
        tables.append(dict(name=table, columns=columns, partitions=[dict(name=table,mode='import',source=dict(type='m',expression=m))],
                           measures=measures.get(table,[])))
    model = {'name':'CloudPulse','compatibilityLevel':1600,'model':{
        'culture':'en-US','defaultPowerBIDataSourceVersion':'powerBI_V3',
        'dataAccessOptions':{'legacyRedirects':True,'returnErrorValuesAsNull':True},
        'expressions':[{'name':'DataFolder','kind':'m','expression':
            '"C:/CloudPulse_PowerBI/data" meta [IsParameterQuery=true, Type="Text", IsParameterQueryRequired=true]'}],
        'tables':tables,'relationships':[
            dict(name='PredictionZone',fromTable='Predictions',fromColumn='zone_id',toTable='DimZones',toColumn='zone_id',
                 fromCardinality='many',toCardinality='one',crossFilteringBehavior='oneDirection',isActive=True),
            dict(name='PredictionDate',fromTable='Predictions',fromColumn='target_date',toTable='DimDates',toColumn='date',
                 fromCardinality='many',toCardinality='one',crossFilteringBehavior='oneDirection',isActive=True)]}}
    folder = root/'CloudPulse.SemanticModel'
    write_json(folder/'definition.pbism',{'$schema':SCHEMA+SCHEMAS['pbism'],'version':'1.0','settings':{'qnaEnabled':False}})
    write_json(folder/'model.bim',model)
    return model


def expr(value):
    if isinstance(value,bool): value='true' if value else 'false'
    elif isinstance(value,(int,float)): value=str(value)+'D'
    else: value="'"+value.replace("'","''")+"'"
    return {'expr':{'Literal':{'Value':value}}}


def field(table, name, is_measure=False):
    return {('Measure' if is_measure else 'Column'):{'Expression':{'SourceRef':{'Entity':table}},'Property':name}}


def col(table,name): return (table,name,False)
def met(table,name): return (table,name,True)


class Report:
    def __init__(self,root):
        self.root=root/'CloudPulse.Report'
        self.pages=[]
        self.visual_count=0
        self.current=None

    def page(self,number,title,subtitle):
        name=f'page{number:02d}'
        self.pages.append(name)
        self.current=self.root/'definition/pages'/name
        write_json(self.current/'page.json',{'$schema':SCHEMA+SCHEMAS['page'], 'name':name,
            'displayName':f'{number:02d}  {title}','displayOption':'FitToPage','width':1600,'height':1000})
        self.text(title,32,18,1536,48,28,'#10243A')
        self.text(subtitle,32,70,1536,50,12,'#486176')
        self.text('CLOUDPULSE  |  Historical taxi pickup activity  |  Not measured road congestion',32,961,1536,28,10,'#486176')

    def visual(self,kind,title,x,y,w,h,roles=None,objects=None,sort=None):
        self.visual_count+=1
        name=f'visual{self.visual_count:04d}'
        v={'visualType':kind,'drillFilterOtherVisuals':True,'visualContainerObjects':{
            'title':[{'properties':{'show':expr(bool(title)), 'text':expr(title),'fontSize':expr(13),
                                     'fontColor':{'solid':{'color':expr('#10243A')}}}}],
            'background':[{'properties':{'show':expr(True),'color':{'solid':{'color':expr('#FFFFFF')}},'transparency':expr(0)}}],
            'padding':[{'properties':{side:expr(0 if kind=='textbox' else 8) for side in ('left','right','top','bottom')}}]}}
        if roles:
            query={}
            for role,refs in roles.items():
                projections=[]
                for table,prop,ism in refs:
                    projections.append({'field':field(table,prop,ism),'queryRef':table+'.'+prop,
                                        'nativeQueryRef':prop,'displayName':prop if ism else prop.replace('_',' ').title(),
                                        'active':True})
                query[role]={'projections':projections}
            v['query']={'queryState':query}
            if sort:
                ref, direction=sort
                v['query']['sortDefinition']={'sort':[{'field':field(*ref),'direction':direction}]}
        if objects:v['objects']=objects
        write_json(self.current/'visuals'/name/'visual.json',{'$schema':SCHEMA+SCHEMAS['visual'],'name':name,
            'position':dict(x=x,y=y,width=w,height=h,z=self.visual_count,tabOrder=self.visual_count),'visual':v})

    def text(self,text,x,y,w,h,size,color):
        self.visual('textbox','',x,y,w,h,objects={'general':[{'properties':{'paragraphs':[
            {'textRuns':[{'value':text,'textStyle':{'fontFamily':'Segoe UI','fontSize':f'{size}pt','color':color}}]}]}}]})

    def card(self,title,ref,x,y,w=368,h=128):
        self.visual('card',title,x,y,w,h,{'Values':[ref]},objects={
            'labels':[{'properties':{'fontSize':expr(28),'labelDisplayUnits':expr(1),'color':{'solid':{'color':expr('#007F82')}}}}],
            'categoryLabels':[{'properties':{'show':expr(False)}}]})

    def table(self,title,refs,x,y,w,h,sort=None):
        self.visual('tableEx',title,x,y,w,h,{'Values':refs},objects={
            'columnHeaders':[{'properties':{'fontSize':expr(10),'wordWrap':expr(True)}}],
            'values':[{'properties':{'fontSize':expr(10),'wordWrap':expr(True)}}]},sort=sort)

    def chart(self,kind,title,category,values,x,y,w,h,ascending=False):
        self.visual(kind,title,x,y,w,h,{'Category':[category],'Y':values},
                    sort=(category,'Ascending') if ascending else (values[0],'Descending'))

    def finish(self):
        write_json(self.root/'definition.pbir',{'$schema':SCHEMA+SCHEMAS['pbir'],'version':'4.0',
            'datasetReference':{'byPath':{'path':'../CloudPulse.SemanticModel'}}})
        write_json(self.root/'definition/version.json',{'$schema':SCHEMA+SCHEMAS['version'],'version':'2.0.0'})
        write_json(self.root/'definition/pages/pages.json',{'$schema':SCHEMA+SCHEMAS['pages'],
            'pageOrder':self.pages,'activePageName':self.pages[0]})
        write_json(self.root/'StaticResources/RegisteredResources/CloudPulseTheme.json',{
            'name':'CloudPulse','dataColors':['#00888A','#3A70A5','#F2AB4B','#7C5DA6','#D26A5C'],
            'background':'#FFFFFF','foreground':'#10243A','tableAccent':'#00888A'})
        write_json(self.root/'definition/report.json',{'$schema':SCHEMA+SCHEMAS['report'],
            'themeCollection':{'customTheme':{'name':'CloudPulseTheme','type':'RegisteredResources',
                'reportVersionAtImport':{'visual':'2.0.0','page':'2.0.0','report':'3.1.0'}}},
            'resourcePackages':[{'name':'RegisteredResources','type':'RegisteredResources','items':[
                {'name':'CloudPulseTheme','path':'CloudPulseTheme.json','type':'CustomTheme'}]}]})


def build_report(root,f):
    report=Report(root)
    report.page(1,'From taxi records to an auditable forecast',
                'January-April 2025  |  NYC yellow taxis  |  Overview totals use the preprocessing cohort; forecast results use the duration-restricted cohort.')
    for i,(title,name) in enumerate([('Official records processed','Raw records'),('Retained after preprocessing','Retained records'),
                                    ('Forecast model cohort','Model cohort'),('Training-active zones','Active zones')]):
        report.card(title,met('Summary',name),32+392*i,132)
    report.chart('lineChart','Daily retained pickups | Jan-Apr preprocessing cohort',col('Daily','pickup_date'),
                 [met('Daily','Retained pickups')],32,280,936,355,True)
    report.table('Monthly data quality | counts reconcile',
        [col('MonthlyQuality',x) for x in ('month','raw_rows','excluded_by_rules','exact_duplicate_rows_removed','retained_rows')],
        32,655,936,290,sort=(col('MonthlyQuality','month'),'Ascending'))
    report.table('Zone totals | Jan-Apr preprocessing cohort',
        [col('Zones','pickup_zone'),col('Zones','pickup_borough'),met('Zones','Zone pickups')],
        992,280,576,665,sort=(met('Zones','Zone pickups'),'Descending'))

    report.page(2,'April test performance',
                f"Frozen model: {f['selection']['selected_random_forest']}  |  Selected on March validation  |  Same April zone-hours for all five methods.")
    for i,(title,name) in enumerate([('RF test accuracy','April RF accuracy'),('RF test macro-F1','April RF macro F1'),
                                    ('Gain over best baseline | F1 points','Macro F1 gain points'),('Held-out zone-hours','April zone hours')]):
        report.card(title,met('Summary',name),32+392*i,132)
    report.chart('barChart','Test accuracy by method',col('ModelMetrics','model'),[met('ModelMetrics','Test accuracy')],32,280,752,300)
    report.chart('barChart','Test macro-F1 by method',col('ModelMetrics','model'),[met('ModelMetrics','Test macro F1')],808,280,760,300)
    report.visual('pivotTable','RF confusion | actual rows, predicted columns',32,600,488,345,
        {'Rows':[col('RfConfusion','actual')],'Columns':[col('RfConfusion','predicted')],'Values':[met('RfConfusion','Zone hours')]})
    report.table('RF per-class performance',
        [col('RfPerClass',x) for x in ('name','support','precision','recall','f1')],540,600,488,345,
        sort=(col('RfPerClass','name'),'Ascending'))
    report.chart('barChart','RF feature importance | descriptive, not causal',col('Importance','feature'),
                 [met('Importance','Relative importance')],1048,600,520,345)

    low,medium=f['thresholds']['low_max'],f['thresholds']['medium_max']
    report.page(3,'Explore the April predictions',
                f'All visuals on this page respond to the filters. Global tiers: Low 0..{low}; Medium {low+1}..{medium}; High >{medium} pickups per zone-hour.')
    for x,w,title,ref in [(32,488,'Date',col('DimDates','date')),(544,488,'Borough',col('DimZones','borough')),
                          (1056,512,'Pickup zone',col('DimZones','zone_label'))]:
        report.visual('slicer',title,x,132,w,130,{'Values':[ref]},objects={
            'data':[{'properties':{'mode':expr('Dropdown')}}],
            'selection':[{'properties':{'singleSelect':expr(False)}}]})
    for i,(title,name) in enumerate([('Filtered accuracy','Filtered accuracy'),('Filtered macro-F1 | three classes','Filtered macro F1'),
                                    ('Filtered zone-hours','Filtered zone hours'),('Observed filtered pickups','Filtered pickups')]):
        report.card(title,met('Predictions',name),32+392*i,282,368,120)
    report.chart('lineChart','Observed pickups by day | selected April dates and zones',col('DimDates','date'),
                 [met('Predictions','Filtered pickups')],32,422,1536,220,True)
    report.table('Prediction detail | observed versus RF tier',
        [col('Predictions',x) for x in ('target_hour_local','zone','borough','pickup_count','actual_tier','rf_tier','correct')],
        32,662,1536,283,sort=(col('Predictions','target_hour_local'),'Ascending'))

    report.page(4,'Methodology, scope and remaining work',
                'Read alongside the original protocol and reports in source_reports. Demand tiers are a historical proxy; no measured congestion or IVP accuracy is claimed.')
    report.table('Evaluation protocol and analysis choices | scroll to read all entries',
        [col('Methods',x) for x in ('order','topic','detail')],32,132,1536,813,
        sort=(col('Methods','order'),'Ascending'))
    report.finish()
    write_json(root/'CloudPulse.pbip',{'$schema':SCHEMA+SCHEMAS['pbip'],'version':'1.0',
        'artifacts':[{'report':{'path':'CloudPulse.Report'}}],'settings':{'enableAutoRecovery':True}})
    return report.visual_count


def validate_project(root,model):
    """Offline structural checks; does not impersonate Power BI Desktop execution."""
    tables={t['name']:t for t in model['model']['tables']}
    for name,(filename,definitions) in TABLES.items():
        with (root/'data'/filename).open(encoding='utf-8',newline='') as handle:
            header=next(csv.reader(handle))
        require(set(header)=={c['name'] for c in tables[name]['columns']},f'CSV/model fields differ: {name}')
    for rel in model['model']['relationships']:
        for end in ('from','to'):
            require(rel[end+'Column'] in {c['name'] for c in tables[rel[end+'Table']]['columns']},'Invalid relationship.')
    for path in (root/'CloudPulse.Report/definition/pages').glob('*/visuals/*/visual.json'):
        visual=read_json(path)
        pos=visual['position']
        require(pos['x']>=0 and pos['y']>=0 and pos['x']+pos['width']<=1600 and pos['y']+pos['height']<=1000,
                f'Visual outside canvas: {path}')
        for role in visual['visual'].get('query',{}).get('queryState',{}).values():
            for projection in role['projections']:
                kind,value=next(iter(projection['field'].items()))
                table=tables[value['Expression']['SourceRef']['Entity']]
                collection=table['measures'] if kind=='Measure' else table['columns']
                require(value['Property'] in {v['name'] for v in collection},f'Unresolved visual field: {path}')


LAUNCHER = r'''@echo off
setlocal
set "CLOUDPULSE_PROJECT_DIR=%~dp0"
powershell.exe -NoProfile -Command "$ErrorActionPreference='Stop'; $root=$env:CLOUDPULSE_PROJECT_DIR; $path=Join-Path $root 'CloudPulse.SemanticModel\model.bim'; $m=Get-Content -LiteralPath $path -Raw -Encoding UTF8 | ConvertFrom-Json; $data=(Join-Path $root 'data').Replace('\','/'); $q=[string][char]34; $escaped=$data.Replace($q,$q+$q); $parameter=@($m.model.expressions | Where-Object name -eq 'DataFolder'); if($parameter.Count -ne 1){throw 'Missing DataFolder parameter'}; $parameter[0].expression=$q+$escaped+$q+' meta [IsParameterQuery=true, Type='+$q+'Text'+$q+', IsParameterQueryRequired=true]'; $json=$m | ConvertTo-Json -Depth 100; [System.IO.File]::WriteAllText($path,$json,(New-Object System.Text.UTF8Encoding($false))); Start-Process -FilePath (Join-Path $root 'CloudPulse.pbip')"
if errorlevel 1 (
  echo.
  echo Could not open the project. Read README.txt for the manual alternative.
  pause
  exit /b 1
)
echo In Power BI Desktop: Home - Refresh. Then verify all pages and save as .pbix.
endlocal
'''


def write_instructions(root,summary,forecast):
    (root/'OPEN_CLOUDPULSE.cmd').write_bytes(LAUNCHER.replace('\n','\r\n').encode('utf-8'))
    readme=f'''CLOUDPULSE - POWER BI PROJECT

This is a populated project definition and real-data package, not a finished .pbix.
Native Power BI Desktop import, DAX/M execution, rendering and filter QA are still required.
No model is retrained. The original reports and data on the Pi remain unchanged.

OPEN ON WINDOWS
1. Install/open Microsoft Power BI Desktop (standard edition, not Report Server).
2. Extract the entire ZIP to a normal local folder. Do not open files inside the ZIP.
3. Close any already-open copy of this project, then double-click OPEN_CLOUDPULSE.cmd.
   It sets only this project's DataFolder parameter to the extracted data directory,
   then opens CloudPulse.pbip using your existing Windows file association.
   It does not install anything, elevate privileges, or change PowerShell policies.
4. In Power BI Desktop choose Home > Refresh; wait until all tables load.
   A project opened without a data cache initially shows empty visuals.
   If Desktop requests a privacy level for these local source files, choose Private.
5. Check the four pages, then File > Save as > Power BI file (*.pbix).
   Save as CloudPulse_Demand_Analytics.pbix. Keep the extracted CSV folder for refreshes.

MANUAL ALTERNATIVE IF THE LAUNCHER CANNOT RUN
Open CloudPulse.pbip from Power BI Desktop. In Transform data > Edit parameters,
set DataFolder to the full extracted data path, for example
C:/Users/Aman Narula/Downloads/CloudPulse_PowerBI/data
(Use the actual folder you extracted.) Apply changes and Refresh.
If Desktop cannot open PBIP, update standard Power BI Desktop; if your version
shows a Power BI Project/PBIR preview option in Options > Preview features, enable
the relevant option and restart Desktop. Do not rename .pbip to .pbix.

VERIFICATION CHECKLIST
[ ] Overview raw records: {summary['raw_records']:,}
[ ] Overview retained records: {summary['retained_records']:,}
[ ] Model cohort: {summary['model_records']:,}; extra duration exclusions: {summary['extra_exclusions']:,}
[ ] Training-active zones: {summary['active_zones']:,}
[ ] April accuracy: {summary['accuracy']:.2%}; macro-F1: {summary['macro_f1']:.4f}
[ ] April zone-hours: {summary['test_rows']:,}; gain: {summary['improvement_points']:.2f} macro-F1 points
[ ] Confusion rows are actual, columns predicted, ordered Low/Medium/High.
[ ] Clear all Explore April filters: counts and accuracy match the full April results.
[ ] Select one date: {24*summary['active_zones']:,} zone-hours if all zones selected.
[ ] Select one date AND one zone: 24 zone-hours. Clear filters to restore all rows.
[ ] Overview and full-test evaluation intentionally stay unchanged by April-page slicers.
[ ] Methods table is scrollable and protocol/source files are included.
[ ] Save, close and reopen the .pbix; charts and filters still work.

SCOPES
Overview: quality-filtered Jan-Apr 2025 retained pickups, including durations >24h.
Forecast: further restrict durations to <=24h; model features use training-active
zones and historical delayed counts. Metrics are on April zone-hours, not on
14 million individual trip classifications. A tier is a count range, not measured
road congestion. Zero-filled hours depend on archive coverage. RF importance is
descriptive, not causal. Test results must not be used for further model selection.

FILES
CloudPulse.pbip / CloudPulse.Report / CloudPulse.SemanticModel: editable native project.
data/: normalized CSVs generated from real saved outputs; no synthetic dashboard rows.
source_reports/: frozen pipeline and forecast reports, policy, protocol, input provenance.
package_validation.json: accounting and metric checks completed by this builder.
manifest.json: hashes of source files and package payload before Windows path setup.
The launcher edits model.bim locally; its original package hash will then differ by design.

NEXT PROJECT TASKS
After native Desktop verification and .pbix saving: Big Data website integration,
deployment/refresh checks and broader temporal/external validation. Existing IVP
and PiCloud deployments are not changed by this package.

Source forecast run: {forecast.name}
NYC TLC: https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page
Power BI projects: https://learn.microsoft.com/en-us/power-bi/developer/projects/projects-overview
PBIR: https://learn.microsoft.com/en-us/power-bi/developer/embedded/projects-enhanced-report-format
Semantic model: https://learn.microsoft.com/en-us/power-bi/developer/projects/projects-dataset
'''
    (root/'README.txt').write_text(readme,encoding='utf-8')


def source_files(pipeline,forecast):
    names=[pipeline/'pipeline_report.json',pipeline/'policy.json',pipeline/'input_manifest.json',
           *[pipeline/'powerbi'/n for n in ('daily_pickup_counts.csv','pickup_zone_counts.csv','monthly_quality_counts.csv')],
           *[forecast/n for n in ('forecast_report.json','protocol.json','data_audit.json','demand_thresholds.json','model_selection.json')],
           forecast/'powerbi/test_predictions.csv',forecast/'powerbi/feature_importance.csv']
    for path in names: require(path.is_file(),f'Missing source: {path}')
    return names


def build_package(pipeline,forecast,root):
    inputs=source_files(pipeline,forecast)
    hashes={str(path):common.digest(path) for path in inputs}
    root.mkdir(mode=0o700)
    print('Verifying real data totals and all five models against exported predictions...',flush=True)
    p,f,summary=prepare_data(pipeline,forecast,root)
    print('Building four Power BI pages and the CSV-backed semantic model...',flush=True)
    model=build_model(root)
    visual_count=build_report(root,f)
    validate_project(root,model)
    source_dir=root/'source_reports'
    source_dir.mkdir()
    for path in inputs:
        if path.suffix=='.json':
            prefix='pipeline_' if path.parent==pipeline else 'forecast_'
            shutil.copyfile(path,source_dir/(prefix+path.name))
    write_instructions(root,summary,forecast)
    for path in inputs:
        require(hashes[str(path)]==common.digest(path),f'Source changed during packaging: {path}')
    validation=dict(status='package_built',builder_version=VERSION,real_data_only=True,
        verified=['source pipeline hash','preprocessing accounting','monthly/daily/zone totals',
                  'unique complete April zone-hour grid','all five confusion matrices',
                  'all five accuracy/macro-F1/per-class results','visual fields','CSV schemas','model relationships','canvas bounds'],
        pages=4,visuals=visual_count,summary=summary,
        native_desktop_validated=False,pbix_created=False,
        remaining=['Power BI Desktop refresh, render and filter QA','Save final .pbix','Big Data web integration'])
    write_json(root/'package_validation.json',validation)
    payload={str(path.relative_to(root)):common.digest(path) for path in sorted(root.rglob('*')) if path.is_file()}
    write_json(root/'manifest.json',dict(builder_version=VERSION,created_utc=datetime.now(timezone.utc).isoformat(),
        source_sha256=hashes,payload_sha256=payload,
        note='Locally computed reproducibility hashes. model.bim is intentionally updated with the Windows data path on first open.'))
    return validation


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pipeline-dir',type=Path,default=PIPELINE)
    parser.add_argument('--forecast-dir',type=Path,default=FORECAST)
    args=parser.parse_args()
    require(os.geteuid()!=0,'Run as a non-root project user without sudo.')
    require(Path(sys.prefix)==common.ROOT/'envs/bigdata','Source /mnt/cloudpulse-data/app/bigdata/env.sh first.')
    common.guard()
    for source in (args.pipeline_dir,args.forecast_dir):
        require(source.is_absolute() and source.is_relative_to(common.BASE/'outputs'),'Sources must be Big Data output directories.')
        common.check_path(source)
    inputs=source_files(args.pipeline_dir,args.forecast_dir)
    for path in inputs:common.check_path(path)
    destination=common.BASE/'powerbi'
    common.check_path(destination)
    destination.mkdir(mode=0o700,exist_ok=True)
    require(shutil.disk_usage(destination).free>1024**3,'At least 1 GiB free is required.')
    tag=args.forecast_dir.name.removeprefix('tlc_forecast_')
    require(tag and all(c.isalnum() or c=='_' for c in tag),'Invalid forecast folder name.')
    final=destination/('CloudPulse_PowerBI_'+tag)
    archive=final.with_suffix('.zip')
    require(not final.exists() and not archive.exists(),f'Package already exists; preserved: {final}')
    partial=destination/('.dashboard_build_'+uuid.uuid4().hex)
    archive_partial=destination/('.dashboard_zip_'+uuid.uuid4().hex)
    try:
        validation=build_package(args.pipeline_dir,args.forecast_dir,partial)
        common.guard()
        with zipfile.ZipFile(archive_partial,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            for path in sorted(partial.rglob('*')):
                if path.is_file():z.write(path,'CloudPulse_PowerBI/'+str(path.relative_to(partial)))
        with zipfile.ZipFile(archive_partial) as z:require(z.testzip() is None,'ZIP integrity check failed.')
        partial.rename(final)
        archive_partial.rename(archive)
    except BaseException:
        print(f'Build stopped; sources preserved. Any partial files remain under {partial}',file=sys.stderr)
        raise
    s=validation['summary']
    print('\nPOWER BI PROJECT PACKAGE BUILT')
    print(f"Verified {s['test_rows']:,} real April zone-hours across all five models.")
    print(f"RF accuracy: {s['accuracy']:.2%}; macro-F1: {s['macro_f1']:.4f}")
    print(f"Pages: 4; ZIP: {archive}")
    print(f'ZIP SHA-256: {common.digest(archive)}')
    print('Next: copy ZIP to Windows, extract, run OPEN_CLOUDPULSE.cmd, Refresh in Power BI Desktop.')
    print('Native Desktop checks and final .pbix saving remain. No training or service changes were made.')


if __name__=='__main__':
    try:main()
    except Exception as error:
        print(f'PACKAGE STOPPED: {error}',file=sys.stderr)
        sys.exit(1)
