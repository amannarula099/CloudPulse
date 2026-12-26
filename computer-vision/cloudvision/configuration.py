"""Shared explicit analysis settings; presets are opt-in and clip-specific."""
from copy import deepcopy
import math
from .counting import DEFAULT_LINES

SAMPLE_PRESET = 'traffic_test_two_carriageways'
PRESETS = {SAMPLE_PRESET: {'lines':[
    {'name':'left','start':[30/1280,470/720],'end':[535/1280,470/720],'expected':'up'},
    {'name':'right','start':[760/1280,470/720],'end':[1250/1280,470/720],'expected':'down'}]}}
DEFAULT = {'lines':[dict(name=l.name,start=list(l.start),end=list(l.end),expected=l.expected) for l in DEFAULT_LINES],
           'polygon':[[0,0],[1,0],[1,1],[0,1]], 'preset':None,
           'confidence':.30,'nms_iou':.45,'min_hits':3,'max_age':.7,
           'band':.008,'max_gap':.5,'crops':None}

def resolve(value):
    if not isinstance(value,dict): raise ValueError('Settings must be an object')
    if set(value)-set(DEFAULT): raise ValueError('Unknown analysis settings')
    preset=value.get('preset')
    if preset is not None and preset not in PRESETS: raise ValueError('Unknown sample preset')
    result=deepcopy(DEFAULT)
    if preset: result.update(deepcopy(PRESETS[preset]))
    result.update(deepcopy(value))
    for key in ('confidence','nms_iou','max_age','band','max_gap'):
        v=result[key]
        if type(v) not in (int,float) or not math.isfinite(v): raise ValueError('Invalid '+key)
    if not 0<=result['confidence']<=1 or not 0<=result['nms_iou']<=1 or result['max_age']<=0 or result['max_gap']<=0 or result['band']<0: raise ValueError('Invalid thresholds')
    if type(result['min_hits']) is not int or result['min_hits']<1: raise ValueError('Invalid min_hits')
    crops=result['crops']
    if crops is not None:
        if not isinstance(crops,list) or len(crops)!=2: raise ValueError('Provide two normalized crops')
        for c in crops:
            if not isinstance(c,list) or len(c)!=4 or any(type(v) not in (int,float) or not math.isfinite(v) for v in c) or not (0<=c[0]<c[2]<=1 and 0<=c[1]<c[3]<=1): raise ValueError('Invalid crop')
    return result
