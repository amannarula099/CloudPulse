"""Normalized road occupancy, deliberately excluding unobserved predictions."""
import cv2
import numpy as np

def inside(point,polygon):
    return cv2.pointPolygonTest(np.asarray(polygon,dtype=np.float32),tuple(map(float,point)),False)>=0

def occupancy(tracks,polygon,width,height):
    return sum(bool(t.confirmed and t.observed and inside(((t.observed_box[0]+t.observed_box[2])/2/width,t.observed_box[3]/height),polygon)) for t in tracks)
