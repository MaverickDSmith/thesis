import numpy as np

def normalize(points):
    # Compute the bounding box
    min_bound = np.min(points, axis=0)
    max_bound = np.max(points, axis=0)
    center = (min_bound + max_bound) / 2
    scale = max(max_bound - min_bound)
    size = max_bound - min_bound
    pointcloud = (points - center) / scale


    return pointcloud