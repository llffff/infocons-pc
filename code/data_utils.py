import os
import numpy as np
import torch
from copy import copy


classes = {'airplane' : 0, 'bathtub' : 1, 'bed': 2, 'bench': 3, 'bookshelf':4, 'bottle':5, 'bowl' : 6, 'car':7, 'chair' : 8, 'cone' : 9, 'cup':10, 'curtain':11
           , 'desk':12, 'door':13, 'dresser':14, 'flower_pot':15, 'glass_box':16, 'guitar':17, 'keyboard':18, 'lamp':19, 'laptop':20, 'mantel':21, 'monitor':22,
           'nightstand':23, 'person':24, 'piano':25, 'plant':26, 'radio':27, 'range_hood':28, 'sink':29, 'sofa':30, 'stairs':31, 'stool':32, 'table':33, 'tent':34,
           'toilet':35, 'tv_stand':36, 'vase':37, 'wardrobe':38, 'xbox' : 39}
LABELS = [_ for _ in classes.keys()]

## normalize point cloud to unit sphere
class Normalize(object):
    def __call__(self, verts):
        normalized_points = verts - np.mean(verts, axis=0)
        # max_norm = np.max(np.sqrt(np.sum(normalized_points ** 2, axis=1)), 0) # 
        max_norm = np.max(np.linalg.norm(normalized_points, axis=1))
        normalized_points = normalized_points / max_norm
        return normalized_points
    
class NormalizeTorch(object):
    def __call__(self, verts: torch.Tensor):
        normalized_points = verts - torch.mean(verts, dim=0)
        
        max_norm = torch.max(torch.linalg.norm(normalized_points, dim=1))
        normalized_points = normalized_points / max_norm

        return normalized_points

## randomly rotate point cloud
class RandomRotate(object):

    def __call__(self, verts):
        theta = 2 * np.random.uniform() * np.pi
        rotation_mat = np.array([[np.cos(theta), 0, np.sin(theta)], [0, 1, 0], [-np.sin(theta), 0, np.cos(theta)]])
        rotated = np.matmul(verts, rotation_mat)

        return rotated

# add a random gaussian noise to point cloud
class RandomNoise(object):
    def __call__(self, verts):
        noise = np.random.normal(0, 0.01, verts.shape)
        noise = np.clip(noise, -0.05, 0.05)
        return verts + noise

class toTensor(object):

    def __call__(self, verts):
        return torch.from_numpy(verts)

