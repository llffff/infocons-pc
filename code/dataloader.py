import os
import glob
import h5py
import numpy as np
import torch
import json
import cv2
import pickle
from torch.utils.data import Dataset
from torch.utils.data import DataLoader

def load_data_cls(data_dir, partition):
    # download_modelnet40()
    # BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    # DATA_DIR = os.path.join(BASE_DIR, 'data')
    DATA_DIR = data_dir
    
    all_data = []
    all_label = []
    for h5_name in glob.glob(os.path.join(DATA_DIR, 'modelnet40_ply_hdf5_2048', '*%s*.h5'%partition)):
        f = h5py.File(h5_name, 'r+')
        data = f['data'][:].astype('float32')
        label = f['label'][:].astype('int64')
        f.close()
        all_data.append(data)
        all_label.append(label)
    all_data = np.concatenate(all_data, axis=0)
    all_label = np.concatenate(all_label, axis=0)
    return all_data, all_label

from data_utils import Normalize, toTensor, RandomNoise, RandomRotate
from torchvision import transforms
default_transform = transforms.Compose([Normalize(), toTensor()])
train_transform = transforms.Compose([Normalize(), RandomNoise(), RandomRotate(), toTensor()])
                                     
class ModelNet40(Dataset):
    def __init__(self, num_points, partition='train', data_dir='../dgcnn.pytorch/data',):
        self.data, self.label = load_data_cls(data_dir, partition)
        self.num_points = num_points
        self.partition = partition        

    def __getitem__(self, item):
        pointcloud = self.data[item][:,:3]
        label = self.label[item]
        
        if self.partition == 'train':
            np.random.shuffle(pointcloud)
            pointcloud = pointcloud[:self.num_points]
            pointcloud = train_transform(pointcloud)
        else:
            pointcloud = pointcloud[:self.num_points]
            pointcloud = default_transform(pointcloud)
            
        return pointcloud, label

    def __len__(self):
        return self.data.shape[0]


def get_loader(args):
    """
    Get the data loader for ModelNet40 dataset.
    """

    train_loader = DataLoader(ModelNet40(partition='train', num_points=args.num_points,data_dir=args.data_dir), num_workers=8,
                                batch_size=args.batch_size, shuffle=True, drop_last=True)
    test_loader = DataLoader(ModelNet40(partition='test', num_points=args.num_points,data_dir=args.data_dir), num_workers=8,
                                batch_size=args.test_batch_size, shuffle=True, drop_last=False)
        
    return train_loader, test_loader

