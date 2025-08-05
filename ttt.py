import torch
import pandas as pd
import h5py

# CTransPath = 'RESULTS_DIRECTORY/CTrans/pt_files/TCGA-2V-A95S-01Z-00-DX1.9DFA6FC7-87A6-4C14-9A39-E3F12B01C4D4_20x.pt'
# privatePath = CTransPath.replace('CTrans','Private')
# uniPath = CTransPath.replace('CTrans','uni')
# resnetPath = CTransPath.replace('CTrans','resnet')

# print('CTransPath',torch.load(CTransPath).shape)
# print('privatePath',torch.load(privatePath).shape)
# print('uniPath',torch.load(uniPath).shape)
# print('resnetPath',torch.load(resnetPath).shape)


# print(pd.read_csv('RESULTS_DIRECTORY/CTrans/predicts/TCGA-2V-A95S-01Z-00-DX1.csv').shape)


h5_path = 'ExternalDataCrc/RESULTS_DIRECTORY/CTrans/patches/D19A2919-B30-C0101_20x.h5'
with h5py.File(h5_path, 'r') as file:
    patche_list = file['coords'][:]
    patch_level = file['coords'].attrs['patch_level']
    patch_size = file['coords'].attrs['patch_size']
    print('patches:',patche_list.shape,patch_level,patch_size)

patches_origin_path = h5_path.replace('patches','patches_origin')
with h5py.File(patches_origin_path, 'r') as file:
    patche_list = file['coords'][:]
    patch_level = file['coords'].attrs['patch_level']
    patch_size = file['coords'].attrs['patch_size']
    print('patches_origin_path:',patche_list.shape,patch_level,patch_size)