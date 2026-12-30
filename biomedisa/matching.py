#!/usr/bin/python3
##########################################################################
##                                                                      ##
##  Copyright (c) 2019 Philipp Lösel. All rights reserved.              ##
##                                                                      ##
##  This file is part of the open source project biomedisa.             ##
##                                                                      ##
##  Licensed under the European Union Public Licence (EUPL)             ##
##  v1.2, or - as soon as they will be approved by the                  ##
##  European Commission - subsequent versions of the EUPL;              ##
##                                                                      ##
##  You may redistribute it and/or modify it under the terms            ##
##  of the EUPL v1.2. You may not use this work except in               ##
##  compliance with this Licence.                                       ##
##                                                                      ##
##  You can obtain a copy of the Licence at:                            ##
##                                                                      ##
##  https://joinup.ec.europa.eu/page/eupl-text-11-12                    ##
##                                                                      ##
##  Unless required by applicable law or agreed to in                   ##
##  writing, software distributed under the Licence is                  ##
##  distributed on an "AS IS" basis, WITHOUT WARRANTIES                 ##
##  OR CONDITIONS OF ANY KIND, either express or implied.               ##
##                                                                      ##
##  See the Licence for the specific language governing                 ##
##  permissions and limitations under the Licence.                      ##
##                                                                      ##
##########################################################################

import numpy as np
from biomedisa.features.biomedisa_helper import *
from biomedisa.features.matching.match_helper import rotation_dice, correct_match, correct_match_majority
from tifffile import imread
from pathlib import Path
from scipy import ndimage
import pickle
import ZMPY3D as z
import argparse
import numba
import sys
import time
import shutil
import glob
import zarr
from numcodecs import Zlib
try:
    from zarr.storage import LocalStore
except:
    pass

@numba.jit(nopython=True)
def assign_labels(ref, result, labels_matrix):
    zsh, ysh, xsh = ref.shape
    for z in range(zsh):
        for y in range(ysh):
            for x in range(xsh):
                ref_value = ref[z,y,x]
                result_value = result[z,y,x]
                labels_matrix[ref_value,result_value] += 1
    return labels_matrix

@numba.jit(nopython=True)
def dice_score_(ref, result, ref_val, result_val):
    ref = ref.ravel()
    result = result.ravel()
    numerator = 0
    denominator = 0
    for k in range(ref.size):
        if ref[k]==ref_val and result[k]==result_val:
            numerator += 1
        if ref[k]==ref_val:
            denominator += 1
        if result[k]==result_val:
            denominator += 1
    dice = 2 * numerator / denominator
    return dice

@numba.jit(nopython=True)
def reduce_blocksize_fast(data, value=1, buff=10):
    zsh, ysh, xsh = data.shape
    argmin_z, argmax_z, argmin_y, argmax_y, argmin_x, argmax_x = zsh, 0, ysh, 0, xsh, 0
    for k in range(zsh):
        for l in range(ysh):
            for m in range(xsh):
                if data[k,l,m]==value:
                    argmin_x = min(argmin_x, m)
                    argmax_x = max(argmax_x, m)
                    argmin_y = min(argmin_y, l)
                    argmax_y = max(argmax_y, l)
                    argmin_z = min(argmin_z, k)
                    argmax_z = max(argmax_z, k)
    argmin_x = max(argmin_x - buff, 0)
    argmax_x = min(argmax_x + buff, xsh)
    argmin_y = max(argmin_y - buff, 0)
    argmax_y = min(argmax_y + buff, ysh)
    argmin_z = max(argmin_z - buff, 0)
    argmax_z = min(argmax_z + buff, zsh)
    return argmin_z, argmax_z, argmin_y, argmax_y, argmin_x, argmax_x

@numba.jit(nopython=True)
def get_bounding_boxes(data, labels=None, buff=10):
    zsh, ysh, xsh = data.shape
    max_label = np.int32(np.amax(data))
    boxes = np.zeros((max_label, 6), dtype=np.uint32)
    for k in range(max_label):
        boxes[k] = zsh, 0, ysh, 0, xsh, 0
    for k in range(zsh):
        for l in range(ysh):
            for m in range(xsh):
                label = data[k,l,m]
                if label>0:
                    index = label - 1
                    boxes[index,0] = min(boxes[index,0], k)
                    boxes[index,1] = max(boxes[index,1], k)
                    boxes[index,2] = min(boxes[index,2], l)
                    boxes[index,3] = max(boxes[index,3], l)
                    boxes[index,4] = min(boxes[index,4], m)
                    boxes[index,5] = max(boxes[index,5], m)
    for k in range(max_label):
        boxes[k,0] = max(boxes[k,0] - buff, 0)
        boxes[k,1] = min(boxes[k,1] + buff, zsh)
        boxes[k,2] = max(boxes[k,2] - buff, 0)
        boxes[k,3] = min(boxes[k,3] + buff, ysh)
        boxes[k,4] = max(boxes[k,4] - buff, 0)
        boxes[k,5] = min(boxes[k,5] + buff, xsh)
    return boxes

def fill_fast(particle):
    '''particle must be binary segmentation'''
    # invert
    particle = 1 - particle

    # get clusters
    s = [[[0,0,0], [0,1,0], [0,0,0]], [[0,1,0], [1,1,1], [0,1,0]], [[0,0,0], [0,1,0], [0,0,0]]]
    labeled_array, _ = ndimage.label(particle, structure=s)
    size = np.bincount(labeled_array.ravel())
    biggest_label = np.argmax(size)

    # get label with all holes filled
    particle.fill(1)
    particle[labeled_array==biggest_label] = 0

    return particle

def clean_fast(particle):
    '''particle must be binary segmentation'''
    s = [[[0,0,0], [0,1,0], [0,0,0]], [[0,1,0], [1,1,1], [0,1,0]], [[0,0,0], [0,1,0], [0,0,0]]]
    labeled_array, _ = ndimage.label(particle, structure=s)
    labeled_array += 1
    labeled_array *= particle
    labels, counts = unique(labeled_array, return_counts=True)
    arg = np.argmax(counts[1:])+1
    particle[labeled_array!=labels[arg]] = 0
    return particle

@numba.jit(nopython=True)
def remove_small_particles2(labeled_array, label_vals):
    zsh, ysh, xsh = labeled_array.shape
    for z in range(zsh):
        for y in range(ysh):
            for x in range(xsh):
                labeled_array[z,y,x] *= label_vals[labeled_array[z,y,x]]
    return labeled_array

@numba.jit(nopython=True)
def get_centroid(img):
    zsh, ysh, xsh = img.shape
    centroid_x = 0
    centroid_y = 0
    centroid_z = 0
    counter = 0
    for z in range(zsh):
        for y in range(ysh):
            for x in range(xsh):
                if img[z,y,x]:
                    centroid_z += z
                    centroid_y += y
                    centroid_x += x
                    counter += 1
    centroid_z = centroid_z / counter
    centroid_y = centroid_y / counter
    centroid_x = centroid_x / counter
    return (centroid_x, centroid_y, centroid_z)

@numba.jit(nopython=True)
def get_distances(img, centroid):
    zsh, ysh, xsh = img.shape
    counter = 0
    for z in range(1,zsh-1):
        for y in range(1,ysh-1):
            for x in range(1,xsh-1):
                if img[z,y,x]:
                    if img[z-1,y,x]==0 or img[z+1,y,x]==0 or img[z,y-1,x]==0 or img[z,y+1,x]==0 or img[z,y,x-1]==0 or img[z,y,x+1]==0:
                        counter += 1
    points = np.zeros((3,counter))
    counter = 0
    for z in range(1,zsh-1):
        for y in range(1,ysh-1):
            for x in range(1,xsh-1):
                if img[z,y,x]:
                    if img[z-1,y,x]==0 or img[z+1,y,x]==0 or img[z,y-1,x]==0 or img[z,y+1,x]==0 or img[z,y,x-1]==0 or img[z,y,x+1]==0:
                        points[0,counter] = z
                        points[1,counter] = y
                        points[2,counter] = x
                        counter += 1
    distances = np.zeros((counter))
    for k in range(counter):
        distances[k] = np.sqrt((points[0,k]-centroid[2])**2 + (points[1,k]-centroid[1])**2 + (points[2,k]-centroid[0])**2)
    return distances

@numba.jit(nopython=True)
def change_label_values(data, ref):
    zsh, ysh, xsh = data.shape
    #c = np.zeros_like(data)
    for z in range(zsh):
        for y in range(ysh):
            for x in range(xsh):
                data[z,y,x] = ref[data[z,y,x]]
    return data

@numba.jit(nopython=True)
def matched_particles(result, labels_array):
    zsh, ysh, xsh = result.shape
    #unmatched = result.copy()
    for z in range(zsh):
        for y in range(ysh):
            for x in range(xsh):
                result[z,y,x] *= labels_array[result[z,y,x]]
                #unmatched[z,y,x] *= 1 - labels_array[result[z,y,x]]
    return result#, unmatched

def get_gpu_count():
    try:
        result = subprocess.check_output(['nvidia-smi', '--query-gpu=name', '--format=csv,nounits,noheader'], encoding='utf-8')
        gpu_list = result.strip().split('\n')
        return len(gpu_list)
    except:
        print('Warning: No NVIDIA GPU detected. Defaulting to 1 device.')
        return 1

@numba.jit(nopython=True)
def nearest_neighbour(labeled_array, mask, nearest_indices):
    zsh, ysh, xsh = labeled_array.shape
    for k in range(zsh):
        for l in range(ysh):
            for m in range(xsh):
                if mask[k,l,m]==1 and labeled_array[k,l,m]==0:
                    z = nearest_indices[0,k,l,m]
                    y = nearest_indices[1,k,l,m]
                    x = nearest_indices[2,k,l,m]
                    labeled_array[k,l,m] = labeled_array[z,y,x]
    return labeled_array

def convert_to_zarr(file_path, compress=False):
    path_to_zarr = file_path + '.zarr'
    print("Converting to zarr:", os.path.basename(file_path))
    data = load_data(file_path)[0]
    save_data(path_to_zarr, data, compress=compress)

@numba.jit(nopython=True)
def init_indices(nearest_indices):
    zsh, ysh, xsh = nearest_indices.shape[1:]
    for z in range(zsh):
        for y in range(ysh):
            for x in range(xsh):
                nearest_indices[0,z,y,x] = z
                nearest_indices[1,z,y,x] = y
                nearest_indices[2,z,y,x] = x
    return nearest_indices

@numba.jit(nopython=True)
def nearest_neighbour_indices(distances, mask, nearest_indices, iterations=3):
    sqrt2, sqrt3 = np.sqrt(2), np.sqrt(3)
    zsh, ysh, xsh = distances.shape
    for i in range(iterations):
        for z in range(1,zsh):
            for y in range(1,ysh-1):
                for x in range(1,xsh-1):
                  if mask[z,y,x]==1 and distances[z,y,x]>0:
                    a1 = distances[z-1,y-1,x-1] + sqrt3
                    a2 = distances[z-1,y-1,x] + sqrt2
                    a3 = distances[z-1,y-1,x+1] + sqrt3
                    a4 = distances[z-1,y,x-1] + sqrt2
                    a5 = distances[z-1,y,x] + 1
                    a6 = distances[z-1,y,x+1] + sqrt2
                    a7 = distances[z-1,y+1,x-1] + sqrt3
                    a8 = distances[z-1,y+1,x] + sqrt2
                    a9 = distances[z-1,y+1,x+1] + sqrt3
                    a10 = distances[z,y-1,x-1] + sqrt2
                    a11 = distances[z,y-1,x] + 1
                    a12 = distances[z,y-1,x+1] + sqrt2
                    a13 = distances[z,y,x-1] + 1
                    a14 = distances[z,y,x]
                    a = [a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14]
                    b = [(z-1,y-1,x-1),
                        (z-1,y-1,x),
                        (z-1,y-1,x+1),
                        (z-1,y,x-1),
                        (z-1,y,x),
                        (z-1,y,x+1),
                        (z-1,y+1,x-1),
                        (z-1,y+1,x),
                        (z-1,y+1,x+1),
                        (z,y-1,x-1),
                        (z,y-1,x),
                        (z,y-1,x+1),
                        (z,y,x-1),
                        (z,y,x)]
                    amin = a[0]
                    zmin,ymin,xmin = b[0]
                    for k in range(1,14):
                        if a[k] < amin:
                            amin = a[k]
                            zmin,ymin,xmin = b[k]
                    if amin < np.inf:
                        distances[z,y,x] = amin
                        nearest_indices[0,z,y,x] = nearest_indices[0,zmin,ymin,xmin]
                        nearest_indices[1,z,y,x] = nearest_indices[1,zmin,ymin,xmin]
                        nearest_indices[2,z,y,x] = nearest_indices[2,zmin,ymin,xmin]
        for z in range(zsh-2,-1,-1):
            for y in range(ysh-2,0,-1):
                for x in range(xsh-2,0,-1):
                  if mask[z,y,x]==1 and distances[z,y,x]>0:
                    a1 = distances[z+1,y-1,x-1] + sqrt3
                    a2 = distances[z+1,y-1,x] + sqrt2
                    a3 = distances[z+1,y-1,x+1] + sqrt3
                    a4 = distances[z+1,y,x-1] + sqrt2
                    a5 = distances[z+1,y,x] + 1
                    a6 = distances[z+1,y,x+1] + sqrt2
                    a7 = distances[z+1,y+1,x-1] + sqrt3
                    a8 = distances[z+1,y+1,x] + sqrt2
                    a9 = distances[z+1,y+1,x+1] + sqrt3
                    a10 = distances[z,y+1,x+1] + sqrt2
                    a11 = distances[z,y+1,x] + 1
                    a12 = distances[z,y+1,x-1] + sqrt2
                    a13 = distances[z,y,x+1] + 1
                    a14 = distances[z,y,x]
                    a = [a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14]
                    b = [(z+1,y-1,x-1),
                        (z+1,y-1,x),
                        (z+1,y-1,x+1),
                        (z+1,y,x-1),
                        (z+1,y,x),
                        (z+1,y,x+1),
                        (z+1,y+1,x-1),
                        (z+1,y+1,x),
                        (z+1,y+1,x+1),
                        (z,y+1,x+1),
                        (z,y+1,x),
                        (z,y+1,x-1),
                        (z,y,x+1),
                        (z,y,x)]
                    amin = a[0]
                    zmin,ymin,xmin = b[0]
                    for k in range(1,14):
                        if a[k] < amin:
                            amin = a[k]
                            zmin,ymin,xmin = b[k]
                    if amin < np.inf:
                        distances[z,y,x] = amin
                        nearest_indices[0,z,y,x] = nearest_indices[0,zmin,ymin,xmin]
                        nearest_indices[1,z,y,x] = nearest_indices[1,zmin,ymin,xmin]
                        nearest_indices[2,z,y,x] = nearest_indices[2,zmin,ymin,xmin]
    return nearest_indices

def get_data_size(path):
    #import SimpleITK as sitk
    #image = sitk.ReadImage("image.nrrd")
    #size = image.GetSize()   # (x, y, z)
    #print(size)
    suffix = '.nrrd'
    for s in ['_small.nrrd', '_half.nrrd']:
        if s in path:
            suffix = s
    if os.path.exists(path.replace(suffix,'_small.nrrd')):
        old_size = '_small'
        old_path = path.replace(suffix,'_small.nrrd')
    elif os.path.exists(path.replace(suffix,'_half.nrrd')):
        old_size = '_half'
        old_path = path.replace(suffix,'_half.nrrd')
    elif os.path.exists(path.replace(suffix,'.nrrd')):
        old_size = ''
        old_path = path.replace(suffix,'.nrrd')
    else:
        old_size, old_path = None, None
    return old_size, old_path

@numba.jit(nopython=True)
def upscale_label(downscaled, upscaled):
    downscaled_size = downscaled.shape
    # Calculate scaling factors
    scale_z = upscaled.shape[0] / downscaled_size[0]
    scale_y = upscaled.shape[1] / downscaled_size[1]
    scale_x = upscaled.shape[2] / downscaled_size[2]
    # Iterate over each pixel in the downscaled array
    for z in range(downscaled_size[0]):
        for y in range(downscaled_size[1]):
            for x in range(downscaled_size[2]):
                value = downscaled[z,y,x]
                if value > 0:
                    x_start = int(x * scale_x)
                    x_end = int((x + 1) * scale_x)
                    y_start = int(y * scale_y)
                    y_end = int((y + 1) * scale_y)
                    z_start = int(z * scale_z)
                    z_end = int((z + 1) * scale_z)
                    upscaled[z_start:z_end, y_start:y_end, x_start:x_end] = value
    return upscaled

@numba.jit(nopython=True)
def boundary(arr):
    boundaries = np.zeros(arr.shape, np.uint8)
    zsh, ysh, xsh = arr.shape
    for k in range(1,zsh-1):
        for l in range(1,ysh-1):
            for m in range(1,xsh-1):
                value = arr[k,l,m]
                g = abs(arr[k-1,l,m]-value) + abs(arr[k+1,l,m]-value) + abs(arr[k,l-1,m]-value) + abs(arr[k,l+1,m]-value) + abs(arr[k,l,m-1]-value) + abs(arr[k,l,m+1]-value)
                if g > 0:
                    boundaries[k,l,m] = 1
    return boundaries

def generate_border(image, sigma=1, threshold=0.25):
    from scipy.ndimage import gaussian_filter
    boundaries = boundary(image)
    boundaries = boundaries.astype(np.float32)
    boundary_image = gaussian_filter(boundaries, sigma)
    boundary_image[boundary_image<=threshold]=0
    boundary_image[boundary_image>0]=1
    return boundary_image.astype(np.uint8)

def create_boundary_labels(result, mask):
    boundary_image = generate_border(result, sigma=1, threshold=0.25)

    # enlarge mask
    boundary_mask = generate_border(mask, sigma=1, threshold=0.25)
    mask[boundary_mask>0]=1

    # result and result boundaries are known areas
    mask[result>0]=0
    mask[boundary_image>0]=0

    # remove outliers
    s = [[[0,0,0], [0,1,0], [0,0,0]], [[0,1,0], [1,1,1], [0,1,0]], [[0,0,0], [0,1,0], [0,0,0]]]
    mask = mask.astype(np.uint32)
    ndimage.label(mask, structure=s, output=mask)
    lv, ln = unique(mask, return_counts=True)
    label_vals = np.zeros(int(np.amax(lv))+1, dtype=np.uint32)
    for i,l in enumerate(lv):
        if ln[i]>=100:
            label_vals[l] = 1
    mask = remove_small_particles2(mask, label_vals)
    mask[mask>0]=1
    mask = mask.astype(np.uint8)

    # invert mask
    ignore_mask = 1 - mask

    # save as multi channel label
    volume = np.stack([boundary_image, ignore_mask], axis=-1)
    return volume

@numba.jit(nopython=True)
def remove_container(a,xs,ys,ds):
    res = 15
    size = 2
    ysh,xsh = a.shape
    min_counter = np.inf
    for d in np.linspace(-size,size,res):
        for yi in np.linspace(-size,size,res):
            for xi in np.linspace(-size,size,res):
                r = (ds+d)/2
                cx = xs + xi
                cy = ys + yi
                # find smallest ring with no zeros
                counter = 0
                for y in range(ysh):
                    for x in range(xsh):
                        if r**2 <= (y-cy)**2 + (x-cx)**2 < (r+10)**2 and a[y,x]==0:
                            counter += 1
                if counter < min_counter:
                    min_counter = counter
                    min_d = (ds+d)
                    min_x = cx
                    min_y = cy
    # remove container
    for y in range(ysh):
        for x in range(xsh):
            if ((min_d-3)/2)**2 <= (y-min_y)**2 + (x-min_x)**2:
                a[y,x]=0
    return a,min_x,min_y,min_d

def label_in_ascending_order(label):
    lv = unique(label)
    print('Labels:', len(lv)-1)
    ref = np.zeros(int(np.amax(lv))+1, dtype=np.int32)
    for i, v in enumerate(lv):
        ref[v] = i
    label = change_label_values(label, ref)
    if np.amax(label) <= 255:
        label = label.astype(np.uint8)
    elif np.amax(label) <= 65535:
        label = label.astype(np.uint16)
    return label

@numba.jit(nopython=True)
def get_boundary_sizes(arr, total_boundary, embedded_boundary):
    zsh, ysh, xsh = arr.shape
    for k in range(1,zsh-1):
        for l in range(1,ysh-1):
            for m in range(1,xsh-1):
                value = arr[k,l,m]
                if value>0:
                    g = abs(arr[k-1,l,m]-value) \
                        + abs(arr[k+1,l,m]-value) \
                        + abs(arr[k,l-1,m]-value) \
                        + abs(arr[k,l+1,m]-value) \
                        + abs(arr[k,l,m-1]-value) \
                        + abs(arr[k,l,m+1]-value)
                    if g > 0:
                        total_boundary[value] += 1
                    g = min(1,float(arr[k-1,l,m]))*abs(arr[k-1,l,m]-value) \
                        + min(1,float(arr[k+1,l,m]))*abs(arr[k+1,l,m]-value) \
                        + min(1,float(arr[k,l-1,m]))*abs(arr[k,l-1,m]-value) \
                        + min(1,float(arr[k,l+1,m]))*abs(arr[k,l+1,m]-value) \
                        + min(1,float(arr[k,l,m-1]))*abs(arr[k,l,m-1]-value) \
                        + min(1,float(arr[k,l,m+1]))*abs(arr[k,l,m+1]-value)
                    if g > 0:
                        embedded_boundary[value] += 1
    return total_boundary, embedded_boundary

@numba.jit(nopython=True)
def is_mostly_inside(arr, value):
    zsh, ysh, xsh = arr.shape
    labels = np.zeros(int(np.amax(arr))+1, dtype=np.int32)
    for k in range(1,zsh-1):
        for l in range(1,ysh-1):
            for m in range(1,xsh-1):
                if arr[k,l,m]==value:
                    if arr[k-1,l,m]!=value:
                        labels[arr[k-1,l,m]] += 1
                    if arr[k+1,l,m]!=value:
                        labels[arr[k+1,l,m]] += 1
                    if arr[k,l-1,m]!=value:
                        labels[arr[k,l-1,m]] += 1
                    if arr[k,l+1,m]!=value:
                        labels[arr[k,l+1,m]] += 1
                    if arr[k,l,m-1]!=value:
                        labels[arr[k,l,m-1]] += 1
                    if arr[k,l,m+1]!=value:
                        labels[arr[k,l,m+1]] += 1
    labels[0]=0
    return labels

MAX_ORDER = 20

def load_zernike_cache(max_order=MAX_ORDER):

    cache_path = os.path.join(
        os.path.dirname(z.__file__),
        'cache_data',
        f'LogG_CLMCache_MaxOrder{max_order:02d}.pkl'
    )

    with open(cache_path, 'rb') as f:
        cache = pickle.load(f)

    return (
        cache['GCache_pqr_linear'],
        cache['GCache_complex'],
        cache['GCache_complex_index'],
        cache['CLMCache3D']
    )


def get_descriptor_up_to_order(z_scaled, order):
    z_sub = z_scaled[:order + 1, :order + 1, :order + 1].copy()
    descriptor = z.get_3dzd_121_descriptor(z_sub)
    descriptor = descriptor.ravel()
    #descriptor = descriptor[~np.isnan(descriptor)]
    descriptor = np.nan_to_num(
        descriptor,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )
    return descriptor


def zernike_descriptor(particle, zernike_cache, order, max_order=MAX_ORDER):
    """
    Calculate a rotation-invariant 3D Zernike descriptor (3DZD)
    for a binary 3D particle mask.
    """

    particle = np.asarray(particle, dtype=np.float64)

    # Precomputed Zernike caches
    GCache_pqr_linear, GCache_complex, GCache_complex_index, CLMCache3D = zernike_cache

    # First calculate particle centroid/radius
    shape = particle.shape

    xyz_sample = {
        'X_sample': np.arange(shape[0] + 1),
        'Y_sample': np.arange(shape[1] + 1),
        'Z_sample': np.arange(shape[2] + 1)
    }

    volume_mass, center, _ = z.calculate_bbox_moment(
        particle,
        1,
        xyz_sample
    )

    # Same normalization as ZMPY3D_CLI_ZM
    average_radius, max_radius = z.calculate_molecular_radius(
        particle,
        center,
        volume_mass,
        1.8
    )

    # Normalize coordinates relative to particle
    sphere_xyz_sample = z.get_bbox_moment_xyz_sample(
        center,
        average_radius,
        shape
    )

    # Geometric moments
    _, _, bbox_moment = z.calculate_bbox_moment(
        particle,
        max_order,
        sphere_xyz_sample
    )

    # Zernike moments
    z_scaled, z_raw = z.calculate_bbox_moment_2_zm(
        max_order,
        GCache_complex,
        GCache_pqr_linear,
        GCache_complex_index,
        CLMCache3D,
        bbox_moment
    )

    # Rotation-invariant 3DZD
    return get_descriptor_up_to_order(z_scaled, order)

def int_or_none(value):
    if value.lower() == 'none':
        return None
    return int(value)


if __name__ == "__main__":

    # initialize arguments
    parser = argparse.ArgumentParser(description='Biomedisa matching.',
             formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    # arguments
    parser.add_argument('-m','--model', type=str, default='implicit',
                        help='Boundary detection model used (explicit, implicit)')
    parser.add_argument('-pr','--project', type=str,
                        help='Absolute project path or project name relative to working directory')
    parser.add_argument('-d','--datasets', type=str, nargs='+', default=None,
                        help='List of absolute dataset paths')
    parser.add_argument('-ld','--labelDatasets', type=str, nargs='+', default=None,
                        help='List of pre-calculated absolute label paths')
    parser.add_argument('-md','--maskDatasets', type=str, nargs='+', default=None,
                        help='List of absolute mask paths (only used for creating explicit boundary training data)')
    parser.add_argument('--sample', type=int, default=None,
                        help='If not given, calculate all')
    parser.add_argument('-s','--step', type=int, default=None,
                        help='If not given, use last available')
    parser.add_argument('-ptm','--path_to_model', type=str, metavar='PATH', default=None,
                        help='Location of model (.h5)')
    parser.add_argument('-pm','--pretrained_model', type=str, metavar='PATH', default=None,
                        help='Location of pretrained model (.h5)')
    parser.add_argument('-cm','--create_mask', nargs='?', type=int, const=13000, default=None,
                        help='binarize volume using a threshold')
    parser.add_argument('-rc','--remove_container', action='store_true', default=False,
                        help='remove_container')
    parser.add_argument('-pom','--positive_mask', action='store_true', default=False,
                        help='use unmatched areas to create a new positive mask for prediction')
    parser.add_argument('-l','--label_particles', action='store_true', default=False,
                        help='label particles individually')
    parser.add_argument('-dc','--distances', action='store_true', default=False,
                        help='distances to centroid')
    parser.add_argument('-mpl','--match_particles_legacy', action='store_true', default=False,
                        help='determine best particle based on distances to centroid')
    parser.add_argument('-ze','--zernike', action='store_true', default=False,
                        help='zernike descriptor')
    parser.add_argument('-zo','--zernike_order', type=int, default=6,
                        help='zernike order')
    parser.add_argument('-mp','--match_particles', action='store_true', default=False,
                        help='determine best particle based on zernike descriptors')
    parser.add_argument('-nc','--n_candidates', type=int_or_none, default=1,
                        help='number of best candidates tested ("None" uses all possible)')
    parser.add_argument('-r','--rot_dice', action='store_true', default=False,
                        help='determine best rotation dice for matched particles')
    parser.add_argument('-lmp','--label_matched_particles', action='store_true', default=False,
                        help='count matched particles and create file with matched particles')
    parser.add_argument('-cp','--correct_particles', action='store_true', default=False,
                        help='correct particles using majority voting')
    parser.add_argument('-ma','--matched_area', action='store_true', default=False,
                        help='determine size of matched area')
    parser.add_argument('-f','--fill_labels', action='store_true', default=False,
                        help='fill labels')
    parser.add_argument('-td','--training_data', action='store_true', default=False,
                        help='create training data')
    parser.add_argument('-t','--train', action='store_true', default=False,
                        help='train boundary detection')
    parser.add_argument('-ps','--patch_size', type=int, default=16,
                        help='patch size')
    parser.add_argument('-ss','--stride_size', type=int, default=8,
                        help='stride size')
    parser.add_argument('-bs','--batch_size', type=int, default=24,
                        help='batch size')
    parser.add_argument('-e','--epochs', type=int, default=100,
                        help='epochs the network is trained')
    parser.add_argument('-ups','--use_previous_shape', action='store_true', default=False,
                        help='use previous shape when merging with previous labels')
    parser.add_argument('-mps','--min_particle_size', type=int, default=1000,
                        help='minimum size (in pixels) for connected components. Objects smaller than this threshold are removed')
    bm = parser.parse_args()

    #=======================================================================================
    # datasets
    #=======================================================================================
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    nprocs = comm.Get_size()

    # project base
    if Path(bm.project).is_absolute():
        BASE = bm.project
    else:
        BASE = os.path.join(Path.cwd(), bm.project)
    if rank==0:
        print('Project base:', BASE)

    # project
    if not (bm.training_data or bm.train):

        # step (define step manually or use maximum existing)
        if bm.step==None:
            bm.step = 0
            liste = glob.glob(BASE+'/step=*')
            for l in liste:
                bm.step = max(bm.step, int(l.split('/')[-1].split('=')[-1]))

        # number of datasets
        if bm.datasets:
            n_datasets = len(bm.datasets)
        elif bm.labelDatasets:
            n_datasets = len(bm.labelDatasets)
        elif len(glob.glob(BASE+f'/step={bm.step}/result*.nrrd'))>0:
            n_datasets = len(glob.glob(BASE+f'/step={bm.step}/result*.nrrd'))
        else:
            raise ValueError("no datasets given")

        # sample (process all if None)
        if bm.sample!=None and rank==0:
            print('Sample:', bm.sample)

        # make directories
        path_to_dir = BASE+f'/step={bm.step}'
        path_to_meta = f'{path_to_dir}/meta'
        if rank==0:
            Path(path_to_meta).mkdir(parents=True, exist_ok=True)
            print('Working directory:', path_to_dir)
        comm.Barrier()

    #=======================================================================================
    # create global mask
    #=======================================================================================
    if bm.create_mask:
        print(f'Binarize image data using threshold {bm.create_mask}')
        for i, img_path in enumerate(bm.datasets):
          if bm.sample==None or i==bm.sample:
            path_to_mask = BASE+f'/mask{i+1}.tif'
            if not os.path.exists(path_to_mask):
                print("Mask:", os.path.basename(path_to_mask))
                img = imread(img_path)
                print("Image shape:", img.shape)
                img[img<bm.create_mask]=0
                img[img>0]=1
                save_data(path_to_mask, img.astype(np.uint8))

    #=======================================================================================
    # create positive mask of unmatched areas
    #=======================================================================================
    if bm.positive_mask:
        for i, img_path in enumerate(bm.datasets):
          if bm.sample==None or i==bm.sample:
            new_mask_path = f'{path_to_dir}/mask{i+1}.tif'
            if not os.path.exists(new_mask_path):
                print("Mask:", os.path.basename(new_mask_path))

                # previous data path
                if os.path.exists(BASE+f'/step={bm.step-1}/corr{i+1}.nrrd'):
                    old_path = BASE+f'/step={bm.step-1}/corr{i+1}.nrrd'
                elif os.path.exists(BASE+f'/step={bm.step-1}/match{i+1}.nrrd'):
                    old_path = BASE+f'/step={bm.step-1}/match{i+1}.nrrd'
                else:
                    raise RuntimeError("No previous result available.")

                # load previous data
                matched,_ = load_data(old_path)

                # unmatched areas
                if bm.maskDatasets is not None:
                    path_to_mask = bm.maskDatasets[i]
                elif os.path.exists(BASE+f'/mask{i+1}.tif'):
                    path_to_mask = BASE+f'/mask{i+1}.tif'
                else:
                    raise RuntimeError('No binary particle mask available.')
                mask = imread(path_to_mask)
                unmatched = (mask > matched).astype(np.uint8)
                print(matched.shape, mask.shape)
                # remove outliers
                s = [[[0,0,0], [0,1,0], [0,0,0]], [[0,1,0], [1,1,1], [0,1,0]], [[0,0,0], [0,1,0], [0,0,0]]]
                unmatched = unmatched.astype(np.uint32)
                ndimage.label(unmatched, structure=s, output=unmatched)
                lv, ln = unique(unmatched, return_counts=True)
                label_vals = np.zeros(int(np.amax(lv))+1, dtype=np.uint32)
                for i,l in enumerate(lv):
                    if ln[i]>=bm.min_particle_size:
                        label_vals[l] = 1
                unmatched = remove_small_particles2(unmatched, label_vals)
                unmatched[unmatched>0]=1
                unmatched = unmatched.astype(np.uint8)

                # scale data
                upscale, downscale = False, False
                new_shape = TiffInfo(img_path).shape
                if unmatched.shape != new_shape:
                    if all(a > b for a, b in zip(unmatched.shape, new_shape)):
                        downscale = True
                    elif all(a < b for a, b in zip(unmatched.shape, new_shape)):
                        upscale = True
                    else:
                        print('undecided zoom, using ndimage.zoom')
                        downscale = True
                print(f'Upscale: {upscale}, Downscale: {downscale}')

                if upscale:
                    # Initialize the mapped highres mask with zeros
                    mapped_mask = np.zeros(new_shape, dtype=np.uint8)

                    # Map the region in the original mask corresponding to this pixel
                    mapped_mask = upscale_label(unmatched, mapped_mask)

                    # Filter the original mask using the mapped mask
                    #filtered_mask = original_mask * mapped_mask
                    save_data(new_mask_path, mapped_mask.astype(np.uint8))

                elif downscale:
                    zoom_factors = [t / s for t, s in zip(new_shape, unmatched.shape)]
                    unmatched = ndimage.zoom(unmatched, zoom_factors, order=0)
                    save_data(new_mask_path, unmatched.astype(np.uint8))

                else:
                    save_data(new_mask_path, unmatched)

    #=======================================================================================
    # label particles
    #=======================================================================================
    if bm.label_particles:
        for i, img_path in enumerate(bm.datasets or bm.labelDatasets):
          if bm.sample==None or i==bm.sample:
            TIC = time.time()

            # tmp path
            dirname = os.path.dirname(img_path)
            basename, extension = os.path.splitext(os.path.basename(img_path))
            if bm.model == 'explicit':
                tmp_path = os.path.join(dirname,'final.'+basename+'.refined'+extension)
            else:
                tmp_path = os.path.join(dirname,'final.'+basename+extension)

            # path to mask
            if bm.maskDatasets is not None:
                path_to_mask = bm.maskDatasets[i]
            elif os.path.exists(f'{path_to_dir}/mask{i+1}.tif'):
                path_to_mask = f'{path_to_dir}/mask{i+1}.tif'
            elif os.path.exists(BASE+f'/mask{i+1}.tif'):
                path_to_mask = BASE+f'/mask{i+1}.tif'
            else:
                raise RuntimeError('No binary particle mask available.')
            print('Mask:', path_to_mask)

            # path to results
            path_to_boundaries = f'{path_to_dir}/final{i+1}.tif'
            path_to_result = f'{path_to_dir}/result{i+1}.nrrd'

            # path to pre-segmentation
            label_path = None
            if bm.labelDatasets:
                label_path = bm.labelDatasets[i]

            # label particles
            if not os.path.exists(path_to_result):
                print('Dataset:', os.path.basename(img_path))

                if not os.path.exists(path_to_boundaries) and not label_path:

                    # determin number of available GPUs
                    ngpus = get_gpu_count()
                    print('Number of GPUs:', ngpus)

                    # base command
                    cmd = [sys.executable, '-m', 'biomedisa.deeplearning', img_path, bm.path_to_model,
                        f'-m={path_to_mask}', f'-ss={bm.stride_size}', f'-bs={bm.batch_size}', '-rb']
                    if ngpus>1:
                        cmd = ['mpirun', '-n', f'{ngpus}'] + cmd
                    if bm.model == 'explicit':
                        cmd += ['-rf', '-im']

                    # predict boundaries
                    subprocess.Popen(cmd, env=os.environ.copy()).wait()

                    # move result
                    shutil.move(tmp_path, path_to_boundaries)

                # determine target shape
                old_path = None
                zoom_factors = None
                if os.path.exists(BASE+f'/step={bm.step-1}/corr{i+1}.nrrd'):
                    old_path = BASE+f'/step={bm.step-1}/corr{i+1}.nrrd'
                elif os.path.exists(BASE+f'/step={bm.step-1}/match{i+1}.nrrd'):
                    old_path = BASE+f'/step={bm.step-1}/match{i+1}.nrrd'
                if old_path:
                    matched,_ = load_data(old_path)
                    new_shape = TiffInfo(path_to_boundaries).shape
                    print(f'Oldsize: {matched.shape}, Newsize: {new_shape}')
                    if bm.use_previous_shape:
                        target_shape = matched.shape
                    else:
                        target_shape = new_shape

                    # downsample new data inside label_particles
                    if bm.use_previous_shape and any(t < s for t, s in zip(target_shape, new_shape)):
                        zoom_factors = [t / s for t, s in zip(target_shape, new_shape)]

                # particle separation
                from biomedisa.particles import label_particles
                labeled_array = label_particles(
                    boundaries_path = path_to_boundaries,
                    mask_path = path_to_mask,
                    result_path=path_to_result,
                    min_particle_size=bm.min_particle_size,
                    zoom_factor=zoom_factors,
                    label_path=label_path)

                # combine with particles from previous step
                if old_path:
                    # resize new labels or previous labels to target shape
                    if bm.use_previous_shape:
                        if labeled_array.shape != target_shape:
                            zoom_factors = [t / s for t, s in zip(target_shape, labeled_array.shape)]
                            labeled_array = ndimage.zoom(labeled_array, zoom_factors, order=0)
                    else:
                        if matched.shape != target_shape:
                            zoom_factors = [t / s for t, s in zip(target_shape, matched.shape)]
                            matched = ndimage.zoom(matched, zoom_factors, order=0)

                    # ensure matching shapes
                    if labeled_array.shape != matched.shape:
                        raise ValueError(f'Shape mismatch: {labeled_array.shape} vs {matched.shape}')

                    m1_max = np.amax(matched)
                    m2_max = np.amax(labeled_array)
                    if 255 < int(m1_max) + int(m2_max) <= 65535:
                        matched = matched.astype(np.uint16)
                        labeled_array = labeled_array.astype(np.uint16)
                        m1_max = np.uint16(m1_max)
                    elif 65535 < int(m1_max) + int(m2_max):
                        matched = matched.astype(np.uint32)
                        labeled_array = labeled_array.astype(np.uint32)
                        m1_max = np.uint32(m1_max)
                    labeled_array[labeled_array>0] += m1_max
                    labeled_array[matched>0] = matched[matched>0]
                    save_data(path_to_result, labeled_array)
                    print(f'Merged with previous result: {old_path}')
                else:
                    print('No previous result merged.')

                # meta data
                bounding_boxes = get_bounding_boxes(labeled_array)
                np.save(f'{path_to_meta}/bounding_boxes{i+1}.npy', bounding_boxes)
                lv, ln = unique(labeled_array, return_counts=True)
                np.save(f'{path_to_meta}/labels{i+1}.npy', lv[1:])
                np.save( f'{path_to_meta}/sizes{i+1}.npy', ln[1:])
                print('Labels and sizes done.')
                print('Calculation Time:', int(round(time.time() - TIC)), 'sec')

    #=======================================================================================
    # calculate distances to centroid
    #=======================================================================================
    if bm.distances:

        # iterate over datasets
        for sample_i in range(n_datasets):
          if bm.sample==None or bm.sample==sample_i:
            TIC = time.time()

            # load particles
            if rank==0:
                convert_to_zarr(f'{path_to_dir}/result{sample_i+1}.nrrd')
            comm.Barrier()
            zarr_store = f'{path_to_dir}/result{sample_i+1}.nrrd.zarr'
            particles = zarr.open(zarr_store, mode='r')

            # load label values
            labels = np.load(f'{path_to_meta}/labels{sample_i+1}.npy')

            # load bounding boxes
            bounding_boxes = np.load(f'{path_to_meta}/bounding_boxes{sample_i+1}.npy')

            # allocate distances array
            dists = [0]*(int(np.amax(labels))+1)

            # calculate distances
            if rank==0:
                print('Numbers:', len(labels))

            for i in range(labels.size):
                if i % nprocs == rank:
                    value = labels[i]

                    # extract particle & fill inclusions
                    argmin_z, argmax_z, argmin_y, argmax_y, argmin_x, argmax_x = bounding_boxes[value-1]
                    p1 = np.zeros((argmax_z-argmin_z,argmax_y-argmin_y,argmax_x-argmin_x), dtype=np.uint8)
                    p1[particles[argmin_z:argmax_z, argmin_y:argmax_y, argmin_x:argmax_x]==value]=1

                    # distances to centroid
                    centroid = get_centroid(p1)
                    dists[value] = get_distances(p1, centroid)

            # gather results
            comm.Barrier()
            if rank==0:
                for source in range(1, nprocs):
                    for i in range(labels.size):
                        if i % nprocs == source:
                            value = labels[i]
                            dists[value] = comm.recv(source=source, tag=i)
            else:
                for i in range(labels.size):
                    if i % nprocs == rank:
                        value = labels[i]
                        comm.send(dists[value], dest=0, tag=i)

            # save distances
            if rank==0:
                np.save(f'{path_to_meta}/dists{sample_i+1}.npy', np.array(dists, dtype=object))

            # remove zarr files
            comm.Barrier()
            if rank==0:
                shutil.rmtree(f'{path_to_dir}/result{sample_i+1}.nrrd.zarr')

            # print calculation time
            if rank==0:
                print('Distances:', int(round(time.time() - TIC)), 'sec')

    #=======================================================================================
    # match particles using distances to centroid
    #=======================================================================================
    if bm.match_particles_legacy:
        TIC = time.time()

        for i1 in range(1,n_datasets):
            for i2 in range(i1+1,n_datasets+1):
              if bm.sample==None or bm.sample==int(f'{i1}{i2}'):

                # load histograms
                dists1 = np.load(f'{path_to_meta}/dists{i1}.npy', allow_pickle=True)
                dists2 = np.load(f'{path_to_meta}/dists{i2}.npy', allow_pickle=True)

                # load label values
                l1 = np.load(f'{path_to_meta}/labels{i1}.npy')
                l2 = np.load(f'{path_to_meta}/labels{i2}.npy')

                # load label sizes
                n1 = np.load(f'{path_to_meta}/sizes{i1}.npy')
                n2 = np.load(f'{path_to_meta}/sizes{i2}.npy')

                # load previous mappings
                mappings = None
                pre_mappings_path = f'{path_to_meta}/mappings2.npy'.replace(f'step={bm.step}', f'step={bm.step-1}')
                if os.path.exists(pre_mappings_path):
                    mappings = np.load(pre_mappings_path)
                    if rank==0:
                        print("Using previous mappings:", pre_mappings_path)

                # number of candidates retained for rotation matching
                if bm.n_candidates is None:
                    bm.n_candidates = len(l2)

                # candidate indices, ordered from lowest to highest MSE
                best_mse = -np.ones((len(l1), bm.n_candidates), dtype=np.int32)

                # loop over particles
                for k in range(l1.size):
                  if k % nprocs == rank:

                    val1 = l1[k]
                    size1 = n1[k]
                    dist1 = dists1[val1]

                    # disregard previously matched particles
                    '''if mappings is not None and l1[k] in mappings[:,i1-1]:
                        arg1 = np.argwhere(mappings[:,i1-1]==l1[k])[0][0]
                        if mappings[arg1,i2-1]>0:
                            continue'''

                    # reference
                    eps = 1e-6
                    num_bins = int(round(dist1.max() - dist1.min())) // 2
                    r_bins = np.linspace(dist1.min(), dist1.max()+eps, num_bins)

                    r_digitized = np.digitize(dist1, r_bins)
                    bins1, counts1 = np.unique(r_digitized, return_counts=True)
                    nbins1 = np.arange(r_bins.size + 1)
                    ncounts1 = np.zeros_like(nbins1)
                    for i in range(len(bins1)):
                        ncounts1[bins1[i]] = counts1[i]

                    candidate_errors = []

                    for l in range(l2.size):

                        val2 = l2[l]
                        size2 = n2[l]
                        dist2 = dists2[val2]

                        # disregard previously matched particles
                        if mappings is not None and l2[l] in mappings[:,i2-1]:
                            arg = np.argwhere(mappings[:,i2-1]==l2[l])[0][0]
                            if mappings[arg,i1-1]>0:
                                continue

                        # select candidate
                        if size1-0.1*size1 < size2 < size1+0.1*size1:

                            # test sample
                            r_digitized = np.digitize(dist2, r_bins)
                            bins2, counts2 = np.unique(r_digitized, return_counts=True)
                            ncounts2 = np.zeros_like(nbins1)
                            for i in range(len(bins2)):
                                ncounts2[bins2[i]] = counts2[i]

                            # mean squared error
                            error = np.mean((ncounts1 - ncounts2)**2)

                            candidate_errors.append((error, l))

                    # retain the X candidates with lowest MSE
                    candidate_errors.sort(key=lambda x: x[0])

                    for j, (_, l) in enumerate(candidate_errors[:bm.n_candidates]):
                        best_mse[k, j] = l

                # gather results
                comm.Barrier()
                if rank==0:
                    for source in range(1, nprocs):
                        for k in range(len(l1)):
                            if k % nprocs == source:
                                best_mse[k] = comm.recv(source=source, tag=k)
                else:
                    for k in range(len(l1)):
                        if k % nprocs == rank:
                            comm.send(best_mse[k], dest=0, tag=k)

                # save errors
                if rank==0:
                    np.save(f'{path_to_meta}/best_candidates{i1}{i2}.npy', best_mse)

        # print calculation time
        if rank==0:
            print('Calculation Time:', int(round(time.time() - TIC)), 'sec')

    #=======================================================================================
    # calculate Zernike descriptors
    #=======================================================================================
    if bm.zernike:

        zernike_cache = load_zernike_cache(MAX_ORDER)

        # iterate over datasets
        for sample_i in range(n_datasets):
            if bm.sample is None or bm.sample == sample_i:
                TIC = time.time()

                # load particles
                convert_to_zarr(f'{path_to_dir}/result{sample_i+1}.nrrd')
                zarr_store = f'{path_to_dir}/result{sample_i+1}.nrrd.zarr'
                particles = zarr.open(zarr_store, mode='r')

                # load label values
                labels = np.load(f'{path_to_meta}/labels{sample_i+1}.npy')

                # load bounding boxes
                bounding_boxes = np.load(f'{path_to_meta}/bounding_boxes{sample_i+1}.npy')

                # Calculate descriptors
                descriptors = [None] * labels.size
                print('Numbers:', len(labels))
                for i in range(labels.size):
                    value = labels[i]

                    # extract binary particle
                    argmin_z, argmax_z, argmin_y, argmax_y, argmin_x, argmax_x = bounding_boxes[value-1]
                    p1 = np.zeros((argmax_z - argmin_z, argmax_y - argmin_y, argmax_x - argmin_x), dtype=np.uint8)
                    subvolume = particles[argmin_z:argmax_z, argmin_y:argmax_y, argmin_x:argmax_x]
                    p1[subvolume == value] = 1

                    # calculate rotation-invariant Zernike descriptor
                    descriptors[i] = zernike_descriptor(p1, zernike_cache, bm.zernike_order, max_order=MAX_ORDER)

                # save descriptors
                descriptors = np.asarray(descriptors, dtype=np.float64)
                print('Descriptor shape:', descriptors.shape)
                np.save(f'{path_to_meta}/zernike{sample_i+1}_order={bm.zernike_order}.npy', descriptors)

                # remove temporary zarr files
                shutil.rmtree(f'{path_to_dir}/result{sample_i+1}.nrrd.zarr')

                # print calculation time
                print('Zernike descriptors:', int(round(time.time() - TIC)), 'sec')

    #=======================================================================================
    # match particles using rotation-invariant 3D Zernike descriptors
    #=======================================================================================
    if bm.match_particles:

        TIC = time.time()

        for i1 in range(1, n_datasets):
            for i2 in range(i1 + 1, n_datasets + 1):
                if bm.sample is None or bm.sample == int(f'{i1}{i2}'):

                    # load Zernike descriptors
                    zernike1 = np.load(f'{path_to_meta}/zernike{i1}_order={bm.zernike_order}.npy', allow_pickle=True)
                    zernike2 = np.load(f'{path_to_meta}/zernike{i2}_order={bm.zernike_order}.npy', allow_pickle=True)

                    # load label values
                    l1 = np.load(f'{path_to_meta}/labels{i1}.npy')
                    l2 = np.load(f'{path_to_meta}/labels{i2}.npy')

                    # load label sizes
                    n1 = np.load(f'{path_to_meta}/sizes{i1}.npy')
                    n2 = np.load(f'{path_to_meta}/sizes{i2}.npy')

                    # load previous mappings
                    mappings = None
                    pre_mappings_path = f'{path_to_meta}/mappings2_order={bm.zernike_order}.npy'.replace(f'step={bm.step}', f'step={bm.step-1}')
                    if os.path.exists(pre_mappings_path):
                        mappings = np.load(pre_mappings_path)
                        if rank==0:
                            print("Using previous mappings:", pre_mappings_path)

                    # number of candidates retained for rotation matching
                    if bm.n_candidates is None:
                        bm.n_candidates = len(l2)

                    # candidate indices, ordered from lowest to highest distance
                    best_zernike = -np.ones((len(l1), bm.n_candidates), dtype=np.int32)

                    # labels in dataset i2 that are already matched to dataset i1
                    matched_labels = set()
                    if mappings is not None:
                        matched_labels = set(mappings[(mappings[:, i1-1] > 0) & (mappings[:, i2-1] > 0), i2-1])

                    # loop over particles
                    for k in range(rank, l1.size, nprocs):

                        val1 = l1[k]
                        size1 = n1[k]
                        descriptor1 = zernike1[k]

                        min_distance = np.inf
                        candidate_distances = []

                        for l in range(l2.size):

                            val2 = l2[l]
                            size2 = n2[l]

                            # disregard previously matched particles
                            #if mappings is not None and val2 in mappings[:, i2-1]:
                            #    arg = np.argwhere(mappings[:, i2-1] == val2)[0][0]
                            #    if mappings[arg, i1-1] > 0:
                            #        continue

                            # disregard previously matched particles
                            if val2 in matched_labels:
                                continue

                            # candidate selection based on particle volume
                            if size1 - 0.1 * size1 < size2 < size1 + 0.1 * size1:

                                descriptor2 = zernike2[l]

                                # Zernike descriptor distance
                                distance = np.linalg.norm(descriptor1 - descriptor2)

                                if bm.n_candidates > 1:
                                    candidate_distances.append((distance, l))
                                elif distance < min_distance:
                                    min_distance = distance
                                    best_zernike[k,0] = l

                        # retain the X candidates with lowest distance
                        if bm.n_candidates > 1:
                            candidate_distances.sort(key=lambda x: x[0])
                            for j, (_, l) in enumerate(candidate_distances[:bm.n_candidates]):
                                best_zernike[k, j] = l

                    # Combine results across ranks
                    if rank == 0:
                        result = np.empty_like(best_zernike)
                    else:
                        result = None
                    comm.Barrier()
                    comm.Reduce(
                        best_zernike,
                        result,
                        op=MPI.MAX,
                        root=0
                    )

                    # save candidate indices
                    if rank==0:
                        np.save(f'{path_to_meta}/best_candidates{i1}{i2}_order={bm.zernike_order}.npy', result)

        # print calculation time
        if rank==0:
            print('Calculation Time:', int(round(time.time() - TIC)), 'sec')

    #=======================================================================================
    # find rotation of matching particles
    #=======================================================================================
    if bm.rot_dice:
      TIC = time.time()

      # number of GPUs
      npgus = get_gpu_count()

      # create zarr files
      if rank==0:
          for i in range(n_datasets):
              convert_to_zarr(f'{path_to_dir}/result{i+1}.nrrd')
      comm.Barrier()

      # datasets
      for i1 in range(1,n_datasets):
        for i2 in range(i1+1,n_datasets+1):
          if bm.sample==None or bm.sample==int(f'{i1}{i2}'):

            # open particles
            result1 = zarr.open(f'{path_to_dir}/result{i1}.nrrd.zarr', mode='r')
            result2 = zarr.open(f'{path_to_dir}/result{i2}.nrrd.zarr', mode='r')

            # load label values
            labels1 = np.load(f'{path_to_meta}/labels{i1}.npy')
            labels2 = np.load(f'{path_to_meta}/labels{i2}.npy')

            # load particles sizes
            sizes1 = np.load(f'{path_to_meta}/sizes{i1}.npy')
            sizes2 = np.load(f'{path_to_meta}/sizes{i2}.npy')

            # load boundig boxes
            bounding_boxes1 = np.load(f'{path_to_meta}/bounding_boxes{i1}.npy')
            bounding_boxes2 = np.load(f'{path_to_meta}/bounding_boxes{i2}.npy')

            # load errors
            best_candidates = np.load(f'{path_to_meta}/best_candidates{i1}{i2}_order={bm.zernike_order}.npy')

            # allocate rotations array
            rotations = np.zeros((int(np.amax(labels1))+1, 7))

            # load previous rotations
            pre_rotations_path = f'{path_to_meta}/rotations{i1}{i2}_order={bm.zernike_order}.npy'.replace(f'step={bm.step}', f'step={bm.step-1}')
            if os.path.exists(pre_rotations_path):
                pre_rotations = np.load(pre_rotations_path)
                m1_max = np.amax(pre_rotations[:,0])
                if rank==0:
                    print("Using previous rotations:", pre_rotations_path)
                    print("Previous max value:", int(m1_max))

            # loop over particles
            for arg1 in range(labels1.size):
              if arg1 % nprocs == rank:
                  result_val1 = labels1[arg1]

                  # get argument of result label
                  #arg1 = np.argwhere(labels1==result_val1)[0][0]

                  # copy previous rotation
                  if os.path.exists(pre_rotations_path) and result_val1<=m1_max and pre_rotations[result_val1,2] >= 0.90:
                      rotations[result_val1] = pre_rotations[result_val1]

                  # find rotation match
                  else:

                    # no match detected because all volumes were too different
                    if best_candidates[arg1,0] < 0:
                        rot_dice, best_alpha, best_beta, best_gamma, result_val2 = 0, 0, 0, 0, 0
                        output = np.array([result_val1, result_val2, rot_dice, 0, best_alpha, best_beta, best_gamma])
                        print(rank, f'{arg1+1}/{labels1.size}', result_val1, f'RotDice: {round(rot_dice,4)}', 'NO MATCH')

                    else:
                        # extract particle & fill inclusions
                        argmin_z, argmax_z, argmin_y, argmax_y, argmin_x, argmax_x = bounding_boxes1[result_val1-1]
                        p1 = np.zeros((argmax_z-argmin_z,argmax_y-argmin_y,argmax_x-argmin_x), dtype=np.uint8)
                        p1[result1[argmin_z:argmax_z, argmin_y:argmax_y, argmin_x:argmax_x]==result_val1]=1
                        #p1 = fill_fast(p1)
                        p1_size = np.sum(p1)

                        # scale large particles
                        max_size = 10000
                        if p1_size > max_size: #TODO optimise threshold for particle size
                            p1_full = p1.copy()
                            zoom_factor = (max_size / p1_size)**(1/3)
                            p1 = ndimage.zoom(p1, zoom_factor, order=0)

                        # defaults in case none of the candidates reaches the threshold
                        rot_dice = 0
                        best_alpha = 0
                        best_beta = 0
                        best_gamma = 0
                        result_val2 = 0

                        # Try candidates in order of error/distance
                        for candidate_number, arg2 in enumerate(best_candidates[arg1]):

                            # fewer than n_candidates may have been found
                            if arg2 < 0:
                                break

                            result_val2_candidate = labels2[arg2]

                            # fill best matching particle
                            argmin_z, argmax_z, argmin_y, argmax_y, argmin_x, argmax_x = bounding_boxes2[result_val2_candidate-1]
                            p2 = np.zeros((argmax_z-argmin_z,argmax_y-argmin_y,argmax_x-argmin_x), dtype=np.uint8)
                            p2[result2[argmin_z:argmax_z, argmin_y:argmax_y, argmin_x:argmax_x]==result_val2_candidate]=1
                            #p2 = fill_fast(p2)

                            # scale large particles
                            if p1_size > max_size:
                                p2_full = p2.copy()
                                p2 = ndimage.zoom(p2, zoom_factor, order=0)
                            #else: # scale particles to the same size
                            #    zoom_factor = (np.sum(p1) / np.sum(p2))**(1/3)
                            #    p2 = ndimage.zoom(p2, zoom_factor, order=0)

                            # calculate best rotation dice
                            candidate_dice, candidate_alpha, candidate_beta, candidate_gamma = rotation_dice(p1, p2, None, None, None, rank % npgus)

                            # refine sufficiently matched large particles
                            if p1_size > max_size and candidate_dice>=0.9:
                                candidate_dice, candidate_alpha, candidate_beta, candidate_gamma = rotation_dice(p1_full, p2_full, candidate_alpha, candidate_beta, candidate_gamma, rank % npgus) #TODO increase range

                            # Keep this result
                            rot_dice = candidate_dice
                            best_alpha = candidate_alpha
                            best_beta = candidate_beta
                            best_gamma = candidate_gamma
                            result_val2 = result_val2_candidate

                            # stop as soon as a candidate is accepted
                            if rot_dice >= 0.90:
                                break

                        # prepare result
                        output = np.array([result_val1, result_val2, rot_dice, p1_size, best_alpha, best_beta, best_gamma])
                        candidate_str = f'Candidate: {candidate_number + 1} ' if best_candidates.shape[1] > 1 else ''
                        print(rank, f'{arg1 + 1}/{labels1.size}', result_val1, result_val2, f'{candidate_str}RotDice: {rot_dice:.4f}')

                    # save results
                    rotations[result_val1] = output

            # gather results
            comm.Barrier()
            if rank==0:
                for source in range(1, nprocs):
                    for arg1 in range(labels1.size):
                        if arg1 % nprocs == source:
                            result_val1 = labels1[arg1]
                            rotations[result_val1] = comm.recv(source=source, tag=arg1)
            else:
                for arg1 in range(labels1.size):
                    if arg1 % nprocs == rank:
                        result_val1 = labels1[arg1]
                        comm.send(rotations[result_val1], dest=0, tag=arg1)

            # save rotations
            if rank==0:
                np.save(f'{path_to_meta}/rotations{i1}{i2}_order={bm.zernike_order}.npy', rotations)

      # remove zarr files
      comm.Barrier()
      if rank==0:
          for i in range(n_datasets):
              shutil.rmtree(f'{path_to_dir}/result{i+1}.nrrd.zarr')

      # calculation time
      print('Calculation Time:', int(round(time.time() - TIC)), 'sec')

    #=======================================================================================
    # label matched particles
    #=======================================================================================
    if bm.label_matched_particles:

        # load rotations
        rotations = {}
        for i in range(1, n_datasets):
            for j in range(i+1, n_datasets+1):
                fname = f'{path_to_meta}/rotations{i}{j}_order={bm.zernike_order}.npy'
                rotations[(i, j)] = np.load(fname)

        # load labels
        labels = {}
        for i in range(1, n_datasets+1):
            labels[i] = np.load(f'{path_to_meta}/labels{i}.npy')

        # Collect accepted pairwise matches
        threshold = 0.90
        edges = []
        matched_area = 0
        for (i, j), rot in rotations.items():
            for label_i in labels[i]:
                _, label_j, dice, size_i, *_ = rot[label_i]
                if dice >= threshold:
                    edges.append(
                        ((i, int(label_i)),
                         (j, int(label_j)))
                    )
                    if i == 1:
                        matched_area += size_i

        # Build connected components
        parent = {}

        def find(x):
            if parent[x] != x:
                parent[x] = find(parent[x])
            return parent[x]

        def union(a, b):
            ra = find(a)
            rb = find(b)
            if ra != rb:
                parent[rb] = ra

        # initialize
        for edge in edges:
            for node in edge:
                parent.setdefault(node, node)

        for a, b in edges:
            union(a, b)

        # Extract components
        # Each component now contains all labels believed to represent the same particle.
        from collections import defaultdict
        components = defaultdict(list)
        for node in parent:
            components[find(node)].append(node)

        # Check consistency
        # A component should contain at most one particle from each dataset.
        valid_components = []
        inconsistent_matches = 0
        for comp in components.values():
            datasets_present = [d for d, _ in comp]
            if len(datasets_present) != len(set(datasets_present)):
                print("Inconsistent component:", comp)
                inconsistent_matches += 1
                continue
            valid_components.append(comp)

        # Create mapping matrix
        mappings = np.zeros(
            (len(valid_components), n_datasets),
            dtype=np.int32
        )
        for row, comp in enumerate(valid_components):
            for dataset_id, label in comp:
                mappings[row, dataset_id - 1] = label

        # Sort by number of detections
        counts = np.sum(mappings > 0, axis=1)
        order = np.argsort(-counts)
        mappings = mappings[order]

        # save mappings
        np.save(f'{path_to_meta}/mappings2_order={bm.zernike_order}.npy', mappings)

        # total matched particles
        print("Total matched particles across >50%:", np.sum(counts >= n_datasets//2+1))
        print(f"Total matched particles across all datasets:", np.sum(counts == n_datasets))

        # save matched particles
        for i in range(n_datasets):
            labels = np.load(f'{path_to_meta}/labels{i+1}.npy')
            result = load_data(f'{path_to_dir}/result{i+1}.nrrd')[0]
            print('Sample:', i+1)
            print('Shape:', result.shape)
            counter = 0
            labels_array = np.zeros(int(np.amax(labels))+1, np.uint64)
            for l in mappings[:,i]:
                if l > 0:
                    labels_array[l]=1
                    counter += 1
            print('Total number of labels:', labels.size)
            print('Matched particles:', counter)
            print('Unmatched labels:', labels.size - counter)
            result = matched_particles(result, labels_array)
            save_data(f'{path_to_dir}/match{i+1}.nrrd', result)

    #=======================================================================================
    # matched area
    #=======================================================================================
    if bm.matched_area:
        # mappings
        mappings = np.load(f'{path_to_meta}/mappings2_order={bm.zernike_order}.npy')

        # Particles identified in at least two scans
        valid_particles = np.sum(mappings > 0, axis=1) >= 2

        # Load all segmentations once
        segmentations = []
        bounding_boxes = []
        for i in range(n_datasets):
            seg = load_data(f'{path_to_dir}/match{i+1}.nrrd')[0]
            if bm.maskDatasets is not None:
                path_to_mask = bm.maskDatasets[i]
            elif os.path.exists(BASE+f'/mask{i+1}.tif'):
                path_to_mask = BASE+f'/mask{i+1}.tif'
            else:
                raise RuntimeError('No binary particle mask available.')
            mask = imread(path_to_mask)
            if i==0:
                total_particle_area = np.sum(mask > 0)
            segmentations.append(seg * mask) # remove filled pores
            bounding_boxes.append(np.load(f'{path_to_meta}/bounding_boxes{i+1}.npy'))

        total_matched_area = 0

        for p in np.where(valid_particles)[0]:

            # Find the first scan where this particle was identified
            scan_idx = np.where(mappings[p, :] > 0)[0][0]

            # Corresponding label in that scan
            label = mappings[p, scan_idx]

            # extract particle & fill inclusions
            argmin_z, argmax_z, argmin_y, argmax_y, argmin_x, argmax_x = bounding_boxes[scan_idx][label-1]
            total_matched_area += np.sum(
                segmentations[scan_idx][argmin_z:argmax_z, argmin_y:argmax_y, argmin_x:argmax_x] == label
            )

        matched_fraction = total_matched_area / total_particle_area
        print(f'Total matched area: {total_matched_area}')
        print(f'Matched fraction = {matched_fraction:.2%}')

    #=======================================================================================
    # correct particles
    #=======================================================================================
    if bm.correct_particles:
        TIC = time.time()

        # load matching particles
        dataset1, dataset2, dataset3 = bm.datasets
        if rank==0:
            for dataset in bm.datasets:
                convert_to_zarr(f'{path_to_dir}/match.{dataset}.nrrd')
        comm.Barrier()
        particles1 = zarr.open(f'{path_to_dir}/match.{dataset1}.nrrd.zarr', mode='r')
        particles2 = zarr.open(f'{path_to_dir}/match.{dataset2}.nrrd.zarr', mode='r')
        particles3 = zarr.open(f'{path_to_dir}/match.{dataset3}.nrrd.zarr', mode='r')

        # load masks
        #size = '_half' if '-d=63' in sys.argv else ''
        if rank==0:
            for dataset in bm.datasets:
                convert_to_zarr(BASE+f'/mask.{dataset}.tif')
        comm.Barrier()
        mask1 = zarr.open(BASE+f'/mask.{dataset1}.tif.zarr', mode='r')
        mask2 = zarr.open(BASE+f'/mask.{dataset2}.tif.zarr', mode='r')
        mask3 = zarr.open(BASE+f'/mask.{dataset3}.tif.zarr', mode='r')

        # array shapes
        zsh, ysh, xsh = particles1.shape
        zsh2, ysh2, xsh2 = particles2.shape
        zsh3, ysh3, xsh3 = particles3.shape

        # load mappings
        mappings = np.load(f'{path_to_meta}/mappings.npy')

        # load previous mappings
        m1_max = -1
        previous_maps_path = BASE+f'/{bm.project}/step={bm.step-1}/meta/mappings.npy'
        if os.path.exists(previous_maps_path):
            previous_mappings = np.load(previous_maps_path)
            #m1_max = int(np.amax(previous_mappings[:,0]))
            for k in range(previous_mappings.shape[0]):
                if np.sum(previous_mappings[k]>0)==5:
                    m1_max = k

        # load rotations
        rotations12 = np.load(f'{path_to_meta}/rotations12.npy')
        rotations13 = np.load(f'{path_to_meta}/rotations13.npy')
        rotations23 = np.load(f'{path_to_meta}/rotations23.npy')

        # load boundig boxes (contains buff=10)
        bounding_boxes1 = np.load(f'{path_to_meta}/bounding_boxes1.npy')
        bounding_boxes2 = np.load(f'{path_to_meta}/bounding_boxes2.npy')
        bounding_boxes3 = np.load(f'{path_to_meta}/bounding_boxes3.npy')

        # initialize results
        corr1_path = f'{path_to_dir}/corr.{dataset1}.nrrd'
        corr2_path = f'{path_to_dir}/corr.{dataset2}.nrrd'
        corr3_path = f'{path_to_dir}/corr.{dataset3}.nrrd'
        if rank==0:
            # copy all previously fully matched particles to corr
            if os.path.exists(previous_maps_path):
                labels_array1 = np.zeros(int(np.amax(mappings))+1, np.uint64)
                labels_array2 = np.zeros(int(np.amax(mappings))+1, np.uint64)
                labels_array3 = np.zeros(int(np.amax(mappings))+1, np.uint64)
                for i in range(m1_max+1):
                    r1, r12, r13, r2, r23 = previous_mappings[i]
                    labels_array1[int(r1)]=1
                    labels_array2[int(r12)]=1
                    labels_array3[int(r13)]=1
                match,_ = load_data(f'{path_to_dir}/match.{dataset1}.nrrd')
                corr1 = matched_particles(match, labels_array1)
                save_data(corr1_path + '.zarr', corr1, compress=False)
                del corr1
                match,_ = load_data(f'{path_to_dir}/match.{dataset2}.nrrd')
                corr2 = matched_particles(match, labels_array2)
                save_data(corr2_path + '.zarr', corr2, compress=False)
                del corr2
                match,_ = load_data(f'{path_to_dir}/match.{dataset3}.nrrd')
                corr3 = matched_particles(match, labels_array3)
                save_data(corr3_path + '.zarr', corr3, compress=False)
                del corr3
            else:
                # Remove existig arrays
                if os.path.exists(corr1_path + '.zarr'):
                    shutil.rmtree(corr1_path + '.zarr')
                if os.path.exists(corr2_path + '.zarr'):
                    shutil.rmtree(corr2_path + '.zarr')
                if os.path.exists(corr3_path + '.zarr'):
                    shutil.rmtree(corr3_path + '.zarr')

                # Only rank 0 creates the arrays
                zarr.open(
                    store=LocalStore(corr1_path + '.zarr'),
                    mode='w',
                    shape=particles1.shape,
                    chunks=(100, 100, 100),
                    dtype=particles1.dtype,
                    zarr_format=3
                )
                zarr.open(
                    store=LocalStore(corr2_path + '.zarr'),
                    mode='w',
                    shape=particles2.shape,
                    chunks=(100, 100, 100),
                    dtype=particles2.dtype,
                    zarr_format=3
                )
                zarr.open(
                    store=LocalStore(corr3_path + '.zarr'),
                    mode='w',
                    shape=particles3.shape,
                    chunks=(100, 100, 100),
                    dtype=particles3.dtype,
                    zarr_format=3
                )

        # Synchronize all ranks
        comm.Barrier()

        # All ranks open for read/write
        corr1 = zarr.open(LocalStore(corr1_path + '.zarr'), mode='r+')
        corr2 = zarr.open(LocalStore(corr2_path + '.zarr'), mode='r+')
        corr3 = zarr.open(LocalStore(corr3_path + '.zarr'), mode='r+')

        # iterate over mappings
        steps = mappings.shape[0] + (nprocs - (mappings.shape[0] % nprocs)) % nprocs
        for i in range(rank,steps,nprocs):
            print(f'{i+1}/{mappings.shape[0]}')

            # initialize values and particles
            result_val1, result_val12, result_val13, result_val2, result_val23 = None, None, None, None, None
            p1, p2, p3 = None, None, None
            result_val3 = None

            # get mappings
            if i < mappings.shape[0]:
                result_val1, result_val12, result_val13, result_val2, result_val23 = mappings[i]
                result_val2 = max(result_val12, result_val2)
                result_val3 = max(result_val13, result_val23)

                # skip correction
                if os.path.exists(previous_maps_path):
                    for k in range(previous_mappings.shape[0]):
                        if np.sum(previous_mappings[k]>0)==5 and np.all(previous_mappings[k]==mappings[i]):
                            result_val1, result_val12, result_val13, result_val2, result_val23 = None, None, None, None, None
                            result_val3 = None

            if result_val1:
                # extract particle1
                argmin_z, argmax_z, argmin_y, argmax_y, argmin_x, argmax_x = bounding_boxes1[int(result_val1)-1]
                argmin_z, argmax_z, argmin_y, argmax_y, argmin_x, argmax_x = max(argmin_z-15,0), min(argmax_z+15,zsh), max(argmin_y-15,0), min(argmax_y+15,ysh), max(argmin_x-15,0), min(argmax_x+15,xsh)
                p1 = np.zeros((argmax_z-argmin_z,argmax_y-argmin_y,argmax_x-argmin_x), dtype=np.int8)
                m1 = np.zeros_like(p1)
                l1 = np.zeros_like(p1)
                p1[particles1[argmin_z:argmax_z, argmin_y:argmax_y, argmin_x:argmax_x]==result_val1]=1
                m1[mask1[argmin_z:argmax_z, argmin_y:argmax_y, argmin_x:argmax_x]>0]=1
                l1[corr1[argmin_z:argmax_z, argmin_y:argmax_y, argmin_x:argmax_x]>0]=1

            if result_val2:
                # extract particle2
                argmin_z2, argmax_z2, argmin_y2, argmax_y2, argmin_x2, argmax_x2 = bounding_boxes2[int(result_val2)-1]
                argmin_z2, argmax_z2, argmin_y2, argmax_y2, argmin_x2, argmax_x2 = max(argmin_z2-15,0), min(argmax_z2+15,zsh2), max(argmin_y2-15,0), min(argmax_y2+15,ysh2), max(argmin_x2-15,0), min(argmax_x2+15,xsh2)
                p2 = np.zeros((argmax_z2-argmin_z2,argmax_y2-argmin_y2,argmax_x2-argmin_x2), dtype=np.int8)
                m2 = np.zeros_like(p2)
                l2 = np.zeros_like(p2)
                p2[particles2[argmin_z2:argmax_z2, argmin_y2:argmax_y2, argmin_x2:argmax_x2]==result_val2]=1
                m2[mask2[argmin_z2:argmax_z2, argmin_y2:argmax_y2, argmin_x2:argmax_x2]>0]=1
                l2[corr2[argmin_z2:argmax_z2, argmin_y2:argmax_y2, argmin_x2:argmax_x2]>0]=1

            if result_val3:
                # extract particle3
                argmin_z3, argmax_z3, argmin_y3, argmax_y3, argmin_x3, argmax_x3 = bounding_boxes3[int(result_val3)-1]
                argmin_z3, argmax_z3, argmin_y3, argmax_y3, argmin_x3, argmax_x3 = max(argmin_z3-15,0), min(argmax_z3+15,zsh3), max(argmin_y3-15,0), min(argmax_y3+15,ysh3), max(argmin_x3-15,0), min(argmax_x3+15,xsh3)
                p3 = np.zeros((argmax_z3-argmin_z3,argmax_y3-argmin_y3,argmax_x3-argmin_x3), dtype=np.int8)
                m3 = np.zeros_like(p3)
                l3 = np.zeros_like(p3)
                p3[particles3[argmin_z3:argmax_z3, argmin_y3:argmax_y3, argmin_x3:argmax_x3]==result_val3]=1
                m3[mask3[argmin_z3:argmax_z3, argmin_y3:argmax_y3, argmin_x3:argmax_x3]>0]=1
                l3[corr3[argmin_z3:argmax_z3, argmin_y3:argmax_y3, argmin_x3:argmax_x3]>0]=1

            # majority voting
            if result_val1 and result_val12 and result_val13:
                alpha12, beta12, gamma12 = rotations12[int(result_val1),-3:]
                alpha13, beta13, gamma13 = rotations13[int(result_val1),-3:]
                p12 = correct_match_majority(p1, p2, m1, alpha12, beta12, gamma12, rank=rank)
                p13 = correct_match_majority(p1, p3, m1, alpha13, beta13, gamma13, rank=rank)
                p1 += p12 + p13
                p1[p1<2]=0
                p1[p1>0]=1
                p1[l1>0]=0
                if np.any(p1):
                    p1 = clean_fast(p1)

            if result_val1 and result_val12 and result_val23:
                alpha12, beta12, gamma12 = rotations12[int(result_val1),-3:]
                alpha23, beta23, gamma23 = rotations23[int(result_val2),-3:]
                if np.any(p1):
                    p21 = correct_match_majority(p2, p1, m2, alpha12, beta12, gamma12, rank=rank, inverse=True)
                else:
                    p21 = np.zeros_like(p2)
                p23 = correct_match_majority(p2, p3, m2, alpha23, beta23, gamma23, rank=rank)
                p2 += p21 + p23
                p2[p2<2]=0
                p2[p2>0]=1
                p2[l2>0]=0
                if np.any(p2):
                    p2 = clean_fast(p2)

            if result_val1 and result_val13 and result_val23:
                alpha13, beta13, gamma13 = rotations13[int(result_val1),-3:]
                alpha23, beta23, gamma23 = rotations23[int(result_val2),-3:]
                if np.any(p1):
                    p31 = correct_match_majority(p3, p1, m3, alpha13, beta13, gamma13, rank=rank, inverse=True)
                else:
                    p31 = np.zeros_like(p3)
                if np.any(p2):
                    p32 = correct_match_majority(p3, p2, m3, alpha23, beta23, gamma23, rank=rank, inverse=True)
                else:
                    p32 = np.zeros_like(p3)
                p3 += p31 + p32
                p3[p3<2]=0
                p3[p3>0]=1
                p3[l3>0]=0
                if np.any(p3):
                    p3 = clean_fast(p3)

            # correction if N=2 (N=2 correction < majority voting)
            if result_val1 and result_val12 and not (result_val13 and result_val23):
                alpha12, beta12, gamma12 = rotations12[int(result_val1),-3:]
                if np.any(p1) and np.any(p2):
                    p1t, p2t = correct_match(p1, p2, m1, m2, l1, l2, alpha12, beta12, gamma12, rank=rank)
                    if not result_val13 and np.any(p1t):
                        p1 = clean_fast(p1t)
                        p1[l1>0]=0
                    if not result_val23 and np.any(p2t):
                        p2 = clean_fast(p2t)
                        p2[l2>0]=0

            if result_val1 and result_val13 and not (result_val12 and result_val23):
                alpha13, beta13, gamma13 = rotations13[int(result_val1),-3:]
                if np.any(p1) and np.any(p3):
                    p1t, p3t = correct_match(p1, p3, m1, m3, l1, l3, alpha13, beta13, gamma13, rank=rank)
                    if not result_val12 and np.any(p1t):
                        p1 = clean_fast(p1t)
                        p1[l1>0]=0
                    if not result_val23 and np.any(p3t):
                        p3 = clean_fast(p3t)
                        p3[l3>0]=0

            if result_val23 and not (result_val12 and result_val13):
                alpha23, beta23, gamma23 = rotations23[int(result_val2),-3:]
                if np.any(p2) and np.any(p3):
                    p2t, p3t = correct_match(p2, p3, m2, m3, l2, l3, alpha23, beta23, gamma23, rank=rank)
                    if not result_val12 and np.any(p2t):
                        p2 = clean_fast(p2t)
                        p2[l2>0]=0
                    if not result_val13 and np.any(p3t):
                        p3 = clean_fast(p3t)
                        p3[l3>0]=0

            # wait until the reading process is complete
            comm.Barrier()

            # save corrections
            if rank==0:
                if np.any(p1):
                    corr1[argmin_z:argmax_z, argmin_y:argmax_y, argmin_x:argmax_x] = (1-p1)*corr1[argmin_z:argmax_z, argmin_y:argmax_y, argmin_x:argmax_x] + (p1*result_val1).astype(corr1.dtype)
                if np.any(p2):
                    corr2[argmin_z2:argmax_z2, argmin_y2:argmax_y2, argmin_x2:argmax_x2] = (1-p2)*corr2[argmin_z2:argmax_z2, argmin_y2:argmax_y2, argmin_x2:argmax_x2] + (p2*result_val2).astype(corr2.dtype)
                if np.any(p3):
                    corr3[argmin_z3:argmax_z3, argmin_y3:argmax_y3, argmin_x3:argmax_x3] = (1-p3)*corr3[argmin_z3:argmax_z3, argmin_y3:argmax_y3, argmin_x3:argmax_x3] + (p3*result_val3).astype(corr3.dtype)

            # communicate p1
            if rank==0:
                for source in range(1, nprocs):
                    data = np.empty(7, dtype=np.int32)
                    comm.Recv([data, MPI.INT], source=source, tag=0)
                    min_z, max_z, min_y, max_y, min_x, max_x, val = data[:]
                    if np.any(data):
                        data = np.empty((max_z-min_z, max_y-min_y, max_x-min_x), dtype=np.int8)
                        for k in range(data.shape[0]):
                            comm.Recv([data[k], MPI.SIGNED_CHAR], source=source, tag=k+1)
                        corr1[min_z:max_z, min_y:max_y, min_x:max_x] = (1-data)*corr1[min_z:max_z, min_y:max_y, min_x:max_x] + (data*val).astype(corr1.dtype)
            else:
                if np.any(p1):
                    data = np.array([argmin_z,argmax_z,argmin_y,argmax_y,argmin_x,argmax_x,result_val1], dtype=np.int32)
                else:
                    data = np.zeros(7, dtype=np.int32)
                comm.Send([data, MPI.INT], dest=0, tag=0)
                if np.any(data):
                    data = p1.copy().astype(np.int8)
                    for k in range(data.shape[0]):
                        comm.Send([data[k], MPI.SIGNED_CHAR], dest=0, tag=k+1)

            # communicate p2
            if rank==0:
                for source in range(1, nprocs):
                    data = np.empty(7, dtype=np.int32)
                    comm.Recv([data, MPI.INT], source=source, tag=0)
                    min_z, max_z, min_y, max_y, min_x, max_x, val = data[:]
                    if np.any(data):
                        data = np.empty((max_z-min_z, max_y-min_y, max_x-min_x), dtype=np.int8)
                        for k in range(data.shape[0]):
                            comm.Recv([data[k], MPI.SIGNED_CHAR], source=source, tag=k+1)
                        corr2[min_z:max_z, min_y:max_y, min_x:max_x] = (1-data)*corr2[min_z:max_z, min_y:max_y, min_x:max_x] + (data*val).astype(corr2.dtype)
            else:
                if np.any(p2):
                    data = np.array([argmin_z2,argmax_z2,argmin_y2,argmax_y2,argmin_x2,argmax_x2,result_val2], dtype=np.int32)
                else:
                    data = np.zeros(7, dtype=np.int32)
                comm.Send([data, MPI.INT], dest=0, tag=0)
                if np.any(data):
                    data = p2.copy().astype(np.int8)
                    for k in range(data.shape[0]):
                        comm.Send([data[k], MPI.SIGNED_CHAR], dest=0, tag=k+1)

            # communicate p3
            if rank==0:
                for source in range(1, nprocs):
                    data = np.empty(7, dtype=np.int32)
                    comm.Recv([data, MPI.INT], source=source, tag=0)
                    min_z, max_z, min_y, max_y, min_x, max_x, val = data[:]
                    if np.any(data):
                        data = np.empty((max_z-min_z, max_y-min_y, max_x-min_x), dtype=np.int8)
                        for k in range(data.shape[0]):
                            comm.Recv([data[k], MPI.SIGNED_CHAR], source=source, tag=k+1)
                        corr3[min_z:max_z, min_y:max_y, min_x:max_x] = (1-data)*corr3[min_z:max_z, min_y:max_y, min_x:max_x] + (data*val).astype(corr3.dtype)
            else:
                if np.any(p3):
                    data = np.array([argmin_z3,argmax_z3,argmin_y3,argmax_y3,argmin_x3,argmax_x3,result_val3], dtype=np.int32)
                else:
                    data = np.zeros(7, dtype=np.int32)
                comm.Send([data, MPI.INT], dest=0, tag=0)
                if np.any(data):
                    data = p3.copy().astype(np.int8)
                    for k in range(data.shape[0]):
                        comm.Send([data[k], MPI.SIGNED_CHAR], dest=0, tag=k+1)

            # wait until the writing process is complete
            comm.Barrier()

        if rank==0:
            # save results
            save_data(corr1_path, corr1)
            save_data(corr2_path, corr2)
            save_data(corr3_path, corr3)

            # remove zarr files
            for dataset in bm.datasets:
                shutil.rmtree(f'{path_to_dir}/match.{dataset}.nrrd.zarr')
                shutil.rmtree(BASE+f'/mask.{dataset}.tif.zarr')
            shutil.rmtree(corr1_path + '.zarr')
            shutil.rmtree(corr2_path + '.zarr')
            shutil.rmtree(corr3_path + '.zarr')

            # calculation time
            print(int(round(time.time() - TIC)), 'sec')

    #=======================================================================================
    # create training data
    #=======================================================================================
    if bm.training_data:
        # determine largest plane
        max_y, max_x = 0, 0
        for path in bm.datasets:
            print(TiffInfo(path).shape, TiffInfo(path).dtype)
            _, ysh, xsh = TiffInfo(path).shape
            max_y, max_x = max(ysh, max_y), max(xsh, max_x)

        # training image
        img = np.zeros((0, max_y, max_x), np.uint16)
        val_img = np.zeros((0, max_y, max_x), np.uint16)
        for path in bm.datasets:
            zsh, ysh, xsh = TiffInfo(path).shape
            tmp = np.zeros((zsh, max_y, max_x), np.uint16)
            tmp[:,:ysh,:xsh] = imread(path)
            min_z, max_z = int(zsh*0.2), int(zsh*0.4)
            img = np.append(img, tmp[:min_z], axis=0)
            img = np.append(img, tmp[max_z:], axis=0)
            val_img = np.append(val_img, tmp[min_z:max_z], axis=0)

        # save training image
        imwrite(BASE+'/training_img.tif',img)
        imwrite(BASE+'/validation_img.tif',val_img)

        # create training labels
        if bm.model == 'explicit':
            labels = -np.ones((0, max_y, max_x, 2), np.int8)
            val_labels = -np.ones((0, max_y, max_x, 2), np.int8)
        else:
            labels = np.zeros((0, max_y, max_x), np.uint16)
            val_labels = np.zeros((0, max_y, max_x), np.uint16)

        for i, labels_path in enumerate(bm.labelDatasets):
            print('Label:', labels_path)
            label = load_data(labels_path)[0]

            if bm.model == 'explicit':
                mask_path = bm.maskDatasets[i]
                print('Mask:', mask_path)
                mask = load_data(mask_path)[0]
                label = create_boundary_labels(label, mask)
                print(label.shape)
                zsh, ysh, xsh, _ = label.shape
                tmp = -np.ones((zsh, max_y, max_x, 2), np.int8)
            else:
                label = label_in_ascending_order(label)
                print(label.shape, label.dtype)
                print('Max label value:', label.max())
                zsh, ysh, xsh = label.shape
                tmp = np.zeros((zsh, max_y, max_x), np.uint16)

            tmp[:,:ysh,:xsh] = label
            min_z, max_z = int(zsh*0.2), int(zsh*0.4)
            labels = np.append(labels, tmp[:min_z], axis=0)
            labels = np.append(labels, tmp[max_z:], axis=0)
            val_labels = np.append(val_labels, tmp[min_z:max_z], axis=0)

        # save training label
        if bm.model == 'explicit':
            np.save(BASE+'/training_labels.npy',labels)
            np.save(BASE+'/validation_labels.npy',val_labels)
        else:
            save_data(BASE+'/training_labels.nrrd',labels)
            save_data(BASE+'/validation_labels.nrrd',val_labels)

    #=======================================================================================
    # train
    #=======================================================================================
    if bm.train:
        from biomedisa.deeplearning import deep_learning

        # hyper parameters
        if bm.patch_size==64:
            batch_size = 24
        elif bm.patch_size==16:
            batch_size = 48

        # load image data
        images = load_data(bm.datasets[0])[0]
        val_img = load_data(bm.datasets[1])[0]

        # load label data
        if bm.model == 'explicit':
            labels = np.load(bm.labelDatasets[0])
            val_label = np.load(bm.labelDatasets[1])
        else:
            labels = load_data(bm.labelDatasets[0])[0]
            val_label = load_data(bm.labelDatasets[1])[0]

        # implicit or explicit boundary detection
        if bm.model == 'explicit':
            separation, ignore_mask, refinement, val_dice = False, True, True, True
        else:
            separation, ignore_mask, refinement, val_dice = True, False, False, False

        # train network
        deep_learning(images, labels, train=True, patch_normalization=True,
            path_to_model=bm.path_to_model, scaling=False, val_dice=val_dice,
            pretrained_model=bm.pretrained_model,
            flip_x=True, flip_y=True, flip_z=True, swapaxes=True,
            val_img_data=val_img, val_label_data=val_label, epochs=bm.epochs,
            x_patch=bm.patch_size, y_patch=bm.patch_size, z_patch=bm.patch_size, batch_size=batch_size,
            stride_size=bm.stride_size, validation_stride_size=bm.patch_size,
            separation=separation, ignore_mask=ignore_mask, refinement=refinement)

