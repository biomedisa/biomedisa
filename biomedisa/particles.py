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

from biomedisa.features.biomedisa_helper import *
from biomedisa.matching import *
from scipy import ndimage
import numpy as np
import time

def resolve_label_mapping(mapping):
    resolved = np.full(len(mapping), -1, dtype=np.int64)
    resolved[0] = 0

    for start in range(1, len(mapping)):
        if resolved[start] >= 0:
            continue

        path = []
        positions = {}
        current = start

        while True:
            if resolved[current] >= 0:
                target = resolved[current]
                break

            if current in positions:
                # Cycle: keep the smallest label
                target = min(path[positions[current]:])
                break

            positions[current] = len(path)
            path.append(current)

            if mapping[current] == current:
                target = current
                break

            current = int(mapping[current])

        for value in path:
            resolved[value] = target

    return resolved

@numba.jit(nopython=True)
def apply_label_mapping(arr, mapping):
    zsh, ysh, xsh = arr.shape
    for k in range(zsh):
        for l in range(ysh):
            for m in range(xsh):
                value = arr[k,l,m]
                if value > 0:
                    arr[k,l,m] = mapping[value]

def label_particles(boundaries=None, boundaries_path=None, mask_data=None, mask_path=None,
    header=None, result_path=None, min_particle_size=1000, zoom_factor=None, label_path=None):
    """
    Removes boundary pixels from a binary mask and labels the remaining connected
    components with unique integer values.

    Parameters
    ----------
    boundaries_path : str
        Path to the file containing boundary pixels.
    mask_path : str
        Path to the binary mask file.
    result_path : str, optional
        Path to the output file.
    min_particle_size : int, optional
        Minimum allowed size (in pixels) for connected components. Objects smaller
        than this threshold are removed.
    zoom_factor : float, optional
        For scaling particle size by this factor (e.g. 0.5).
    label_path : str, optional
        Path to the pre-segmented particles.
    """

    if label_path:
        labeled_array = load_data(label_path)[0]
    else:
        # load mask
        TIC = time.time()
        if mask_data is None:
            print('Mask:', mask_path)
            mask_data = load_data(mask_path)[0]
        mask_data = mask_data.astype(np.uint8)
        mask_data[mask_data>0]=1

        # remove boundary
        labeled_array = mask_data.copy()
        if boundaries is None:
            boundaries = load_data(boundaries_path)[0]
        labeled_array[boundaries>0]=0
        print('Shape:', boundaries.shape)
        del boundaries
        print('Data loaded:', int(time.time() - TIC), 'sec')

        # downsize mask
        if zoom_factor and zoom_factor!=1:
            mask_data = ndimage.zoom(mask_data, zoom_factor, order=0)

        # label particles individually
        TIC = time.time()
        s = [[[0,0,0], [0,1,0], [0,0,0]], [[0,1,0], [1,1,1], [0,1,0]], [[0,0,0], [0,1,0], [0,0,0]]]
        labeled_array = labeled_array.astype(np.uint32)
        ndimage.label(labeled_array, structure=s, output=labeled_array)
        print('Label particles:', int(time.time() - TIC), 'sec')

    # downsize labels
    if zoom_factor and zoom_factor!=1:
        labeled_array = ndimage.zoom(labeled_array, zoom_factor, order=0)
    print('Label shape:', labeled_array.shape)

    # fill segments up to mask
    if not label_path:
        TIC = time.time()
        nearest_indices = np.zeros(((3,) + labeled_array.shape), dtype=np.uint16)
        #ndimage.distance_transform_edt(labeled_array==0, return_distances=False, return_indices=True, indices=nearest_indices)
        distances = np.zeros(labeled_array.shape, dtype=np.float32)
        distances[labeled_array==0] = np.inf
        nearest_indices = init_indices(nearest_indices) # TODO: use global index and calculate z,y,x on the fly
        nearest_indices = nearest_neighbour_indices(distances, mask_data, nearest_indices)
        labeled_array = nearest_neighbour(labeled_array, mask_data, nearest_indices)
        print('Segments refilled:', int(time.time() - TIC), 'sec')

    # sort according to size, label in ascending order, remove small particles
    TIC = time.time()
    lv, ln = unique(labeled_array, return_counts=True)
    t = []
    for v,n in zip(lv, ln):
        t.append((n,v))
    t = sorted(t, key=lambda x: x[0])[::-1]
    ref = np.zeros(int(np.amax(lv))+1, dtype=np.int32)
    for i,nv in enumerate(t):
        if nv[0]>=min_particle_size:
            ref[int(nv[1])] = i
    labeled_array = change_label_values(labeled_array, ref)
    print('Sorting and removing of small particles done:', int(time.time() - TIC), 'sec')

    # fill inclusions and pores
    TIC = time.time()
    bounding_boxes = get_bounding_boxes(labeled_array)
    lv, ln = unique(labeled_array, return_counts=True)
    for value in lv[1:]:
        argmin_z, argmax_z, argmin_y, argmax_y, argmin_x, argmax_x = bounding_boxes[value-1]
        p1 = np.zeros((argmax_z-argmin_z,argmax_y-argmin_y,argmax_x-argmin_x), dtype=np.uint8)
        p1[labeled_array[argmin_z:argmax_z, argmin_y:argmax_y, argmin_x:argmax_x]==value]=1
        if np.any(p1):
            p1 = fill_fast(p1)
            labeled_array[argmin_z:argmax_z, argmin_y:argmax_y, argmin_x:argmax_x][p1==1] = value
    print('Inclusions filled:', int(time.time() - TIC), 'sec')

    # fill segments up to mask
    labeled_array_original = labeled_array.copy()
    if not label_path:
        TIC = time.time()
        nearest_indices = np.zeros(((3,) + labeled_array.shape), dtype=np.uint16)
        #ndimage.distance_transform_edt(labeled_array==0, return_distances=False, return_indices=True, indices=nearest_indices)
        distances = np.zeros(labeled_array.shape, dtype=np.float32)
        distances[labeled_array==0] = np.inf
        nearest_indices = init_indices(nearest_indices) # TODO: use global index and calculate z,y,x on the fly
        nearest_indices = nearest_neighbour_indices(distances, mask_data, nearest_indices)
        labeled_array = nearest_neighbour(labeled_array, mask_data, nearest_indices)
        print('Segments refilled:', int(time.time() - TIC), 'sec')

    # remove embeddings
    TIC = time.time()
    while True:
        bounding_boxes = get_bounding_boxes(labeled_array)
        max_label = int(np.amax(labeled_array))
        total_boundary = np.zeros(max_label + 1, dtype=np.uint32)
        embedded_boundary = np.zeros_like(total_boundary)
        total_boundary, embedded_boundary = get_boundary_sizes(labeled_array, total_boundary, embedded_boundary)
        embeddings = np.flatnonzero((total_boundary > 0) & (embedded_boundary > 0.5 * total_boundary))

        # Initialize identity mapping
        mapping = np.arange(max_label + 1, dtype=np.uint32)

        for value in embeddings:
            argmin_z, argmax_z, argmin_y, argmax_y, argmin_x, argmax_x = bounding_boxes[value-1]
            p1 = labeled_array[argmin_z:argmax_z, argmin_y:argmax_y, argmin_x:argmax_x]
            new_labels = is_mostly_inside(p1, value)
            target = np.argmax(new_labels)
            if target > 0 and target != value:
                mapping[value] = target

        # Resolve chains and cycles
        mapping = resolve_label_mapping(mapping)

        # Count actual changes
        changed = np.count_nonzero(mapping != np.arange(max_label + 1))

        if changed == 0:
            break

        # Apply all changes simultaneously
        apply_label_mapping(labeled_array, mapping)
        apply_label_mapping(labeled_array_original, mapping)

        print(f'Particle labels changed: {changed}')

    print('Embeddings removed:', int(time.time() - TIC), 'sec')
    labeled_array = labeled_array_original.copy()

    # label in ascending order
    labeled_array = label_in_ascending_order(labeled_array)

    # save results
    if result_path:
        save_data(result_path, labeled_array, header=header)
        print('Saving done.')

    return labeled_array

