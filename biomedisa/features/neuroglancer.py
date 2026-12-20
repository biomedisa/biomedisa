"""Prepare chunked Zarr previews for the web viewer (run on the slices queue)."""
import hashlib
import json
from itertools import product
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np


def array_source(path):
    path = Path(path)
    candidates = [path, Path(str(path) + '.zarr'), path.with_suffix('.zarr')]
    return next((p for p in candidates if (p / '.zarray').is_file()
                 and (p == path or p.stat().st_mtime_ns >= path.stat().st_mtime_ns)), None)


def cache_key(path, segmentation=False):
    path = Path(path).resolve()
    source = array_source(path)
    stamps = []
    for item in (path, source, source / '.zarray' if source else None,
                 source / '.zattrs' if source else None):
        if item is not None and item.exists():
            stat = item.stat()
            stamps.append((str(item), stat.st_mtime_ns, stat.st_size))
    stamp = (stamps, segmentation, 1)
    return hashlib.sha256(repr(stamp).encode()).hexdigest()


def remove_previews(path, cache_root):
    """Remove every cached version identified by its recorded source path."""
    root = Path(cache_root)
    if not root.is_dir():
        return
    source_path = str(Path(path).resolve())
    for directory in root.iterdir():
        if not directory.is_dir() or directory.is_symlink():
            continue
        try:
            info = json.loads((directory / 'preview.json').read_text())
        except (OSError, ValueError):
            continue
        if info.get('source_path') == source_path:
            shutil.rmtree(directory, ignore_errors=True)


def prepare_volume(path, cache_root, segmentation=False):
    """Publish a complete preview atomically; never alter the source volume."""
    import zarr
    from numcodecs import Zlib
    from biomedisa.features.biomedisa_helper import load_data, img_to_uint8, img_resize, unique
    from biomedisa.features.create_slices import contrast
    from glob import glob
    import tarfile

    destination = Path(cache_root) / cache_key(path, segmentation)
    if (destination / 'preview.json').is_file():
        return str(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(dir=destination.parent))
    try:
        path = Path(path)
        source = array_source(path)
        if source is not None:
            data = zarr.open_array(str(source), mode='r')
            attrs = dict(data.attrs)
        else:

            # load data and reduce data size
            path_to_data = str(path)
            path_to_dir, extension = os.path.splitext(path_to_data)
            if extension == '.gz':
                extension = os.path.splitext(path_to_dir)[1]
            if extension == '.tar':
                with tempfile.TemporaryDirectory() as temp_dir:
                    # extract files
                    if extension == '.tar':
                        tar = tarfile.open(path_to_data)
                        tar.extractall(path=temp_dir)
                        tar.close()
                        path_to_data = temp_dir
                    # load files
                    img_names = []
                    for data_type in ['.tif','.tiff','.am','.hdr','.mhd','.mha','.nrrd','.nii','.nii.gz','.zip','.mrc']:
                        img_names.extend(glob(path_to_data+'/**/*'+data_type, recursive=True))
                    img_names = sorted(img_names)
                    data = None
                    slicer_labels = True
                    for name in img_names:
                        if segmentation:
                            arr, header = load_data(name, slicer_labels=slicer_labels, return_labels=True)
                            if isinstance(header, dict) and "labels" in header:
                                slicer_labels = header["labels"]
                            labels = True
                        else:
                            arr, _ = load_data(name)
                            if arr is not None:
                                arr = img_to_uint8(arr)
                                arr = contrast(arr)
                            labels = False
                        if arr is not None and data is None:
                            arr = arr.astype(np.uint8)
                            zsh, ysh, xsh = arr.shape
                            scale = float(256) / float(max(zsh, ysh, xsh))
                            z_scale = int(zsh * scale)
                            y_scale = int(ysh * scale)
                            x_scale = int(xsh * scale)
                            data = img_resize(arr, z_scale, y_scale, x_scale, labels=labels)
                        elif arr is not None and data is not None:
                            arr = img_resize(arr, z_scale, y_scale, x_scale, labels=labels)
                            data = np.append(data, arr, axis=0)
            else:
                data, _ = load_data(path_to_data)
                if data is None or len(data.shape) != 3:
                    raise ValueError('The viewer requires a three-dimensional volume.')
                if segmentation:
                    data = data.astype(np.uint8)
                else:
                    data = img_to_uint8(data)
                    data = contrast(data)

            attrs = {}
        if data is None or len(data.shape) != 3:
            raise ValueError('The viewer requires a three-dimensional volume.')
        dtype = np.dtype(data.dtype)
        if segmentation:
            if dtype.kind not in 'ui':
                raise ValueError('Segmentation labels must be non-negative integers.')
            #dtype = np.dtype('uint64' if dtype.itemsize > 4 else 'uint32')
        elif dtype.kind == 'f':
            dtype = np.dtype('float32')
        elif dtype not in [np.dtype(t) for t in ('uint8', 'int8', 'uint16', 'int16', 'uint32', 'int32')]:
            raise ValueError('Unsupported image data type for Neuroglancer.')
        kwargs = {'zarr_format': 2} if int(zarr.__version__.split('.')[0]) >= 3 else {'zarr_version': 2}
        output = zarr.open_array(str(temporary), mode='w', shape=data.shape,
                                 chunks=(64, 64, 64), dtype=dtype,
                                 compressor=Zlib(level=5), **kwargs)
        segments = set()
        low, high = float('inf'), float('-inf')
        for offsets in product(*(range(0, size, 64) for size in data.shape)):
            region = tuple(slice(start, start + 64) for start in offsets)
            block = np.asarray(data[region])
            if segmentation and np.any(block < 0):
                raise ValueError('Segmentation labels must be non-negative integers.')
            output[region] = block
            if segmentation:
                segments.update(int(v) for v in np.unique(block) if v != 0)
            else:
                finite = block[np.isfinite(block)]
                if finite.size:
                    low, high = min(low, float(finite.min())), max(high, float(finite.max()))
        output.attrs.update(attrs)
        axes = attrs.get('_ARRAY_DIMENSIONS', ['z', 'y', 'x'])
        if len(axes) != 3 or len(set(axes)) != 3 or not all(isinstance(axis, str) for axis in axes):
            raise ValueError('Expected three unique dimension names.')
        output.attrs['_ARRAY_DIMENSIONS'] = axes
        info = {'source_path': str(path.resolve()),
                'shape': list(data.shape), 'dimensions': output.attrs['_ARRAY_DIMENSIONS'],
                'segments': [str(v) for v in sorted(segments)],
                'range': [low, high] if np.isfinite(low) else [0, 1]}
        (temporary / 'preview.json').write_text(json.dumps(info))
        if not path.exists():
            raise FileNotFoundError('The preview source was removed during conversion.')
        try:
            os.rename(temporary, destination)
        except OSError:
            if not (destination / 'preview.json').is_file():
                raise
        return str(destination)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def prepare_preview(path_to_data, path_to_label=None):
    """Drop-in worker job for uploaded images and interpolation results."""
    from django.conf import settings
    root = Path(settings.PRIVATE_STORAGE_ROOT) / 'neuroglancer'
    prepare_volume(path_to_data, root)
    if path_to_label:
        prepare_volume(path_to_label, root, segmentation=True)
