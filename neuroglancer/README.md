# Neuroglancer in the Biomedisa web application

The web application now uses Django routes, a template, and the existing `slices`
RQ worker. The standalone HTML and conversion scripts in this directory are the original
prototypes. `server.py` now serves the actual standalone Neuroglancer frontend.

## Open the examples

With the Django web server running, visit:

- `/neuroglancer/demo/?id=tumor.tif` (image)
- `/neuroglancer/demo/?id=final.tumor.nrrd` (image and segmentation)
- `/neuroglancer/demo/?id=mouse_molar_tooth.tif`
- `/neuroglancer/demo/?id=final.mouse_molar_tooth.nrrd.zarr`

The examples can reside directly in `media/` or in `media/images/`. A standalone
three-dimensional Zarr v2 array is accepted. For a TIFF or NRRD volume, a newer
sidecar `file.ext.zarr` or `file.zarr` is used when available; otherwise Biomedisa
reads the source volume. Preview conversion preserves voxel values and creates
64×64×64, zlib-compressed Zarr v2 chunks, with explicit z/y/x dimension names.
The viewer uses voxel coordinates; physical spacing/origin/orientation from
TIFF/NRRD headers are not applied. Grouped OME-Zarr and multiscale pyramids are not handled by this converter.

App and Storage volume-viewer buttons now open Neuroglancer. Selecting a label
or final segmentation also adds the image from its project when one is available.
Mesh visualization continues to use ParaView. Legacy PNG viewer endpoints remain
available. The repository listing's slice-viewer button opens the same Neuroglancer
preparation flow via `/neuroglancer/demo/?specimen=<id>`, using the specimen's
first processed image (`imageType=1`). Repository viewing remains public, matching
the existing repository routes; nested file paths are resolved from database records.
The specimen detail page uses `/neuroglancer/demo/?processed=<id>` to open the
selected processed image, label, or final segmentation. Labels and final
segmentations include the specimen's first processed image as an overlay when available.

## Worker and frontend configuration

Keep Redis and the `slices` worker running (`start_workers.sh` already starts it).
The worker must share `PRIVATE_STORAGE_ROOT` with Django. Uploaded images,
interpolation results, and postprocessing results now enqueue Zarr preparation.
If no preview exists when a viewer opens, the page queues preparation and polls
until the complete preview is available. Failed jobs show an error; inspect/retry
them using RQ after correcting the input or worker problem.

The default frontend is `https://neuroglancer-demo.appspot.com/`. For a self-hosted
frontend, set this entry in `biomedisa_app/config.py` and restart Django:

```python
'NEUROGLANCER_URL': 'https://viewer.example.org/',
```

For local development, set `NEUROGLANCER_URL` to `http://localhost:8000/`
and run from the repository root:

```bash
python neuroglancer/server.py
```

Stop any instance of the old script first. Restart Django after changing config.
The server caches the official standalone frontend and its JS/CSS/WASM assets
in `neuroglancer/client/`, downloading missing assets on first use. Initial use
requires Internet access. It serves the viewer at `/` regardless of the working
directory; it does not serve Zarr data or a project directory listing. Volume data
still comes from Django on port 8080. For an existing standalone frontend build,
use `--frontend-dir /path/to/build --offline`. The old `neuroglancer.html` refers
to a missing `bundle.js` and is not an entry point for the integrated viewer.

This must point to a complete Neuroglancer deployment, not a `bundle.js` file.
For HTTP development, host the frontend on HTTP as well. An HTTPS frontend may
be blocked from loading HTTP data or require local-network permission for
localhost. In production both URLs should use HTTPS. The URL Django sees must
be reachable from the user's browser; configure your reverse proxy's forwarded
host/scheme settings accordingly. Allow iframe embedding on your frontend, or
use the page's **Open full screen** link.

The source URL syntax and array metadata follow the
[Neuroglancer Zarr documentation](https://neuroglancer-docs.web.app/datasource/zarr/index.html).
The grayscale shader uses the
[documented `toRaw` shader API](https://github.com/google/neuroglancer/blob/master/src/sliceview/image_layer_rendering.md).

## Data access and cache

Django checks ownership before issuing private viewer links. Chunk URLs contain
signed, one-hour capabilities scoped to a single volume; they allow the separate
frontend origin to load chunks without session cookies. Treat those URLs as
share links. Ownership/source existence is checked again for each request.
CORS permits the configured frontend origin, including missing-chunk responses
and OPTIONS requests. Paths cannot leave the preview directory. The source
files are never modified or exposed through a new public media symlink.

Previews are cached in `PRIVATE_STORAGE_ROOT/neuroglancer/<fingerprint>/` and
published atomically. Fingerprints include source path, modification time, size,
Zarr metadata, and whether the layer is a segmentation. For in-place edits to
existing Zarr chunks, update the store directory modification time or remove its
preview cache so it is regenerated. Reload the viewer page to renew expired
links. Deleting an upload revokes its links and removes cached previews for that
source, including older fingerprints and both image and segmentation variants.
Previews are matched using the source path recorded in their metadata.
Source Zarr sidecars are not preview caches and are retained.

## Validation

```bash
python manage.py check
python manage.py test biomedisa_app.test_neuroglancer
```

No database migration or additional Neuroglancer Python dependency is required.
Zarr and numcodecs are used by the preview converter.
