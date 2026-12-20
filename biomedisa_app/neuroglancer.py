"""Django entry points and short-lived, read-only Zarr access for Neuroglancer."""
import json
from pathlib import Path
from urllib.parse import quote, urlsplit

from django.conf import settings
from django.core import signing
from django.http import FileResponse, Http404, HttpResponse, JsonResponse
from django.shortcuts import get_object_or_404, render
from django.urls import reverse
from django.contrib.auth.decorators import login_required
from redis import Redis
from redis.exceptions import RedisError
from rq import Queue

from biomedisa.features.neuroglancer import cache_key, prepare_volume
from biomedisa_app.models import Upload, ProcessedData

SALT = 'biomedisa.neuroglancer'


def cache_root():
    return Path(settings.PRIVATE_STORAGE_ROOT) / 'neuroglancer'


def viewer_base():
    return getattr(settings, 'NEUROGLANCER_URL', 'https://neuroglancer-demo.appspot.com/').rstrip('/') + '/'


def demo_path(name):
    # Only top-level volume files explicitly placed in the demo directories.
    if not name or Path(name).name != name or name.startswith('.'):
        raise Http404
    for root in (Path(settings.MEDIA_ROOT), Path(settings.MEDIA_ROOT) / 'images'):
        candidate = root / name
        if candidate.exists() and not candidate.is_symlink() and (
                candidate.suffix.lower() in ('.am', '.tif', '.tiff', '.nrrd', '.nii', '.nii.gz', '.mrc', '.zarr', '.tar', '.tar.gz')):
            return candidate
    raise Http404


def resolve_source(spec):
    if 'upload' in spec:
        upload = get_object_or_404(Upload, pk=spec['upload'], user_id=spec['user'])
        return Path(upload.pic.path)
    if 'processed' in spec:
        processed = get_object_or_404(ProcessedData, pk=spec['processed'], imageType__in=(1, 2, 3))
        return Path(processed.pic.path)
    return demo_path(spec['demo'])


def sources_for_upload(upload, user):
    sources = []
    if upload.imageType in (2, 3) and upload.project > 0:
        image = Upload.objects.filter(user=user, project=upload.project, imageType=1).order_by('id').first()
        if image:
            sources.append({'upload': image.pk, 'user': user.pk, 'segmentation': False})
    sources.append({'upload': upload.pk, 'user': user.pk, 'segmentation': upload.imageType in (2, 3)})
    return sources


@login_required
def viewer(request, id):
    upload = get_object_or_404(Upload, pk=id, user=request.user)
    return page(request, sources_for_upload(upload, request.user), upload.shortfilename)


def demo(request):
    if 'processed' in request.GET:
        processed_id = request.GET['processed']
        if not processed_id.isdecimal():
            raise Http404
        processed = get_object_or_404(ProcessedData, pk=int(processed_id), imageType__in=(1, 2, 3))
        sources = []
        segmentation = processed.imageType in (2, 3)
        if segmentation:
            image = ProcessedData.objects.filter(
                specimen_id=processed.specimen_id, imageType=1).order_by('pk').first()
            if image is not None:
                sources.append({'processed': image.pk, 'segmentation': False})
        sources.append({'processed': processed.pk, 'segmentation': segmentation})
        return page(request, sources, processed.shortfilename or Path(processed.pic.name).name)
    if 'specimen' in request.GET:
        specimen_id = request.GET['specimen']
        if not specimen_id.isdecimal():
            raise Http404
        # Repository slice previews use the specimen's processed image.
        # Repository viewing is public, like the existing sliceviewer route.
        processed = ProcessedData.objects.filter(
            specimen_id=int(specimen_id), imageType=1).order_by('pk').first()
        if processed is None:
            raise Http404
        return page(request, [{'processed': processed.pk, 'segmentation': False}],
                    processed.shortfilename or Path(processed.pic.name).name)
    name = request.GET.get('id', 'tumor.tif')
    demo_path(name)
    segmentation = name.startswith(('labels.', 'final.'))
    sources = []
    if segmentation:
        stem = name.split('.', 1)[1].removesuffix('.zarr')
        stem = Path(stem).stem
        for image_name in (stem+'.tif', stem+'.zarr', stem+'.tar', stem+'.tar.gz', stem+'.am', stem+'.nii.gz', stem+'.mrc', stem+'.nrrd'):
            try:
                demo_path(image_name)
                sources.append({'demo': image_name, 'segmentation': False})
                break
            except Http404:
                pass
    sources.append({'demo': name, 'segmentation': segmentation})
    return page(request, sources, name)


def page(request, sources, title):
    ticket = signing.dumps(sources, salt=SALT, compress=True)
    return render(request, 'neuroglancer.html', {
        'title': title, 'status_url': reverse('neuroglancer_state', args=[ticket]),
    })


def state(request, ticket):
    try:
        sources = signing.loads(ticket, salt=SALT, max_age=3600)
    except signing.BadSignature:
        raise Http404
    # Signed URLs enable the separate viewer origin to fetch data without cookies.
    layers = []
    shape = None
    dimensions = None
    for spec in sources:
        path = resolve_source(spec)
        if not path.exists():
            return JsonResponse({'error': 'The source volume is no longer available.'}, status=404)
        segmentation = spec['segmentation']
        key = cache_key(path, segmentation)
        destination = cache_root() / key
        if not (destination / 'preview.json').exists():
            try:
                queue = Queue('slices', connection=Redis())
                job_id = 'neuroglancer-' + key
                job = queue.fetch_job(job_id)
                if job is not None and job.is_failed:
                    return JsonResponse({'error': 'Volume preparation failed. Check the slices worker log.'}, status=422)
                if job is None or job.is_finished:
                    queue.enqueue_call(prepare_volume, args=(str(path), str(cache_root()), segmentation),
                                       job_id=job_id, timeout=-1, result_ttl=3600)
            except RedisError:
                return JsonResponse({'error': 'Volume preparation is unavailable. Check Redis and the slices worker.'}, status=503)
            return JsonResponse({'pending': True}, status=202)
        info = json.loads((destination / 'preview.json').read_text())
        if shape is not None and (shape != info['shape'] or dimensions != info['dimensions']):
            return JsonResponse({'error': 'Image and segmentation dimensions do not match.'}, status=422)
        shape, dimensions = info['shape'], info['dimensions']
        token = signing.dumps({'source': spec, 'key': key}, salt=SALT, compress=True)
        url = request.build_absolute_uri(reverse('neuroglancer_data', args=[token, '']))
        layer = {'name': path.name, 'type': 'segmentation' if segmentation else 'image',
                 'source': {'url': url + '|zarr2:'}}
        if segmentation:
            layer.update(segments=info['segments'], selectedAlpha=0.5, notSelectedAlpha=0,
                         hideSegmentZero=True)
        else:
            low, high = info['range']
            high = max(high, low + 1)
            layer['shader'] = ('void main() { emitGrayscale(clamp((float(toRaw(getDataValue())) - '
                               f'{float(low)!r}) / {float(high-low)!r}, 0.0, 1.0)); }}')
        layers.append(layer)
    viewer_state = {'dimensions': {name: [1, ''] for name in dimensions},
                    'position': [v / 2 for v in shape], 'layers': layers,
                    'layout': '4panel', 'selectedLayer': {'layer': layers[0]['name']}}
    return JsonResponse({'url': viewer_base() + '#!' + quote(json.dumps(viewer_state, separators=(',', ':')), safe='')})


def data(request, token, key):
    origin = urlsplit(viewer_base())
    allowed_origin = f'{origin.scheme}://{origin.netloc}'
    try:
        grant = signing.loads(token, salt=SALT, max_age=3600)
        path = resolve_source(grant['source'])
        if cache_key(path, grant['source']['segmentation']) != grant['key']:
            raise Http404
        root = (cache_root() / grant['key']).resolve()
        target = (root / key).resolve()
        if not target.is_relative_to(root) or not key or key == 'preview.json':
            raise Http404
        if request.method == 'OPTIONS':
            response = HttpResponse(status=204)
        elif request.method in ('GET', 'HEAD'):
            if not target.is_file():
                raise Http404
            response = FileResponse(target.open('rb'), content_type='application/json' if target.name.startswith('.') else 'application/octet-stream')
        else:
            response = HttpResponse(status=405)
    except (signing.BadSignature, FileNotFoundError, Http404):
        response = HttpResponse(status=404)
    response['Access-Control-Allow-Origin'] = allowed_origin
    response['Access-Control-Allow-Methods'] = 'GET, HEAD, OPTIONS'
    response['Access-Control-Allow-Headers'] = 'Range, Content-Type'
    response['Access-Control-Expose-Headers'] = 'Content-Length'
    response['Access-Control-Allow-Private-Network'] = 'true'
    response['Cache-Control'] = 'private, max-age=300'
    response['Vary'] = 'Origin'
    return response
