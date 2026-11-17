import json
from pathlib import Path
import tempfile
from unittest.mock import patch
from urllib.parse import unquote, urlsplit

import numpy as np
import zarr
from django.core import signing
from django.http import Http404
from django.test import SimpleTestCase, RequestFactory, override_settings

from biomedisa.features.neuroglancer import cache_key, prepare_volume, remove_previews
from biomedisa_app import neuroglancer as ng


class NeuroglancerTests(SimpleTestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.settings = override_settings(MEDIA_ROOT=str(self.root),
            PRIVATE_STORAGE_ROOT=str(self.root / 'private'),
            NEUROGLANCER_URL='https://viewer.example/', ALLOWED_HOSTS=['testserver'])
        self.settings.enable()
        self.addCleanup(self.settings.disable)
        self.factory = RequestFactory()
        self.image = self.root / 'tumor.zarr'
        self.values = np.arange(5 * 6 * 7, dtype=np.uint16).reshape(5, 6, 7)
        kwargs = {'zarr_format': 2} if int(zarr.__version__.split('.')[0]) >= 3 else {'zarr_version': 2}
        array = zarr.open_array(str(self.image), mode='w', shape=self.values.shape,
                               dtype=self.values.dtype, **kwargs)
        array[:] = self.values
        self.spec = {'demo': self.image.name, 'segmentation': False}

    def prepare(self, spec=None):
        spec = spec or self.spec
        return Path(prepare_volume(ng.resolve_source(spec), ng.cache_root(), spec['segmentation']))

    def grant(self):
        return signing.dumps({'source': self.spec, 'key': cache_key(self.image)}, salt=ng.SALT)

    def test_conversion_preserves_values_and_metadata(self):
        root = self.prepare()
        np.testing.assert_array_equal(zarr.open_array(str(root), mode='r')[:], self.values)
        info = json.loads((root / 'preview.json').read_text())
        self.assertEqual(info['shape'], [5, 6, 7])
        self.assertEqual(info['range'], [0, 209])
        self.assertEqual(info['dimensions'], ['z', 'y', 'x'])
        self.assertEqual(self.prepare(), root)

    def test_source_deletion_removes_all_versions_and_keeps_other_sources(self):
        from types import SimpleNamespace
        from biomedisa_app.models import delete_files
        first = self.prepare()
        labels = Path(prepare_volume(self.image, ng.cache_root(), segmentation=True))
        info = json.loads((first / 'preview.json').read_text())
        old = ng.cache_root() / ('a' * 64)
        old.mkdir()
        (old / 'preview.json').write_text(json.dumps(info))
        unrelated = ng.cache_root() / ('b' * 64)
        unrelated.mkdir()
        (unrelated / 'preview.json').write_text(json.dumps({'source_path': '/other/source'}))
        # Cleanup works after source removal, when its fingerprint has changed.
        import shutil
        shutil.rmtree(self.image)
        with patch('biomedisa_app.models.PRIVATE_STORAGE_ROOT', str(self.root / 'private')):
            delete_files(SimpleNamespace(pic=SimpleNamespace(path=str(self.image))), 'preview')
        for directory in (first, labels, old):
            self.assertFalse(directory.exists())
        self.assertTrue(unrelated.exists())

    def test_cleanup_with_missing_cache(self):
        remove_previews(self.image, self.root / 'missing')

    def test_deleted_source_during_conversion_is_not_published(self):
        path = self.root / 'removed.tif'
        path.write_bytes(b'source')
        def load(*args):
            path.unlink()
            return self.values, None
        with patch('biomedisa.features.biomedisa_helper.load_data', side_effect=load):
            with self.assertRaises(FileNotFoundError):
                prepare_volume(path, ng.cache_root())
        self.assertEqual(list(ng.cache_root().iterdir()), [])

    def test_segmentation_ids_and_image_overlay(self):
        path = self.root / 'final.tumor.zarr'
        kwargs = {'zarr_format': 2} if int(zarr.__version__.split('.')[0]) >= 3 else {'zarr_version': 2}
        array = zarr.open_array(str(path), mode='w', shape=self.values.shape,
                               dtype='uint16', **kwargs)
        array[:] = np.where(self.values > 100, 100, 0)
        labels = {'demo': path.name, 'segmentation': True}
        self.prepare(); self.prepare(labels)
        token = signing.dumps([self.spec, labels], salt=ng.SALT)
        response = ng.state(self.factory.get('/'), token)
        url = json.loads(response.content)['url']
        state = json.loads(unquote(urlsplit(url).fragment[1:]))
        self.assertEqual(state['position'], [2.5, 3, 3.5])
        self.assertEqual(state['layers'][1]['segments'], ['100'])
        self.assertEqual(state['layers'][0]['type'], 'image')
        self.assertIn('|zarr2:', state['layers'][0]['source']['url'])
        self.assertIn('toRaw(getDataValue())', state['layers'][0]['shader'])

    def test_chunk_access_cors_and_traversal(self):
        self.prepare()
        token = self.grant()
        response = ng.data(self.factory.get('/'), token, '.zarray')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(json.loads(b''.join(response.streaming_content))['shape'], [5, 6, 7])
        response.close()
        self.assertEqual(response['Access-Control-Allow-Origin'], 'https://viewer.example')
        for key in ('../tumor.zarr/.zarray', '/etc/passwd', 'preview.json', 'missing'):
            self.assertEqual(ng.data(self.factory.get('/'), token, key).status_code, 404)
        self.assertEqual(ng.data(self.factory.options('/'), token, '.zarray').status_code, 204)
        self.assertEqual(ng.data(self.factory.get('/'), token + 'invalid', '.zarray').status_code, 404)

    def test_expired_ticket_and_disallowed_demo(self):
        for name in ('../tumor.zarr', '/etc/passwd', '.hidden', None):
            with self.assertRaises(Http404):
                ng.demo_path(name)
        with patch('django.core.signing.time.time', return_value=1):
            token = self.grant()
        self.assertEqual(ng.data(self.factory.get('/'), token, '.zarray').status_code, 404)

    def test_pending_job_is_queued_once_and_failure_is_reported(self):
        token = signing.dumps([self.spec], salt=ng.SALT)
        with patch.object(ng, 'Queue') as queue, patch.object(ng, 'Redis'):
            queue.return_value.fetch_job.return_value = None
            response = ng.state(self.factory.get('/'), token)
            self.assertEqual(response.status_code, 202)
            queue.return_value.enqueue_call.assert_called_once()
            from unittest.mock import Mock
            job = Mock(is_failed=False, is_finished=False)
            queue.return_value.fetch_job.return_value = job
            ng.state(self.factory.get('/'), token)
            self.assertEqual(queue.return_value.enqueue_call.call_count, 1)
            job.is_failed = True
            self.assertEqual(ng.state(self.factory.get('/'), token).status_code, 422)

    def test_upload_ownership_and_deleted_source(self):
        spec = {'upload': 7, 'user': 3, 'segmentation': False}
        with patch.object(ng, 'get_object_or_404', side_effect=Http404) as lookup:
            with self.assertRaises(Http404):
                ng.resolve_source(spec)
            lookup.assert_called_once_with(ng.Upload, pk=7, user_id=3)
        request = self.factory.get('/')
        from types import SimpleNamespace
        request.user = SimpleNamespace(is_authenticated=True, pk=3)
        with patch.object(ng, 'get_object_or_404', side_effect=Http404) as lookup:
            with self.assertRaises(Http404):
                ng.viewer(request, 7)
            lookup.assert_called_once_with(ng.Upload, pk=7, user=request.user)

    def test_demo_page_is_rendered(self):
        response = ng.demo(self.factory.get('/neuroglancer/demo/', {'id': 'tumor.zarr'}))
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'Neuroglancer volume viewer', response.content)

    def test_repository_demo_queues_preview_and_serves_nested_source(self):
        from types import SimpleNamespace
        import re
        nested = self.root / 'repository' / 'specimen' / 'image.zarr'
        nested.parent.mkdir(parents=True)
        self.image.rename(nested)
        processed = SimpleNamespace(pk=17, pic=SimpleNamespace(path=str(nested),
            name='repository/specimen/image.zarr'), shortfilename='image.zarr')
        with patch.object(ng.ProcessedData.objects, 'filter') as records:
            records.return_value.order_by.return_value.first.return_value = processed
            response = ng.demo(self.factory.get('/', {'specimen': '42'}))
            records.assert_called_once_with(specimen_id=42, imageType=1)
        status_url = json.loads(re.search(
            r'<script id="status-url" type="application/json">(.*?)</script>',
            response.content.decode()).group(1))
        from django.test import Client
        client = Client()
        with patch.object(ng, 'get_object_or_404', return_value=processed) as lookup:
            with patch.object(ng, 'Queue') as queue, patch.object(ng, 'Redis'):
                queue.return_value.fetch_job.return_value = None
                self.assertEqual(client.get(status_url).status_code, 202)
                queue.return_value.enqueue_call.assert_called_once_with(prepare_volume,
                    args=(str(nested), str(ng.cache_root()), False),
                    job_id='neuroglancer-' + cache_key(nested), timeout=-1, result_ttl=3600)
            prepare_volume(nested, ng.cache_root())
            response = client.get(status_url)
            self.assertEqual(response.status_code, 200)
            state = json.loads(unquote(urlsplit(response.json()['url']).fragment[1:]))
            base = urlsplit(state['layers'][0]['source']['url'].split('|')[0]).path
            response = client.get(base + '.zarray')
            self.assertEqual(response.status_code, 200)
            self.assertEqual(json.loads(b''.join(response.streaming_content))['shape'], [5, 6, 7])
            response.close()
            lookup.assert_called_with(ng.ProcessedData, pk=17, imageType__in=(1, 2, 3))
            lookup.side_effect = Http404
            self.assertEqual(client.get(base + '.zarray').status_code, 404)

    def test_repository_demo_missing_image_and_invalid_specimen(self):
        for value in ('', '../image', 'abc'):
            with self.assertRaises(Http404):
                ng.demo(self.factory.get('/', {'specimen': value}))
        with patch.object(ng.ProcessedData.objects, 'filter') as records:
            records.return_value.order_by.return_value.first.return_value = None
            with self.assertRaises(Http404):
                ng.demo(self.factory.get('/', {'specimen': '42'}))

    def test_processed_demo_selects_image_or_segmentation_with_overlay(self):
        from types import SimpleNamespace
        processed = SimpleNamespace(pk=17, imageType=1, specimen_id=42,
            shortfilename='image.tif', pic=SimpleNamespace(name='nested/image.tif'))
        with patch.object(ng, 'get_object_or_404', return_value=processed) as lookup, \
                patch.object(ng, 'page') as page, \
                patch.object(ng.ProcessedData.objects, 'filter') as records:
            request = self.factory.get('/', {'processed': '17'})
            ng.demo(request)
            lookup.assert_called_with(ng.ProcessedData, pk=17, imageType__in=(1, 2, 3))
            page.assert_called_with(request, [{'processed': 17, 'segmentation': False}], 'image.tif')
            records.assert_not_called()
            for image_type in (2, 3):
                processed.imageType = image_type
                records.return_value.order_by.return_value.first.return_value = SimpleNamespace(pk=16)
                ng.demo(request)
                records.assert_called_with(specimen_id=42, imageType=1)
                page.assert_called_with(request, [
                    {'processed': 16, 'segmentation': False},
                    {'processed': 17, 'segmentation': True}], 'image.tif')
            records.return_value.order_by.return_value.first.return_value = None
            ng.demo(request)
            page.assert_called_with(request, [{'processed': 17, 'segmentation': True}], 'image.tif')
        with self.assertRaises(Http404):
            ng.demo(self.factory.get('/', {'processed': '../image'}))


    def test_routes_serve_a_complete_zarr_chunk(self):
        from django.test import Client
        import re
        from numcodecs import Zlib
        self.prepare()
        client = Client()
        page = client.get('/neuroglancer/demo/', {'id': 'tumor.zarr'})
        self.assertEqual(page.status_code, 200)
        status_url = json.loads(re.search(
            r'<script id="status-url" type="application/json">(.*?)</script>',
            page.content.decode()).group(1))
        response = client.get(status_url)
        self.assertEqual(response.status_code, 200)
        state = json.loads(unquote(urlsplit(response.json()['url']).fragment[1:]))
        base = urlsplit(state['layers'][0]['source']['url'].split('|')[0]).path
        response = client.get(base + '0.0.0')
        self.assertEqual(response.status_code, 200)
        block = np.frombuffer(Zlib().decode(b''.join(response.streaming_content)),
                              dtype=np.uint16).reshape(64, 64, 64)
        response.close()
        np.testing.assert_array_equal(block[:5, :6, :7], self.values)

    def test_failed_conversion_never_publishes_partial_preview(self):
        with patch('biomedisa.features.biomedisa_helper.load_data', return_value=(None, None)):
            path = self.root / 'invalid.tif'
            path.write_bytes(b'invalid')
            with self.assertRaises(ValueError):
                prepare_volume(path, ng.cache_root())
        self.assertFalse((ng.cache_root() / cache_key(path)).exists())
        self.assertEqual(list(ng.cache_root().iterdir()), [])
