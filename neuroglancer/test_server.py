"""Tests for the frontend cache; no running server or Internet required."""
import gzip
import importlib.util
from io import BytesIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('biomedisa_frontend_server', Path(__file__).with_name('server.py'))
server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server)


class FrontendStoreTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.store = server.FrontendStore(self.root)

    def test_root_downloads_and_caches_real_entrypoint(self):
        response = BytesIO(b'<html><script src="main.js"></script></html>')
        response.headers = {}
        with patch.object(server, 'urlopen', return_value=response) as fetch:
            target = self.store.ensure('/')
            self.assertEqual(target, self.root / 'index.html')
            self.assertIn(b'main.js', target.read_bytes())
            self.assertEqual(fetch.call_args.args[0].full_url, server.UPSTREAM + 'index.html')
            self.store.ensure('/')
            fetch.assert_called_once()

    def test_gzip_response_and_query_string(self):
        response = BytesIO(gzip.compress(b'console.log("viewer");'))
        response.headers = {'Content-Encoding': 'gzip'}
        with patch.object(server, 'urlopen', return_value=response):
            self.assertEqual(self.store.ensure('/main.js?v=1').read_bytes(), b'console.log("viewer");')

    def test_offline_store_requires_installed_assets(self):
        store = server.FrontendStore(self.root, offline=True)
        with self.assertRaises(FileNotFoundError):
            store.ensure('/')
        (self.root / 'index.html').write_text('viewer')
        with patch.object(server, 'urlopen') as fetch:
            self.assertEqual(store.ensure('/').read_text(), 'viewer')
            fetch.assert_not_called()

    def test_project_files_traversal_and_symlinks_are_not_served(self):
        for resource in ('/server.py', '/../config.json', '/%2e%2e/config.json', '/media/tumor.zarr/0.0.0', '/..\\config.json'):
            with self.subTest(resource=resource), self.assertRaises(FileNotFoundError):
                self.store.ensure(resource)
        outside = self.root.parent / 'biomedisa-outside-frontend.json'
        (self.root / 'config.json').symlink_to(outside)
        with self.assertRaises(FileNotFoundError):
            self.store.ensure('/config.json')


if __name__ == '__main__':
    unittest.main()
