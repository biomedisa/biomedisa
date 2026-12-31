"""Serve a local copy of the standalone Neuroglancer frontend, not volume data.

Assets are cached from the official demo on first use. Supply --frontend-dir
for an existing standalone Neuroglancer build, and --offline to disable fetching.
"""
import argparse
import gzip
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PurePosixPath
import tempfile
from urllib.error import HTTPError, URLError
from urllib.parse import unquote, urlsplit
from urllib.request import Request, urlopen

UPSTREAM = 'https://neuroglancer-demo.appspot.com/'
ASSET_SUFFIXES = {'.html', '.js', '.css', '.wasm', '.json', '.svg', '.png',
                  '.jpg', '.ico', '.woff', '.woff2', '.ttf', '.map'}


class FrontendStore:
    def __init__(self, directory, offline=False):
        self.directory = Path(directory).resolve()
        self.offline = offline
        self.directory.mkdir(parents=True, exist_ok=True)

    def ensure(self, resource):
        # Serve frontend assets only. Never expose the project directory or data.
        path = PurePosixPath(unquote(urlsplit(resource).path).lstrip('/') or 'index.html')
        if '..' in path.parts or '\\' in str(path) or path.suffix not in ASSET_SUFFIXES:
            raise FileNotFoundError('Not a frontend asset')
        target = (self.directory / str(path)).resolve()
        if not target.is_relative_to(self.directory):
            raise FileNotFoundError('Invalid asset path')
        if target.is_file():
            return target
        if self.offline:
            raise FileNotFoundError('Frontend asset not installed')
        request = Request(UPSTREAM + str(path), headers={'Accept-Encoding': 'identity'})
        with urlopen(request, timeout=30) as response:
            content = response.read()
            if response.headers.get('Content-Encoding') == 'gzip':
                content = gzip.decompress(content)
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as temporary:
            temporary.write(content)
            temporary_path = Path(temporary.name)
        temporary_path.replace(target)
        return target


class FrontendHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, store, **kwargs):
        self.store = store
        super().__init__(*args, directory=str(store.directory), **kwargs)

    def send_head(self):
        try:
            target = self.store.ensure(self.path)
        except HTTPError as error:
            self.send_error(404 if error.code == 404 else 502, 'Frontend asset unavailable')
            return None
        except FileNotFoundError:
            self.send_error(404, 'Frontend asset not installed')
            return None
        except (URLError, TimeoutError, OSError):
            self.send_error(502, 'Cannot download Neuroglancer frontend. Check network access or provide --frontend-dir.')
            return None
        self.path = '/' + target.relative_to(self.store.directory).as_posix()
        return super().send_head()

    def end_headers(self):
        self.send_header('X-Content-Type-Options', 'nosniff')
        # WASM decoders and worker scripts are served from this same origin.
        self.send_header('Cache-Control', 'no-cache' if self.path == '/index.html' else 'public, max-age=86400')
        super().end_headers()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='localhost')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--frontend-dir', type=Path, default=Path(__file__).resolve().parent / 'client')
    parser.add_argument('--offline', action='store_true')
    args = parser.parse_args()
    store = FrontendStore(args.frontend_dir, args.offline)
    try:
        store.ensure('/')
    except (OSError, URLError) as error:
        parser.exit(1, f'Cannot load Neuroglancer frontend: {error}\n')
    from functools import partial
    handler = partial(FrontendHandler, store=store)
    try:
        server = ThreadingHTTPServer((args.host, args.port), handler)
    except OSError as error:
        parser.exit(1, f'Cannot start frontend server: {error}. Stop the old server or select another --port.\n')
    print(f'Neuroglancer frontend: http://{args.host}:{args.port}/', flush=True)
    print(f'Frontend cache: {store.directory}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
