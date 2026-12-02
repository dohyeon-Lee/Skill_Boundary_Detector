"""Loopback report server with byte ranges for seeking into original episode MP4s."""
from __future__ import annotations

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit


class ReportHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, mounts=None, **kwargs):
        self.mounts = mounts or {}
        super().__init__(*args, **kwargs)

    def send_head(self):
        root = Path(self.directory).resolve()
        relative = unquote(urlsplit(self.path).path).lstrip('/')
        prefix, separator, remainder = relative.partition('/')
        if prefix in self.mounts:
            root = Path(self.mounts[prefix]).resolve()
            relative = remainder
        target = (root / relative).resolve()
        if not target.is_relative_to(root):
            self.send_error(403)
            return None
        if target.is_dir():
            target /= 'index.html'
        if not target.is_file():
            self.send_error(404)
            return None
        stat = target.stat()
        size, start, end, code = stat.st_size, 0, stat.st_size - 1, 200
        requested = self.headers.get('Range')
        if requested:
            match = re.fullmatch(r'bytes=(\d*)-(\d*)', requested)
            if match and any(match.groups()):
                if match[1]:
                    start = int(match[1])
                    end = min(end, int(match[2])) if match[2] else end
                else:
                    start = max(0, size - int(match[2]))
                code = 206
            if not match or not any(match.groups()) or start > end or start >= size:
                self.send_response(416)
                self.send_header('Content-Range', f'bytes */{size}')
                self.send_header('Content-Length', '0')
                self.end_headers()
                return None
        self.send_response(code)
        mime = self.guess_type(str(target))
        self.send_header('Content-Type', mime + ('; charset=utf-8' if mime.startswith('text/') else ''))
        self.send_header('Content-Length', str(max(0, end - start + 1)))
        self.send_header('Accept-Ranges', 'bytes')
        self.send_header('Last-Modified', self.date_time_string(stat.st_mtime))
        self.send_header('Cache-Control', 'private, max-age=3600' if target.suffix == '.mp4' else 'no-cache')
        if code == 206:
            self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
        self.end_headers()
        stream = target.open('rb')
        stream.seek(start)
        self.remaining = max(0, end - start + 1)
        return stream

    def copyfile(self, source, outputfile):
        try:
            while self.remaining:
                block = source.read(min(self.remaining, 256 * 1024))
                if not block:
                    break
                outputfile.write(block)
                self.remaining -= len(block)
        except (BrokenPipeError, ConnectionResetError):
            pass  # Browser changed code/seek and cancelled the previous request.


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--port', type=int, default=8777)
    parser.add_argument('--mount', action='append', default=[], metavar='NAME=REPORT_ROOT',
        help='Serve another explicitly named report without exposing the project root')
    args = parser.parse_args()
    root = args.directory.resolve(strict=True)
    mounts = {}
    for entry in args.mount:
        name, separator, path = entry.partition('=')
        if not separator or not re.fullmatch(r'[A-Za-z0-9_-]+', name) or name in mounts:
            parser.error('--mount requires a unique safe NAME=REPORT_ROOT')
        mounts[name] = Path(path).resolve(strict=True)
    server = ThreadingHTTPServer(('127.0.0.1', args.port), partial(ReportHandler, directory=str(root), mounts=mounts))
    print(f'Report: http://127.0.0.1:{args.port}/analysis/index.html (range requests enabled)', flush=True)
    server.serve_forever()
