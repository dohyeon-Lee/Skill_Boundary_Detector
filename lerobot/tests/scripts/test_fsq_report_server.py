"""Serving a tiny range must not transfer a complete episode video."""
from functools import partial
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path
import runpy
import threading

SRC = Path(__file__).resolve().parents[2] / 'skillVLA/droid/configs/train_skills/FSQ/eval/src'
HANDLER = runpy.run_path(str(SRC / 'serve_report.py'))['ReportHandler']


def test_range_head_suffix_and_source_confinement(tmp_path):
    data = bytes(range(256)) * 4096
    (tmp_path / 'episode.mp4').write_bytes(data)
    (tmp_path / 'index.html').write_text('<h1>분석</h1>')
    outside = tmp_path.parent / 'outside-report.txt'
    outside.write_text('private')
    (tmp_path / 'escape').symlink_to(outside)
    mounted = tmp_path.parent / 'other-report'
    mounted.mkdir()
    (mounted / 'index.html').write_text('LIBERO atlas')
    (mounted / 'escape').symlink_to(outside)
    server = ThreadingHTTPServer(('127.0.0.1', 0), partial(HANDLER, directory=str(tmp_path), mounts={'libero': mounted}))
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    def request(path, *, method='GET', headers=None):
        conn = HTTPConnection('127.0.0.1', server.server_port, timeout=5)
        try:
            conn.request(method, path, headers=headers or {})
            response = conn.getresponse()
            return response.status, dict(response.getheaders()), response.read()
        finally:
            conn.close()
    try:
        code, head, body = request('/episode.mp4', headers={'Range': 'bytes=12345-13368'})
        assert code == 206 and body == data[12345:13369]
        assert head['Content-Length'] == '1024' and head['Accept-Ranges'] == 'bytes'
        assert head['Content-Range'] == f'bytes 12345-13368/{len(data)}'
        assert request('/episode.mp4', headers={'Range': 'bytes=-32'})[2] == data[-32:]
        assert request('/episode.mp4', headers={'Range': 'bytes=1048576-'})[0] == 416
        assert request('/episode.mp4', headers={'Range': 'bytes=9-2'})[0] == 416
        assert request('/episode.mp4', headers={'Range': 'bytes=0-9,20-29'})[0] == 416
        assert request('/episode.mp4', method='HEAD')[2] == b''
        assert request('/escape')[0] == 403
        assert request('/libero/')[2] == b'LIBERO atlas'
        assert request('/libero/../outside-report.txt')[0] == 403
        assert request('/libero/escape')[0] == 403
        code, head, body = request('/index.html?refresh=1')
        assert code == 200 and '분석' in body.decode() and head['Cache-Control'] == 'no-cache'
    finally:
        server.shutdown(); server.server_close(); worker.join()
