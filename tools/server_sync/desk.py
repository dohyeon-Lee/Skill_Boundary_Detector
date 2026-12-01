#!/usr/bin/env python3
"""One loopback UI for transfers, Hugging Face and Slurm monitoring."""
from __future__ import annotations

import argparse
import errno
import json
import html
import mimetypes
import os
import secrets
import shutil
import signal
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.parse import urlsplit, unquote, quote, parse_qs
from urllib.request import Request, urlopen

from hf_server import HFBackend, HFHandler, HFTransfers, SYNC
from server import Backend, Handler, HERE, REPO, Transfers, configured_endpoints
from storage import storage_snapshot

# Package imports keep the two independent server.py modules from colliding.
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from tools.slurm_monitor.server import Handler as SlurmHandler
from tools.slurm_monitor.monitor import Monitor
from tools.runpod.desk import Monitor as RunPodMonitor
from tools.remote.desk import Monitor as YonseiMonitor
import re


class DeskHandler(HFHandler):
    def _reply(self, status, body, content_type="application/json; charset=utf-8"):
        if content_type.startswith("text/html") and isinstance(body, bytes):
            html = body.decode("utf-8")
            hf = getattr(self, "_hf_request", False)
            slurm = getattr(self, "_slurm_request", False)
            runpod = getattr(self, "_runpod_request", False)
            yonsei = getattr(self, "_yonsei_request", False)
            if hf:
                html = html.replace('src="/app.js"', 'src="/hf/app.js"')
                html = html.replace('href="/hf.css"', 'href="/hf/hf.css"')
            if slurm:
                html = html.replace('src="/app.js"', 'src="/slurm/app.js"')
                html = html.replace('href="/style.css"', 'href="/slurm/style.css"')
                html = html.replace('<body>', '<body class="slurm-desk">')
            tabs = '<nav class="desk-tabs" aria-label="관리 기능">'
            for path, label, selected in (("/", "서버 간 전송", not hf and not slurm and not runpod and not yonsei),
                    ("/hf/", "Hugging Face", hf), ("/slurm/", "Slurm Desk", slurm),
                    ("/runpod/", "RunPod Desk", runpod), ("/yonsei/", "Yonsei Desk", yonsei)):
                current = ' aria-current="page"' if selected else ""
                tabs += f'<a href="{path}"{current}>{label}</a>'
            tabs += '</nav>'
            storage = ('<section class="storage-panel" aria-label="실행 서버 디스크 용량">'
                       '<div class="storage-heading"><strong id="storage-host">서버 용량</strong>'
                       '<button type="button" id="storage-refresh" class="button quiet">새로고침</button></div>'
                       '<div id="storage-volumes" class="storage-volumes" aria-live="polite">용량 확인 중…</div></section>')
            html = html.replace('</head>', '<link rel="stylesheet" href="/desk.css">'
                                '<script src="/storage.js" defer></script></head>')
            body = html.replace('</header>', '</header>' + tabs + storage, 1).encode("utf-8")
        if isinstance(body, dict) and not getattr(self, "_hf_request", False) and "endpoints" in body and "token" in body:
            body = {**body, "ui": "unified", "hf_url": "/hf/", "slurm_url": "/slurm/", "runpod_url": "/runpod/", "yonsei_url": "/yonsei/"}
        super()._reply(status, body, content_type)

    def _hf(self, method):
        original_server, original_path = self.server, self.path
        self._hf_request = True
        try:
            if original_server.reuse_desk_port and urlsplit(original_path).path.startswith("/hf/api/"):
                return self._proxy_hf(method)
            self.server = original_server.hf_service()
            self.path = original_path[3:] or "/"
            getattr(HFHandler, method)(self)
        finally:
            self.server, self.path = original_server, original_path
            self._hf_request = False

    def _proxy_hf(self, method):
        base = f"http://127.0.0.1:{self.server.reuse_desk_port}"
        data, headers = None, {}
        if method == "do_POST":
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 65536:
                raise ValueError("요청 크기가 올바르지 않습니다.")
            data = self.rfile.read(length)
            with urlopen(base + "/hf/api/config", timeout=10) as response:
                headers["X-Sync-Token"] = json.load(response)["token"]
            headers["Content-Type"] = "application/json"
        try:
            response = urlopen(Request(base + self.path, data=data, headers=headers,
                method="POST" if method == "do_POST" else "GET"), timeout=45)
        except HTTPError as error:
            response = error
        with response:
            payload = json.load(response)
            if method == "do_GET" and urlsplit(self.path).path == "/hf/api/config":
                payload["token"] = self.server.token
            self._reply(response.code, payload)

    def guard(self, mutation=False):
        return SlurmHandler.guard(self, mutation)

    def reply(self, code, value, content_type="application/json; charset=utf-8"):
        return self._reply(code, value, content_type)

    def _slurm(self, method):
        original_server, original_path = self.server, self.path
        self._slurm_request = True
        try:
            self.path = original_path[len("/slurm"):] or "/"
            if original_server.reuse_slurm_port and urlsplit(self.path).path.startswith("/api/"):
                return self._proxy_slurm(method)
            self.server = original_server.slurm_service()
            if self.server.monitor is None and urlsplit(self.path).path.startswith("/api/"):
                if method != "do_GET":
                    return self.reply(503, {"error": original_server.monitor_error})
                return self.reply(200, {"jobs": [], "updated_at": None, "polling": False,
                    "error": original_server.monitor_error, "token": self.server.token,
                    "config": {"user": "", "interval": 30},
                    "connection": {"configured": False, "detail": original_server.monitor_error}})
            return getattr(SlurmHandler, method)(self)
        finally:
            self.server, self.path = original_server, original_path
            self._slurm_request = False

    def _proxy_slurm(self, method):
        # Migration can expose an already running monitor without a second owner
        # of its persistent state or duplicate notification dispatchers.
        self._guard()
        base = f"http://127.0.0.1:{self.server.reuse_slurm_port}"
        if self.server.reuse_desk_port:
            base += "/slurm"
        data, headers = None, {}
        if method == "do_POST":
            self.guard(mutation=True)
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 160000:
                raise ValueError("요청 크기가 올바르지 않습니다.")
            data = self.rfile.read(length)
            with urlopen(base + "/api/state", timeout=10) as response:
                headers["X-Monitor-Token"] = json.load(response)["token"]
            headers["Content-Type"] = "application/json"
        try:
            response = urlopen(Request(base + self.path, data=data, headers=headers,
                method="POST" if method == "do_POST" else "GET"), timeout=45)
        except HTTPError as error:
            response = error
        with response:
            payload = json.load(response)
            if method == "do_GET" and urlsplit(self.path).path == "/api/state":
                payload["token"] = self.server.token
            self._reply(response.code, payload)

    def _proxy(self, method):
        """Keep an already running server's transfers alive during UI migration."""
        base = f"http://127.0.0.1:{self.server.reuse_server_port}"
        headers = {}
        data = None
        if method == "POST":
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 65536:
                raise ValueError("Request body must be 1~65536 bytes")
            data = self.rfile.read(length)
            with urlopen(base + "/api/config", timeout=10) as response:
                headers["X-Sync-Token"] = json.load(response)["token"]
            headers["Content-Type"] = "application/json"
        try:
            response = urlopen(Request(base + self.path, data=data, headers=headers, method=method), timeout=45)
        except HTTPError as error:
            response = error
        with response:
            payload = json.load(response)
            if method == "GET" and urlsplit(self.path).path == "/api/config":
                payload["token"] = self.server.token
            self._reply(response.code, payload)

    def _runpod(self, method):
        self._runpod_request = True
        try:
            path = urlsplit(self.path).path.removeprefix("/runpod") or "/"
            if method == "do_GET" and path in {"/", "/app.js", "/style.css"}:
                filename, mime = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
                                  "/style.css": ("style.css", "text/css")}[path]
                return self._reply(200, (REPO / "tools/runpod/static" / filename).read_bytes(), mime + "; charset=utf-8")
            monitor = self.server.runpod_monitor()
            if monitor is None:
                return self._reply(503, {"error": self.server.runpod_error})
            if method == "do_GET":
                if path == "/api/state":
                    return self._reply(200, {**monitor.snapshot(), "token": self.server.token})
                if path == "/api/catalog":
                    query = parse_qs(urlsplit(self.path).query)
                    return self._reply(200, monitor.catalog(query.get("cloud", ["SECURE"])[0],
                        int(query.get("count", ["1"])[0]), force=query.get("refresh") == ["1"]))
                match = re.fullmatch(r"/api/chart/([0-9a-f]{64})", path)
                if match:
                    chart = monitor.folder / "charts" / (match[1] + ".png")
                    if chart.is_file():
                        return self._reply(200, chart.read_bytes(), "image/png")
            else:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length <= 65536:
                    raise ValueError("요청 크기가 올바르지 않습니다.")
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError("JSON 객체가 필요합니다.")
                if path == "/api/refresh":
                    monitor.refresh.set()
                elif path == "/api/settings":
                    monitor.configure(body)
                elif path == "/api/stop":
                    return self._reply(200, monitor.stop_pod(body.get("pod_id"), body.get("confirm")))
                else:
                    return self._reply(404, {"error": "Not found"})
                return self._reply(200, {"ok": True})
            return self._reply(404, {"error": "Not found"})
        finally:
            self._runpod_request = False

    def _yonsei_result(self, identifier, relative):
        monitor = self.server.yonsei_monitor()
        jobs = {job['id']: job for job in monitor.snapshot().get('jobs', [])}
        collected = jobs.get(identifier, {}).get('collection', {})
        if collected.get('state') != 'COLLECTED':
            return self._reply(404, {'error': 'Result not collected'})
        root = Path(collected['path']).resolve()
        root.relative_to(REPO.resolve())
        target = (root / unquote(relative)).resolve()
        target.relative_to(root)
        if target.is_dir():
            if (target / 'index.html').is_file():
                target = target / 'index.html'
            else:
                prefix = '/yonsei/results/' + identifier + '/'
                links = []
                if target != root:
                    parent = target.parent.relative_to(root).as_posix()
                    links.append('<li><a href="' + prefix + ('' if parent == '.' else quote(parent) + '/') + '">../</a></li>')
                for child in sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name))[:1000]:
                    rel = child.relative_to(root).as_posix() + ('/' if child.is_dir() else '')
                    links.append('<li><a href="' + prefix + quote(rel) + '">' + html.escape(child.name) + ('/' if child.is_dir() else '') + '</a></li>')
                page = '<!doctype html><meta charset="utf-8"><title>Yonsei results</title><h1>' + html.escape(target.name) + '</h1><ul>' + ''.join(links) + '</ul>'
                return self._reply(200, page.encode(), 'text/html; charset=utf-8')
        if not target.is_file():
            return self._reply(404, {'error': 'Not found'})
        # Range requests let report videos seek/play without loading them into RAM.
        size = target.stat().st_size
        start, end, code = 0, size - 1, 200
        requested = self.headers.get('Range')
        if requested:
            match = re.fullmatch(r'bytes=(\d*)-(\d*)', requested)
            if not match or not any(match.groups()):
                return self._reply(416, {'error': 'Invalid range'})
            if match[1]:
                start = int(match[1])
                end = min(end, int(match[2])) if match[2] else end
            else:
                start = max(0, size - int(match[2]))
            if start > end or start >= size:
                return self._reply(416, {'error': 'Invalid range'})
            code = 206
        self.send_response(code)
        self.send_header('Content-Type', mimetypes.guess_type(target.name)[0] or 'application/octet-stream')
        self.send_header('Content-Length', str(max(0, end - start + 1)))
        self.send_header('Accept-Ranges', 'bytes')
        if code == 206:
            self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
        self.end_headers()
        with target.open('rb') as stream:
            stream.seek(start)
            left = end - start + 1
            while left > 0:
                chunk = stream.read(min(left, 256 * 1024))
                if not chunk:
                    break
                self.wfile.write(chunk)
                left -= len(chunk)

    def _yonsei(self, method):
        self._yonsei_request = True
        try:
            path = urlsplit(self.path).path.removeprefix('/yonsei') or '/'
            if method == 'do_GET' and path in {'/', '/app.js', '/style.css'}:
                filename, mime = {'/': ('index.html', 'text/html'), '/app.js': ('app.js', 'text/javascript'),
                                  '/style.css': ('style.css', 'text/css')}[path]
                return self._reply(200, (REPO / 'tools/remote/static' / filename).read_bytes(), mime + '; charset=utf-8')
            monitor = self.server.yonsei_monitor()
            if monitor is None:
                return self._reply(503, {'error': self.server.yonsei_error})
            if method == 'do_GET' and path == '/api/state':
                return self._reply(200, {**monitor.snapshot(), 'token': self.server.token})
            match = re.fullmatch(r'/results/([A-Za-z0-9_-]{1,100})/(.*)', path)
            if method == 'do_GET' and match:
                return self._yonsei_result(match[1], match[2])
            if method == 'do_POST' and path == '/api/refresh':
                monitor.refresh.set()
                return self._reply(200, {'ok': True})
            if method == 'do_POST' and path == '/api/cancel':
                length = int(self.headers.get('Content-Length', 0))
                if not 0 < length <= 4096:
                    raise ValueError('Invalid cancellation request')
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError('JSON object required')
                return self._reply(200, monitor.cancel(body.get('id')))
            return self._reply(404, {'error': 'Not found'})
        finally:
            self._yonsei_request = False

    def do_GET(self):
        try:
            self._guard()
            path = urlsplit(self.path).path
            if path == "/yonsei" or path.startswith("/yonsei/"):
                return self._yonsei("do_GET")
            if path == "/runpod" or path.startswith("/runpod/"):
                return self._runpod("do_GET")
            if path == "/slurm" or path.startswith("/slurm/"):
                return self._slurm("do_GET")
            if path == "/hf" or path.startswith("/hf/"):
                return self._hf("do_GET")
            if path in {"/desk-metrics.js", "/desk-metrics.css"}:
                asset = REPO / "tools" / path.lstrip("/").replace("desk-metrics", "desk_metrics")
                mime = "text/javascript" if path.endswith(".js") else "text/css"
                return self._reply(200, asset.read_bytes(), mime + "; charset=utf-8")
            if path == "/desk.css":
                return self._reply(200, (HERE / "static/desk.css").read_bytes(), "text/css; charset=utf-8")
            if path == "/storage.js":
                return self._reply(200, (HERE / "static/storage.js").read_bytes(), "text/javascript; charset=utf-8")
            if path == "/api/storage":
                locations = [(e.name, e.base) for e in self.server.backend.endpoints.values() if not e.host]
                locations += [("프로젝트", REPO), ("시스템", "/")]
                volume = SYNC["load_config"]().get("storage_volume")
                if volume:
                    locations.insert(0, ("데이터 볼륨", volume))
                return self._reply(200, storage_snapshot(locations))
            if self.server.reuse_server_port and path in {"/api/config", "/api/browse", "/api/jobs"}:
                return self._proxy("GET")
            return Handler.do_GET(self)
        except (ValueError, OSError) as error:
            self._error(error)

    def do_POST(self):
        try:
            self._guard()
            path = urlsplit(self.path).path
            if path.startswith("/slurm/"):
                return self._slurm("do_POST")
            self._guard(mutation=True)
            if path.startswith("/yonsei/"):
                return self._yonsei("do_POST")
            if path.startswith("/runpod/"):
                return self._runpod("do_POST")
            if path.startswith("/hf/"):
                return self._hf("do_POST")
            if self.server.reuse_server_port and path in {"/api/plan", "/api/transfers", "/api/cancel"}:
                return self._proxy("POST")
            return Handler.do_POST(self)
        except (ValueError, OSError) as error:
            self._error(error)


class DeskHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, backend, manager, mode, *, hf_factory, concurrency=2, reuse_server_port=None,
                 monitor_factory=None, reuse_slurm_port=None, runpod_factory=None, reuse_desk_port=None,
                 yonsei_factory=None):
        self.backend, self.manager, self.mode = backend, manager, mode
        self.token = secrets.token_urlsafe(32)
        self.reuse_desk_port = reuse_desk_port
        self.reuse_server_port = reuse_desk_port or reuse_server_port
        self._hf_factory, self._hf_lock, self._hf_service = hf_factory, threading.Lock(), None
        self._hf_concurrency = concurrency
        self.restored_hf_history = []
        self._monitor_factory, self._monitor, self._monitor_lock = monitor_factory, None, threading.Lock()
        self.monitor_error = "이 환경에는 Slurm 모니터가 설정되지 않았습니다. 서버 전송과 Hugging Face는 계속 사용할 수 있습니다."
        self.reuse_slurm_port = reuse_desk_port or reuse_slurm_port
        self._runpod_factory, self._runpod, self._runpod_lock = runpod_factory, None, threading.Lock()
        self.runpod_error = "RunPod 모니터가 설정되지 않았습니다."
        self._yonsei_factory, self._yonsei, self._yonsei_lock = yonsei_factory, None, threading.Lock()
        self.yonsei_error = "Yonsei 모니터가 설정되지 않았습니다."
        super().__init__(address, DeskHandler)

    def start_monitor(self):
        with self._monitor_lock:
            if self._monitor is None and self._monitor_factory is not None and not self.reuse_slurm_port:
                try:
                    monitor = self._monitor_factory()
                    try:
                        monitor.start()
                    except Exception:
                        monitor.close()
                        raise
                    self._monitor = monitor
                    self.monitor_error = ""
                except (ValueError, RuntimeError, OSError) as error:
                    self.monitor_error = str(error)

    def slurm_service(self):
        self.start_monitor()
        return SimpleNamespace(monitor=self._monitor, token=self.token)

    def runpod_monitor(self):
        with self._runpod_lock:
            if self._runpod is None and self._runpod_factory is not None:
                try:
                    self._runpod = self._runpod_factory()
                    self._runpod.start()
                    self.runpod_error = ""
                except (ValueError, OSError) as error:
                    if self._runpod is not None:
                        self._runpod.close()
                    self._runpod = None
                    self.runpod_error = str(error)
        return self._runpod

    def hf_service(self):
        with self._hf_lock:
            if self._hf_service is None:
                backend = self._hf_factory()
                self._hf_service = SimpleNamespace(backend=backend, token=self.token,
                    manager=HFTransfers(backend, self._hf_concurrency), mode=self.mode)
                self._hf_service.manager.restore_history(self.restored_hf_history)
            return self._hf_service

    def yonsei_monitor(self):
        with self._yonsei_lock:
            if self._yonsei is None and self._yonsei_factory is not None:
                try:
                    self._yonsei = self._yonsei_factory()
                    self._yonsei.start()
                    self.yonsei_error = ''
                except (ValueError, OSError) as error:
                    self._yonsei = None
                    self.yonsei_error = str(error)
        return self._yonsei

    def close_managers(self):
        if self._yonsei is not None:
            self._yonsei.close()
        if self._runpod is not None:
            self._runpod.close()
        if self._monitor is not None:
            self._monitor.close()
        if self.manager is not None:
            self.manager.close()
        if self._hf_service is not None:
            self._hf_service.manager.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=int(os.environ.get("SYNC_UI_PORT", "8765")))
    parser.add_argument("--concurrency", type=int, choices=range(1, 5), default=int(os.environ.get("SYNC_UI_CONCURRENCY", "2")))
    parser.add_argument("--server", default=None, help="HF server profile override")
    parser.add_argument("--repo", default=None)
    parser.add_argument("--checkpoint-repo", default=None)
    parser.add_argument("--reuse-server-port", type=int, help="Reuse an existing loopback transfer service without interrupting its jobs")
    parser.add_argument("--slurm-state-dir", "--state-dir", type=Path, default=REPO / ".slurm_monitor")
    parser.add_argument("--reuse-slurm-port", type=int, help="Reuse an already running Slurm Desk during migration")
    parser.add_argument("--reuse-desk-port", type=int, help="기존 통합 Desk의 전송·HF·Slurm을 유지하며 새 화면 열기")
    parser.add_argument("--runpod-state-dir", type=Path, default=REPO / ".cache/runpod_desk")
    parser.add_argument("--thread-id", help="Slurm 알림을 받을 Codex 세션 UUID")
    parser.add_argument("--codex-home")
    parser.add_argument("--codex-command")
    parser.add_argument("--interval", type=int, help="Slurm 확인 주기 (10~3600초)")
    parser.add_argument("--restore-transfer-history", type=Path, help="Restore ended transfers from a migration snapshot; never starts transfers")
    args = parser.parse_args()
    streams = int(os.environ.get("SYNC_JOBS", "8"))
    if not 1 <= args.port <= 65535 or not 1 <= streams <= 32 or not 1 <= args.concurrency <= 4:
        parser.error("port=1~65535, streams=1~32, concurrency=1~4 required")
    if args.reuse_server_port is not None and (not 1 <= args.reuse_server_port <= 65535 or args.reuse_server_port == args.port):
        parser.error("--reuse-server-port must select a different valid loopback port")
    if args.reuse_slurm_port is not None and (not 1 <= args.reuse_slurm_port <= 65535 or args.reuse_slurm_port == args.port):
        parser.error("--reuse-slurm-port must select a different valid loopback port")
    if args.reuse_desk_port is not None and (not 1 <= args.reuse_desk_port <= 65535 or args.reuse_desk_port == args.port):
        parser.error("--reuse-desk-port must select a different valid loopback port")
    if args.interval is not None and not 10 <= args.interval <= 3600:
        parser.error("interval=10~3600초")
    mode, endpoints = configured_endpoints()
    backend = Backend(endpoints, streams)
    manager = None if args.reuse_server_port or args.reuse_desk_port else Transfers(backend, args.concurrency)
    def factory():
        return HFBackend(SYNC["load_config"](args.server), server=args.server,
                         repo=args.repo, checkpoint_repo=args.checkpoint_repo)
    def monitor_factory():
        if not shutil.which("squeue") or not shutil.which("sacct"):
            raise ValueError("이 서버에는 Slurm이 없습니다. 서버 전송과 Hugging Face 탭을 사용하세요.")
        defaults = {key: value for key in ("thread_id", "codex_home", "codex_command", "interval")
                    if (value := getattr(args, key)) is not None}
        return Monitor(args.slurm_state_dir, REPO, defaults=defaults)
    try:
        server = DeskHTTPServer(("127.0.0.1", args.port), backend, manager, mode,
            hf_factory=factory, concurrency=args.concurrency, reuse_server_port=args.reuse_server_port,
            monitor_factory=monitor_factory, reuse_slurm_port=args.reuse_slurm_port,
            runpod_factory=lambda: RunPodMonitor(REPO, args.runpod_state_dir), reuse_desk_port=args.reuse_desk_port,
            yonsei_factory=lambda: YonseiMonitor(REPO))
    except OSError as error:
        if manager is not None:
            manager.close()
        if error.errno == errno.EADDRINUSE:
            parser.exit(2, f"포트 {args.port}가 사용 중입니다. 실행 중인 UI를 열거나 --port로 다른 포트를 지정하세요.\n")
        raise
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    if args.restore_transfer_history:
        history = json.loads(args.restore_transfer_history.read_text())
        if manager is not None:
            manager.restore_history(history.get("server", []))
        server.restored_hf_history = history.get("hf", [])
    server.start_monitor()
    server.runpod_monitor()
    server.yonsei_monitor()
    print(f"SBD Desk · 서버 전송 + Hugging Face + Slurm + RunPod · {mode}", flush=True)
    print(f"서버 전송: http://127.0.0.1:{args.port}/", flush=True)
    print(f"Hugging Face: http://127.0.0.1:{args.port}/hf/", flush=True)
    print(f"Slurm Desk: http://127.0.0.1:{args.port}/slurm/", flush=True)
    print(f"RunPod Desk: http://127.0.0.1:{args.port}/runpod/", flush=True)
    print(f"Yonsei Desk: http://127.0.0.1:{args.port}/yonsei/", flush=True)
    if args.reuse_server_port:
        print(f"기존 전송 서비스 {args.reuse_server_port}의 작업을 유지합니다.", flush=True)
    print("VSCode Ports에서 위 포트 하나를 전달하세요. Ctrl+C: 이 UI의 실행/대기 작업도 취소됩니다.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        server.close_managers()


if __name__ == "__main__":
    main()
