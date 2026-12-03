"""Bounded HTTP Range ZIP/ZIP64 reader; never downloads an entire archive.

The official CALVIN archive deflates each NPZ as one member. Range selection
can skip unselected frames, but cannot skip sensors inside a selected member.
Only the central directory is cached; payloads are streamed in bounded batches.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sqlite3
import struct
import threading
import time
import zlib

import requests


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + '\n')
    tmp.replace(path)


class RemoteZip:
    def __init__(self, url, cache, workers=4, timeout=90):
        self.url, self.cache, self.timeout = url, Path(cache), timeout
        self.workers = workers
        self.local = threading.local()
        response = self.session.head(url, timeout=(15, timeout), allow_redirects=True)
        response.raise_for_status()
        self.identity = {'url': url, 'size': int(response.headers['Content-Length']),
                         'etag': response.headers.get('ETag'),
                         'last_modified': response.headers.get('Last-Modified')}
        self.cache.mkdir(parents=True, exist_ok=True)
        identity = self.cache / 'source.json'
        if identity.exists() and json.loads(identity.read_text()) != self.identity:
            raise ValueError('Archive identity changed; use a new cache directory')
        atomic_json(identity, self.identity)
        self.database = self.cache / 'index.sqlite'

    @property
    def session(self):
        if not hasattr(self.local, 'session'):
            self.local.session = requests.Session()
            # The cluster inherits a localhost proxy. Use direct connections;
            # HTTPS certificate verification remains enabled.
            self.local.session.trust_env = False
            self.local.session.headers['Accept-Encoding'] = 'identity'
        return self.local.session

    def read(self, offset, size):
        if offset < 0 or size < 0 or offset + size > self.identity['size']:
            raise ValueError('Range outside archive')
        if not size:
            return b''
        expected = f'bytes {offset}-{offset + size - 1}/{self.identity["size"]}'
        for attempt in range(4):
            try:
                headers = {'Range': f'bytes={offset}-{offset + size - 1}'}
                if self.identity['etag']:
                    headers['If-Range'] = self.identity['etag']
                with self.session.get(self.url, headers=headers, stream=True,
                                      timeout=(15, self.timeout)) as response:
                    response.raise_for_status()
                    if response.status_code != 206 or response.headers.get('Content-Range') != expected:
                        raise ValueError('Server ignored Range or changed archive; full-download fallback forbidden')
                    value = bytearray()
                    for block in response.iter_content(2**18):
                        value.extend(block)
                        if len(value) > size:
                            raise ValueError('Oversized HTTP range response')
                    if len(value) != size:
                        raise requests.ConnectionError('Truncated range')
                    return bytes(value)
            except (requests.ConnectionError, requests.Timeout):
                if attempt == 3:
                    raise
                time.sleep(min(2 ** attempt, 8))

    def directory(self):
        tail_size = min(self.identity['size'], 65557)
        tail = self.read(self.identity['size'] - tail_size, tail_size)
        pos = tail.rfind(b'PK\x05\x06')
        if pos < 0 or pos + 22 > len(tail):
            raise ValueError('Missing ZIP end record')
        _, disk, cd_disk, count_disk, count, size, offset, comment = struct.unpack_from('<4s4H2LH', tail, pos)
        if disk or cd_disk or pos + 22 + comment != len(tail):
            raise ValueError('Unsupported ZIP layout')
        if size == 0xffffffff or offset == 0xffffffff or count == 0xffff:
            signature, disk, zip64_at, disks = struct.unpack_from('<4sLQL', tail, pos - 20)
            if signature != b'PK\x06\x07' or disk or disks != 1:
                raise ValueError('Invalid ZIP64 locator')
            record = struct.unpack('<4sQ2H2L4Q', self.read(zip64_at, 56))
            if record[0] != b'PK\x06\x06' or record[4] or record[5]:
                raise ValueError('Unsupported ZIP64 record')
            count, size, offset = record[7], record[8], record[9]
        return count, size, offset

    def build_index(self):
        marker = self.cache / 'index.complete.json'
        if marker.exists() and self.database.exists():
            return
        count, size, offset = self.directory()
        chunks = [(n, start, min(8 * 2**20, size - start))
                  for n, start in enumerate(range(0, size, 8 * 2**20))]

        def fetch(item):
            n, start, length = item
            path = self.cache / f'central-{n:04d}.bin'
            if path.exists() and path.stat().st_size == length:
                return path
            value = self.read(offset + start, length)
            tmp = path.with_suffix('.partial')
            tmp.write_bytes(value)
            tmp.replace(path)
            print(f'ZIP index {n + 1}/{len(chunks)} downloaded', flush=True)
            return path

        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            paths = list(pool.map(fetch, chunks))
        # Build a disk index instead of allocating ~2 million ZipInfo objects.
        tmp_db = self.database.with_suffix('.building.sqlite')
        if tmp_db.exists():
            tmp_db.unlink()
        db = sqlite3.connect(tmp_db)
        db.execute('CREATE TABLE members(name TEXT PRIMARY KEY, offset INTEGER, compressed INTEGER, size INTEGER, crc INTEGER, method INTEGER)')
        pending, buffer, parsed = [], b'', 0
        for path in paths:
            buffer += path.read_bytes()
            cursor = 0
            while cursor + 46 <= len(buffer):
                h = struct.unpack_from('<4s6H3L5H2L', buffer, cursor)
                if h[0] != b'PK\x01\x02':
                    raise ValueError('Invalid ZIP central directory')
                name_len, extra_len, comment_len = h[10:13]
                length = 46 + name_len + extra_len + comment_len
                if cursor + length > len(buffer):
                    break
                name = buffer[cursor + 46:cursor + 46 + name_len].decode('utf-8' if h[3] & 0x800 else 'cp437')
                extra = buffer[cursor + 46 + name_len:cursor + 46 + name_len + extra_len]
                usize, csize, at = h[9], h[8], h[16]
                p = 0
                while p + 4 <= len(extra):
                    tag, n = struct.unpack_from('<HH', extra, p)
                    value = extra[p + 4:p + 4 + n]
                    if tag == 1:
                        q = 0
                        fields = [usize, csize, at]
                        for i, field in enumerate(fields):
                            if field == 0xffffffff:
                                fields[i] = struct.unpack_from('<Q', value, q)[0]
                                q += 8
                        usize, csize, at = fields
                    p += 4 + n
                if h[3] & 1 or h[4] not in (0, 8):
                    raise ValueError('Encrypted/unsupported ZIP compression')
                pending.append((name, at, csize, usize, h[7], h[4]))
                parsed += 1
                cursor += length
                if len(pending) >= 10000:
                    db.executemany('INSERT INTO members VALUES(?,?,?,?,?,?)', pending)
                    pending.clear()
            buffer = buffer[cursor:]
        if buffer or parsed != count:
            raise ValueError(f'ZIP directory count mismatch: {parsed} != {count}')
        db.executemany('INSERT INTO members VALUES(?,?,?,?,?,?)', pending)
        db.commit()
        db.close()
        tmp_db.replace(self.database)
        atomic_json(marker, {'members': count, 'central_bytes': size, 'source': self.identity})

    def member(self, name):
        with sqlite3.connect(self.database) as db:
            row = db.execute('SELECT name,offset,compressed,size,crc,method FROM members WHERE name=?', (name,)).fetchone()
        if row is None:
            raise KeyError(name)
        return dict(zip(('name', 'offset', 'compressed', 'size', 'crc', 'method'), row))

    @staticmethod
    def unpack(member, payload):
        if len(payload) < 30:
            raise ValueError('Truncated ZIP member')
        h = struct.unpack_from('<4s5H3L2H', payload)
        if h[0] != b'PK\x03\x04' or h[3] != member['method']:
            raise ValueError('Local ZIP header mismatch')
        start = 30 + h[-2] + h[-1]
        name = payload[30:30 + h[-2]].decode('utf-8' if h[2] & 0x800 else 'cp437')
        if name != member['name']:
            raise ValueError('ZIP member name mismatch')
        raw = payload[start:start + member['compressed']]
        if len(raw) != member['compressed']:
            raise ValueError('Truncated ZIP payload')
        data = zlib.decompress(raw, -15) if member['method'] == 8 else raw
        if len(data) != member['size'] or zlib.crc32(data) & 0xffffffff != member['crc']:
            raise ValueError('ZIP CRC/length mismatch')
        return data

    def extract(self, name):
        member = self.member(name)
        header = self.read(member['offset'], 30)
        h = struct.unpack('<4s5H3L2H', header)
        n = 30 + h[-2] + h[-1] + member['compressed']
        return self.unpack(member, self.read(member['offset'], n))

    @staticmethod
    def npz_prefix(data, wanted):
        """Read complete local NPY members, checking their individual CRCs.

        numpy.savez uses local ZIP64 sizes even for small arrays. The official
        archive puts actions/state/RGB before depth/tactile, so those trailing
        fields need not be transferred or inflated at all.
        """
        found, cursor = {}, 0
        while cursor + 30 <= len(data):
            h = struct.unpack_from('<4s5H3L2H', data, cursor)
            if h[0] != b'PK\x03\x04':
                break
            if h[2] & (1 | 8) or h[3] not in (0, 8):
                raise ValueError('Unsupported inner NPZ ZIP flags/compression')
            start = cursor + 30 + h[-2] + h[-1]
            if start > len(data):
                break
            name = data[cursor + 30:cursor + 30 + h[-2]].decode('utf-8')
            csize, usize = h[7], h[8]
            extra = data[cursor + 30 + h[-2]:start]
            p = 0
            while p + 4 <= len(extra):
                tag, size = struct.unpack_from('<HH', extra, p)
                if tag == 1:
                    q = p + 4
                    if usize == 0xffffffff:
                        usize = struct.unpack_from('<Q', extra, q)[0]; q += 8
                    if csize == 0xffffffff:
                        csize = struct.unpack_from('<Q', extra, q)[0]
                p += 4 + size
            if start + csize > len(data):
                break
            if name.removesuffix('.npy') in wanted:
                raw = data[start:start + csize]
                value = zlib.decompress(raw, -15) if h[3] == 8 else raw
                if len(value) != usize or zlib.crc32(value) & 0xffffffff != h[6]:
                    raise ValueError(f'Inner NPY CRC mismatch: {name}')
                found[name.removesuffix('.npy')] = value
                if set(found) == set(wanted):
                    return found
            cursor = start + csize
        return None

    def extract_arrays(self, member, fields):
        """Fetch only the compressed prefix necessary for the selected fields.

        Each returned NPY is CRC-checked. Full outer-member CRC is deliberately
        unavailable when the depth/tactile suffix is not transferred.
        """
        # The header plus filename and extras fit in this bounded first read
        # for official CALVIN entries. Handle longer headers explicitly.
        lead_size = min(64 * 1024, member['compressed'] + 30, self.identity['size'] - member['offset'])
        lead = self.read(member['offset'], lead_size)
        h = struct.unpack_from('<4s5H3L2H', lead)
        start = 30 + h[-2] + h[-1]
        if h[0] != b'PK\x03\x04' or h[3] != member['method']:
            raise ValueError('ZIP local header mismatch')
        if start > len(lead):
            lead = self.read(member['offset'], start)
        if lead[30:30 + h[-2]].decode('utf-8') != member['name']:
            raise ValueError('Unexpected local member name')
        decoder = zlib.decompressobj(-15) if member['method'] == 8 else None
        first = lead[start:start + member['compressed']]
        decoded = decoder.decompress(first) if decoder else first
        position = len(first)
        transferred = len(lead)
        if values := self.npz_prefix(decoded, fields):
            return values, transferred
        while position < member['compressed']:
            length = min(64 * 1024, member['compressed'] - position)
            chunk = self.read(member['offset'] + start + position, length)
            position += length
            transferred += length
            decoded += decoder.decompress(chunk) if decoder else chunk
            if len(decoded) > member['size']:
                raise ValueError('Inflated NPZ exceeds declared size')
            if values := self.npz_prefix(decoded, fields):
                return values, transferred
        raise ValueError(f'Missing required arrays in {member["name"]}: {fields}')

    def iter_payloads(self, names, batch_bytes=8 * 2**20):
        with sqlite3.connect(self.database) as db:
            members = []
            for name in names:
                row = db.execute('SELECT name,offset,compressed,size,crc,method FROM members WHERE name=?', (name,)).fetchone()
                if row is None:
                    raise KeyError(name)
                members.append(dict(zip(('name', 'offset', 'compressed', 'size', 'crc', 'method'), row)))
        # Original archive member order need not equal timestep order. Fetch
        # adjacent payloads together, then caller restores chronological order.
        members.sort(key=lambda m: m['offset'])
        while members:
            group = [members.pop(0)]
            start = group[0]['offset']
            end = start + 30 + 65535 * 2 + group[0]['compressed']
            # Use actual local header lengths. Bound all speculative lookahead
            # by the archive size; these extra bytes never reach the decoder.
            while members and members[0]['offset'] - end <= 4096 and members[0]['offset'] - start < batch_bytes:
                m = members.pop(0)
                group.append(m)
                end = m['offset'] + 30 + 65535 * 2 + m['compressed']
            end = min(end, self.identity['size'])
            data = self.read(start, end - start)
            for member in group:
                yield member['name'], self.unpack(member, data[member['offset'] - start:])
