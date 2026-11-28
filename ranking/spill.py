"""溢写文件、磁盘 I/O 计量与 k 路归并。

所有落盘读写都经过 :class:`CountedIO`，由 :class:`IOStats` 按阶段累计
字节数、记录数和 open/close 次数，这样两种排名做法的磁盘读写量可以直接对比。
"""

import heapq
import os
import tempfile

from .records import HEADER_SIZE, Record, decode_header, encode_record, record_size


class IOStats:
    """按命名阶段累计磁盘 I/O。

    每个阶段记录：写字节、读字节、写记录数、读记录数、open 次数。
    阶段可以嵌套命名（如 ``repair/tie_sort/read``），快照以扁平字典返回。
    """

    def __init__(self):
        self._phases = {}

    def phase(self, name):
        stats = self._phases.get(name)
        if stats is None:
            stats = {
                "write_bytes": 0,
                "read_bytes": 0,
                "write_records": 0,
                "read_records": 0,
                "opens": 0,
            }
            self._phases[name] = stats
        return stats

    def account_write(self, name, nbytes, nrecords=0):
        phase = self.phase(name)
        phase["write_bytes"] += nbytes
        phase["write_records"] += nrecords

    def account_read(self, name, nbytes, nrecords=0):
        phase = self.phase(name)
        phase["read_bytes"] += nbytes
        phase["read_records"] += nrecords
    def account_open(self, name):
        self.phase(name)["opens"] += 1

    def snapshot(self):
        out = {}
        for name, phase in self._phases.items():
            out[name] = dict(phase)
        return out

    def totals(self):
        return {
            "write_bytes": sum(p["write_bytes"] for p in self._phases.values()),
            "read_bytes": sum(p["read_bytes"] for p in self._phases.values()),
            "write_records": sum(p["write_records"] for p in self._phases.values()),
            "read_records": sum(p["read_records"] for p in self._phases.values()),
            "opens": sum(p["opens"] for p in self._phases.values()),
        }


class CountedIO:
    """二进制文件对象包装器，把真实读写量记进 ``stats`` 的某个阶段。"""

    def __init__(self, fileobj, stats, phase_name, direction):
        self._f = fileobj
        self._stats = stats
        self._phase = phase_name
        self._direction = direction
        self._stats.account_open(phase_name)

    def write(self, data):
        # 所有调用点都是「一条记录一次 write」，字节与记录数一起计入。
        n = self._f.write(data)
        self._stats.account_write(self._phase, n, 1)
        return n

    def read(self, size=-1):
        data = self._f.read(size)
        self._stats.account_read(self._phase, len(data))
        return data

    def count_read(self, nrecords):
        self._stats.account_read(self._phase, 0, nrecords)

    def close(self):
        self._f.close()

    @property
    def name(self):
        return getattr(self._f, "name", None)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


class SpillDir:
    """管理溢写文件的临时目录，with 退出时整体清理。"""

    def __init__(self, root=None, prefix="rank_spill_"):
        self._dir = tempfile.mkdtemp(prefix=prefix, dir=root)
        self._files = []

    @property
    def path(self):
        return self._dir

    def new_file(self, name):
        path = os.path.join(self._dir, name)
        self._files.append(path)
        return path

    def cleanup(self):
        for path in list(self._files):
            try:
                os.remove(path)
            except FileNotFoundError:
                pass
        try:
            os.rmdir(self._dir)
        except OSError:
            pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.cleanup()
        return False


class RunWriter:
    """把内存中的记录排序后写成一个溢写段（run）。"""

    def __init__(self, path, stats, phase, key):
        self._raw = open(path, "wb")
        self._io = CountedIO(self._raw, stats, phase, "write")
        self._key = key

    def write_all(self, records):
        ordered = sorted(records, key=self._key)
        nbytes = 0
        for rec in ordered:
            data = encode_record(rec)
            self._io.write(data)  # write() 已同时计入字节和 1 条记录
            nbytes += len(data)
        return nbytes, len(ordered)

    def close(self):
        self._io.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


class RunReader:
    """流式读一个溢写段，每次只在内存里保留一条记录。"""

    def __init__(self, path, stats, phase):
        self._raw = open(path, "rb")
        self._io = CountedIO(self._raw, stats, phase, "read")

    def __iter__(self):
        return self

    def __next__(self):
        header = _read_exact(self._io, HEADER_SIZE)
        if header is None:
            raise StopIteration
        group, score, seq, plen = decode_header(header)
        payload = _read_exact(self._io, plen) if plen else b""
        self._io.count_read(1)
        return Record(group, score, seq, payload)

    def close(self):
        self._io.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


def _read_exact(io, size):
    """读满 size 字节；遇 EOF 返回 None，读到半截记录则报错。"""
    if size == 0:
        return b""
    chunks = []
    remaining = size
    while remaining:
        chunk = io.read(remaining)
        if not chunk:
            if not chunks:
                return None
            raise EOFError("溢写记录被截断")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


class ExternalMerger:
    """对多个已排序的溢写段做 k 路堆归并。

    堆里每个段只放一条记录，所以归并阶段内存 O(段数)，与总数据量无关；
    同分区间天然可以横跨任意多个溢写段。
    """

    def __init__(self, run_paths, key, stats, read_phase):
        self._paths = run_paths
        self._key = key
        self._stats = stats
        self._read_phase = read_phase

    def __iter__(self):
        readers = [RunReader(path, self._stats, self._read_phase) for path in self._paths]
        heap = []
        try:
            for idx, reader in enumerate(readers):
                try:
                    rec = next(reader)
                except StopIteration:
                    reader.close()
                    continue
                heapq.heappush(heap, (self._key(rec), idx, rec))
            while heap:
                _, idx, rec = heapq.heappop(heap)
                yield rec
                try:
                    nxt = next(readers[idx])
                except StopIteration:
                    readers[idx].close()
                else:
                    heapq.heappush(heap, (self._key(nxt), idx, nxt))
        finally:
            for reader in readers:
                reader.close()


def total_records_bytes(records):
    """统计一批记录落盘后的总字节数（测试与基准用）。"""
    return sum(record_size(rec) for rec in records)
