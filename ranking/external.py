"""两种外部排序存储。

做法 A —— :class:`PositionKeyStore`
    比较键直接带原位置：``(group, score 序, seq)``。内存缓冲装满 M 条就溢写成
    一个有序段，取数时对所有段做一次 k 路堆归并。同分记录的先后在比较键里
    已经由 ``seq`` 决定，归并不需要任何额外处理。

做法 B —— :class:`RepairStore`
    第一遍只按 ``(group, score 序)`` 外部排序（比较键不含 seq）；第二遍流式
    扫描归并结果，把每个同分区间（同 group 且同 score）按原位置 seq 重排后
    物化成最终有序文件。装得下内存的区间直接内存排序；装不下的区间按 M 条
    切块溢写、再做一次外部归并，因此单个同分区间也允许大过内存、横跨多个
    溢写文件。
"""

import os

from .records import SEQ, encode_record
from .spill import CountedIO, ExternalMerger, RunReader, RunWriter


def _score_token(desc):
    if desc:
        return lambda r: -r.score
    return lambda r: r.score


class _BaseStore:
    def __init__(self, memory_limit, spill_dir, stats=None, desc=True):
        if memory_limit < 1:
            raise ValueError("memory_limit 必须 >= 1")
        self.memory_limit = memory_limit
        self.spill = spill_dir
        self.stats = stats
        self.desc = desc
        self._buf = []
        self._run_paths = []
        self._run_seq = 0
        self._total_records = 0
        self._closed = False
        self._owned_files = []

    @property
    def sort_key(self):  # pragma: no cover - 由子类覆盖
        raise NotImplementedError

    @property
    def spill_phase(self):  # pragma: no cover - 由子类覆盖
        raise NotImplementedError

    def add(self, record):
        self._buf.append(record)
        self._total_records += 1
        if len(self._buf) >= self.memory_limit:
            self._flush_buffer()

    def add_all(self, records):
        for record in records:
            self.add(record)

    def _flush_buffer(self):
        if not self._buf:
            return
        self._run_seq += 1
        path = self.spill.new_file(f"{self._run_prefix}_run_{self._run_seq:05d}.bin")
        with RunWriter(path, self.stats, self.spill_phase, self.sort_key) as writer:
            writer.write_all(self._buf)
        self._run_paths.append(path)
        self._owned_files.append(path)
        self._buf = []

    def finalize(self):
        self._flush_buffer()

    def scan(self, read_phase="scan/read"):  # pragma: no cover - 由子类覆盖
        raise NotImplementedError

    def close(self):
        if self._closed:
            return
        self._closed = True
        for path in self._owned_files:
            try:
                os.remove(path)
            except FileNotFoundError:
                pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


class PositionKeyStore(_BaseStore):
    """做法 A：比较键带原位置的单次外部排序。"""

    _run_prefix = "poskey"

    def __init__(self, memory_limit, spill_dir, stats=None, desc=True):
        super().__init__(memory_limit, spill_dir, stats, desc)
        score_of = _score_token(desc)
        self._key = lambda r: (r.group, score_of(r), r.seq)

    @property
    def sort_key(self):
        return self._key

    @property
    def spill_phase(self):
        return "position_key/spill"

    def scan(self, read_phase="position_key/scan/read"):
        self.finalize()
        if not self._run_paths:
            return iter(())
        return iter(ExternalMerger(self._run_paths, self._key, self.stats, read_phase))


class RepairStore(_BaseStore):
    """做法 B：先按分数外部排序，再把同分区间并入原顺序。"""

    _run_prefix = "repair_p1"

    def __init__(self, memory_limit, spill_dir, stats=None, desc=True):
        super().__init__(memory_limit, spill_dir, stats, desc)
        score_of = _score_token(desc)
        # 第一遍的键故意不含 seq：同分记录在段间的先后未定义。
        self._key_phase1 = lambda r: (r.group, score_of(r))
        self._key_seq = lambda r: r.seq
        self._final_path = None
        self._tie_seq = 0

    @property
    def sort_key(self):
        return self._key_phase1

    @property
    def spill_phase(self):
        return "repair/phase1_spill"

    def _new_tie_run(self, block):
        self._tie_seq += 1
        path = self.spill.new_file(f"repair_tie_{self._tie_seq:05d}.bin")
        with RunWriter(
            path, self.stats, "repair/tie_sort/write", self._key_seq
        ) as writer:
            writer.write_all(block)
        self._owned_files.append(path)
        return path

    def _reorder(self):
        """读第一遍归并结果，逐同分区间按 seq 修复顺序。"""
        merger = ExternalMerger(
            self._run_paths,
            self._key_phase1,
            self.stats,
            "repair/phase1_sort/read",
        )
        block = []
        ext_paths = []
        current = None

        def flush_block():
            if ext_paths:
                # 大区间：各切块已按 seq 有序，再归并一次。
                yield from ExternalMerger(
                    ext_paths,
                    self._key_seq,
                    self.stats,
                    "repair/tie_sort/read",
                )
            if block:
                for rec in sorted(block, key=self._key_seq):
                    yield rec

        for rec in merger:
            key = (rec.group, rec.score)
            if key != current:
                yield from flush_block()
                block = []
                ext_paths = []
                current = key
            block.append(rec)
            if len(block) >= self.memory_limit:
                # 当前区间装不下：切块溢写，保证内存始终有界。
                ext_paths.append(self._new_tie_run(block))
                block = []
        yield from flush_block()

    def finalize(self):
        if self._final_path is not None or self._total_records == 0:
            return
        self._flush_buffer()
        if not self._run_paths:
            return
        final_path = self.spill.new_file("repair_final.bin")
        raw = open(final_path, "wb")
        io = CountedIO(raw, self.stats, "repair/final_write", "write")
        try:
            for rec in self._reorder():
                io.write(encode_record(rec))
        finally:
            io.close()
        self._final_path = final_path
        self._owned_files.append(final_path)
        # 第一遍的段已经消费完，立即删除；统计数字不受影响。
        for path in self._run_paths:
            try:
                os.remove(path)
            except FileNotFoundError:
                pass
        self._run_paths = []

    def scan(self, read_phase="repair/scan/read"):
        self.finalize()
        if self._final_path is None:
            return iter(())
        return self._scan_final(read_phase)

    def _scan_final(self, read_phase):
        # 生成器持有 reader，迭代结束（含提前 break）时在 finally 里关闭，
        # 避免文件描述符泄漏。
        reader = RunReader(self._final_path, self.stats, read_phase)
        try:
            for rec in reader:
                yield rec
        finally:
            reader.close()


def build_store(approach, memory_limit, spill_dir, stats=None, desc=True):
    """按名称构造排名存储：``position_key`` 或 ``repair``。"""
    if approach == "position_key":
        return PositionKeyStore(memory_limit, spill_dir, stats, desc)
    if approach == "repair":
        return RepairStore(memory_limit, spill_dir, stats, desc)
    raise ValueError(f"未知做法: {approach!r}，应为 'position_key' 或 'repair'")
