"""排名算子的单元测试。

覆盖：名次语义、同分输入次序、分组大于内存、同分区间横跨两个溢写文件、
翻页后重读同一页、两种外部做法与内存充足参考实现逐行核对、I/O 计量。
"""

import os
import random
import unittest

from ranking.external import PositionKeyStore, RepairStore, build_store
from ranking.ranking import (
    DENSE_RANK,
    POSITION,
    RANK,
    paginate,
    rank_stream,
    read_page,
    reference_ranking,
)
from ranking.records import Record
from ranking.spill import IOStats, SpillDir


def make_records(spec, payload_size=4):
    """按 [(group, score), ...] 造记录，seq 即输入位置，从 0 递增。"""
    return [
        Record(group=g, score=s, seq=seq, payload=bytes([seq % 256]) * payload_size)
        for seq, (g, s) in enumerate(spec)
    ]


def collect(store):
    return list(rank_stream(store))


def fresh_run(approach, records, memory_limit, desc=True):
    stats = IOStats()
    spill = SpillDir()
    store = build_store(approach, memory_limit, spill, stats, desc)
    store.add_all(records)
    return store, stats, spill


class RankSemanticsTest(unittest.TestCase):
    def test_full_and_dense_rank_hand_computed(self):
        # 分数降序：100, 100, 90, 90, 90, 80
        spec = [(7, 100), (7, 90), (7, 100), (7, 80), (7, 90), (7, 90)]
        records = make_records(spec)
        expected_rank = [1, 1, 3, 3, 3, 6]
        expected_dense = [1, 1, 2, 2, 2, 3]
        for approach in ("position_key", "repair"):
            with self.subTest(approach=approach):
                store, _, spill = fresh_run(approach, records, memory_limit=2)
                try:
                    rows = collect(store)
                finally:
                    store.close()
                    spill.cleanup()
                self.assertEqual([r[RANK] for r in rows], expected_rank)
                self.assertEqual([r[DENSE_RANK] for r in rows], expected_dense)

    def test_ties_keep_input_order(self):
        spec = [(1, 50), (1, 90), (1, 90), (1, 90), (1, 70)]
        records = make_records(spec)
        # 三个 90 分的输入 seq 是 1,2,3，排名输出必须沿用这个次序。
        tie_seqs = [1, 2, 3]
        for approach in ("position_key", "repair"):
            with self.subTest(approach=approach):
                store, _, spill = fresh_run(approach, records, memory_limit=2)
                try:
                    rows = collect(store)
                finally:
                    store.close()
                    spill.cleanup()
                got_tie_seqs = [r[2] for r in rows if r[1] == 90]
                self.assertEqual(got_tie_seqs, tie_seqs)
                self.assertEqual([r[POSITION] for r in rows], [1, 2, 3, 4, 5])

    def test_ascending_order(self):
        spec = [(0, 5), (0, 1), (0, 5), (0, 3)]
        records = make_records(spec)
        ref = reference_ranking(records, desc=False)
        for approach in ("position_key", "repair"):
            store, _, spill = fresh_run(approach, records, memory_limit=2, desc=False)
            try:
                rows = list(rank_stream(store, read_phase="test/asc"))
                self.assertEqual(rows, ref)
            finally:
                store.close()
                spill.cleanup()

    def test_empty_input(self):
        for approach in ("position_key", "repair"):
            store, _, spill = fresh_run(approach, [], memory_limit=4)
            try:
                self.assertEqual(collect(store), [])
            finally:
                store.close()
                spill.cleanup()


class ReferenceCrossCheckTest(unittest.TestCase):
    def _check(self, records, memory_limit, desc=True):
        ref = reference_ranking(records, desc=desc)
        for approach in ("position_key", "repair"):
            with self.subTest(approach=approach, n=len(records), m=memory_limit):
                stats = IOStats()
                with SpillDir() as spill:
                    store = build_store(approach, memory_limit, spill, stats, desc)
                    store.add_all(records)
                    rows = list(rank_stream(store))
                    store.close()
                self.assertEqual(rows, ref)

    def test_random_small_all_memory_sizes(self):
        rng = random.Random(20261129)
        for trial in range(20):
            n = rng.randint(1, 120)
            groups = rng.randint(1, 5)
            spec = [
                (rng.randrange(groups), rng.randrange(0, 20)) for _ in range(n)
            ]
            records = make_records(spec, payload_size=rng.randint(0, 9))
            for m in (1, 2, 3, 7, n + 5):
                self._check(records, m)

    def test_single_group_larger_than_memory(self):
        rng = random.Random(4242)
        spec = [(0, rng.randrange(0, 6)) for _ in range(1000)]
        records = make_records(spec)
        for m in (1, 31, 37, 128, 500):
            self._check(records, m)

    def test_many_groups_repeated_boundaries(self):
        rng = random.Random(99)
        spec = [(rng.randrange(10), rng.randrange(0, 4)) for _ in range(800)]
        records = make_records(spec)
        self._check(records, memory_limit=13)


class TieSpansSpillFilesTest(unittest.TestCase):
    """构造一个同分区间，让它在物理上横跨至少两个溢写文件。"""

    def test_tie_interval_spans_two_runs(self):
        # 内存只能装 3 条；构造 8 条同分记录，必然落入 3 个溢写段。
        n = 8
        records = [
            Record(group=1, score=77, seq=seq, payload=b"x" * 5)
            for seq in range(n)
        ]
        for cls in (PositionKeyStore, RepairStore):
            with self.subTest(store=cls.__name__):
                stats = IOStats()
                with SpillDir() as spill:
                    store = cls(3, spill, stats)
                    store.add_all(records)
                    self.assertGreaterEqual(len(store._run_paths), 2)
                    rows = list(rank_stream(store))
                    store.close()
                self.assertEqual([r[2] for r in rows], list(range(n)))
                self.assertTrue(all(r[RANK] == 1 for r in rows))
                self.assertTrue(all(r[DENSE_RANK] == 1 for r in rows))

    def test_tie_records_physically_distinct_spill_files(self):
        """同组同分的一批记录必须实际分散在 >=2 个溢写文件中。"""
        from ranking.spill import RunReader

        n = 10
        records = [
            Record(group=1, score=77, seq=seq, payload=b"x" * 5)
            for seq in range(n)
        ]
        stats = IOStats()
        with SpillDir() as spill:
            store = PositionKeyStore(3, spill, stats)
            store.add_all(records)
            store.finalize()  # 强制把尾缓冲也溢写，保证全部记录都在段文件里
            paths = list(store._run_paths)
            self.assertGreaterEqual(len(paths), 2)
            # 每个溢写段里都能读到同分记录，证明同分区间物理上横跨多文件。
            per_file_seqs = []
            for path in paths:
                with RunReader(path, stats, "check/read") as reader:
                    seqs = [rec.seq for rec in reader]
                self.assertTrue(seqs)
                per_file_seqs.append(seqs)
            merged = list(rank_stream(store))
            store.close()
        # 归并后 seq 必须严格按原输入次序，且覆盖全部记录。
        self.assertEqual([r[2] for r in merged], list(range(n)))
        flattened = [s for seqs in per_file_seqs for s in seqs]
        self.assertEqual(sorted(flattened), list(range(n)))
        # 做法 B 的修复阶段：同分区间远大于内存，迫使切块溢写 + 二次归并。
        n = 500
        records = [
            Record(group=3, score=5, seq=seq, payload=b"p" * 3) for seq in range(n)
        ]
        ref = reference_ranking(records)
        stats = IOStats()
        with SpillDir() as spill:
            store = RepairStore(16, spill, stats)
            store.add_all(records)
            rows = list(rank_stream(store))
            snap = stats.snapshot()
            store.close()
        self.assertEqual(rows, ref)
        # 确实触发了同分区间的切块溢写与二次归并。
        self.assertIn("repair/tie_sort/write", snap)
        self.assertIn("repair/tie_sort/read", snap)
        self.assertGreater(snap["repair/tie_sort/write"]["write_records"], 0)

    def test_tie_blocks_split_across_group_and_score(self):
        # 多个分组、多个同分块，块边界恰好落在内存边界上。
        spec = []
        for g in range(4):
            spec.extend([(g, 10)] * 10)
            spec.extend([(g, 5)] * 7)
        records = make_records(spec)
        ref = reference_ranking(records)
        for approach in ("position_key", "repair"):
            stats = IOStats()
            with SpillDir() as spill:
                store = build_store(approach, 5, spill, stats)
                store.add_all(records)
                rows = list(rank_stream(store))
                store.close()
            self.assertEqual(rows, ref)


class PaginationTest(unittest.TestCase):
    def _build(self, approach, records, m):
        stats = IOStats()
        spill = SpillDir()
        store = build_store(approach, m, spill, stats)
        store.add_all(records)
        return store, stats, spill

    def test_pages_partition_full_list(self):
        rng = random.Random(7)
        spec = [(rng.randrange(3), rng.randrange(0, 8)) for _ in range(257)]
        records = make_records(spec)
        ref = reference_ranking(records)
        for approach in ("position_key", "repair"):
            with self.subTest(approach=approach):
                store, _, spill = self._build(approach, records, 11)
                try:
                    pages = list(paginate(store, 20))
                finally:
                    store.close()
                    spill.cleanup()
                flat = [row for page in pages for row in page]
                self.assertEqual(flat, ref)
                self.assertTrue(all(len(p) == 20 for p in pages[:-1]))
                self.assertEqual(len(pages[-1]), 257 % 20)

    def test_reread_same_page_preserves_input_order(self):
        rng = random.Random(11)
        spec = [(rng.randrange(2), rng.randrange(0, 5)) for _ in range(300)]
        records = make_records(spec)
        ref = reference_ranking(records)
        page_size = 25
        total_pages = (len(ref) + page_size - 1) // page_size
        for approach in ("position_key", "repair"):
            with self.subTest(approach=approach):
                stats = IOStats()
                with SpillDir() as spill:
                    store = build_store(approach, 9, spill, stats)
                    store.add_all(records)
                    first_pass = list(paginate(store, page_size))  # 先输出所有页
                    # 然后随机抽页重读，必须与首次输出逐行一致。
                    for page_no in [1, 3, total_pages, total_pages - 1, 2]:
                        again = read_page(
                            store, page_no, page_size, approach=approach
                        )
                        self.assertEqual(again, first_pass[page_no - 1])
                    # 同分记录的 seq 在每页内都必须严格按原输入次序。
                    for page in first_pass:
                        by_group_score = {}
                        for row in page:
                            by_group_score.setdefault((row[0], row[1]), []).append(
                                row[2]
                            )
                        for seqs in by_group_score.values():
                            self.assertEqual(seqs, sorted(seqs))
                    store.close()

    def test_reread_accounts_fresh_disk_reads(self):
        records = make_records([(0, i % 4) for i in range(60)])
        stats = IOStats()
        with SpillDir() as spill:
            store = build_store("position_key", 7, spill, stats)
            store.add_all(records)
            list(rank_stream(store))
            before = stats.totals()["read_bytes"]
            read_page(store, 2, 10, approach="position_key")
            after = stats.totals()["read_bytes"]
            store.close()
        # 重读是一次全新扫描，磁盘读字节必须增加而不是复用内存游标。
        self.assertGreater(after, before)


class IOStatsTest(unittest.TestCase):
    def test_write_then_read_bytes_match_record_sizes(self):
        from ranking.records import record_size

        records = make_records([(g, s) for g in range(3) for s in range(20)], 6)
        total_bytes = sum(record_size(r) for r in records)
        for approach in ("position_key", "repair"):
            with self.subTest(approach=approach):
                stats = IOStats()
                with SpillDir() as spill:
                    store = build_store(approach, 8, spill, stats)
                    store.add_all(records)
                    rows = list(rank_stream(store))
                    totals = stats.totals()
                    phases = stats.snapshot()
                    store.close()
                self.assertEqual(len(rows), len(records))
                if approach == "position_key":
                    # 单次外部排序：落盘字节恰好是一遍全量数据。
                    self.assertEqual(
                        phases["position_key/spill"]["write_bytes"], total_bytes
                    )
                    self.assertEqual(
                        phases["position_key/scan/read"]["read_bytes"], total_bytes
                    )
                else:
                    # 做法 B 至少经历第一遍落盘 + 修复后物化两遍写。
                    self.assertGreaterEqual(totals["write_bytes"], 2 * total_bytes)
                    self.assertGreaterEqual(totals["read_bytes"], total_bytes)
                self.assertTrue(all(v >= 0 for v in totals.values()))

    def test_spill_files_cleaned_up(self):
        records = make_records([(0, i) for i in range(50)])
        with SpillDir() as spill:
            path = spill.path
            store = RepairStore(5, spill, IOStats())
            store.add_all(records)
            list(rank_stream(store))
            self.assertTrue(os.path.isdir(path))
            store.close()
        self.assertFalse(os.path.exists(path))


class ApproachComparisonTest(unittest.TestCase):
    """两种做法产出相同结果，但做法 B 的磁盘读写量严格更高。"""

    def test_repair_costs_more_io_than_position_key(self):
        rng = random.Random(31337)
        spec = [(rng.randrange(4), rng.randrange(0, 6)) for _ in range(1200)]
        records = make_records(spec, payload_size=8)
        totals = {}
        for approach in ("position_key", "repair"):
            stats = IOStats()
            with SpillDir() as spill:
                store = build_store(approach, 17, spill, stats)
                store.add_all(records)
                rows = list(rank_stream(store))
                store.close()
            totals[approach] = (rows, stats.totals())
        self.assertEqual(totals["position_key"][0], totals["repair"][0])
        a = totals["position_key"][1]
        b = totals["repair"][1]
        self.assertGreater(b["write_bytes"], a["write_bytes"])
        self.assertGreaterEqual(b["read_bytes"], a["read_bytes"])
        # 做法 A 只落一遍盘；做法 B 至少两遍写（第一遍 + 修复后物化）。
        from ranking.records import record_size

        data_bytes = sum(record_size(r) for r in records)
        self.assertEqual(a["write_bytes"], data_bytes)
        self.assertGreaterEqual(b["write_bytes"], 2 * data_bytes)


if __name__ == "__main__":
    unittest.main(verbosity=2)
