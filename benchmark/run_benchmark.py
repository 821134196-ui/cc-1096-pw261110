#!/usr/bin/env python3
"""两种排名做法的正确性核对与磁盘 I/O 基准。

场景（确定性数据，可复现）：

1. mixed        多分组随机分数，含大量同分，分组整体大于内存；
2. giant_tie    单个同分区间远大于内存，横跨多个溢写文件；
3. page_reread  先顺序翻完所有页，再重读同一页，核对次序与参考实现。

每个场景都用内存充足的参考实现逐行核对，然后打印各阶段的磁盘
读/写字节、记录数和 open 次数。运行：

    python3 -I benchmark/run_benchmark.py
"""

import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ranking.external import build_store
from ranking.ranking import paginate, rank_stream, read_page, reference_ranking
from ranking.records import Record, record_size
from ranking.spill import IOStats, SpillDir

N_MIXED = 5000
N_GIANT_TIE = 3000
MIXED_GROUPS = 8
MEMORY_LIMIT = 64          # 内存里最多缓冲多少条记录
PAGE_SIZE = 64
PAYLOAD = b"payload-0123"  # 12 字节，让磁盘读写量明显大于纯头部
SEED = 20261129


def make_mixed():
    rng = random.Random(SEED)
    spec = [
        (rng.randrange(MIXED_GROUPS), rng.randrange(0, 25))
        for _ in range(N_MIXED)
    ]
    return [Record(g, s, seq, PAYLOAD) for seq, (g, s) in enumerate(spec)]


def make_giant_tie():
    # 全量同组同分：同分区间就是整个数据集，必然横跨几十个溢写文件。
    return [Record(group=0, score=10, seq=seq, payload=PAYLOAD)
            for seq in range(N_GIANT_TIE)]


def run_once(approach, records, memory_limit, with_pages=False, reread_pages=()):
    stats = IOStats()
    with SpillDir() as spill:
        store = build_store(approach, memory_limit, spill, stats)
        store.add_all(records)
        rows = list(rank_stream(store))
        pages = None
        reread = {}
        if with_pages:
            # 重新打开一轮顺序分页（rows 那轮是完整扫描）。
            pages = list(paginate(store, PAGE_SIZE))
            for page_no in reread_pages:
                reread[page_no] = read_page(
                    store, page_no, PAGE_SIZE, approach=approach
                )
        store.close()
    return rows, pages, reread, stats.snapshot(), stats.totals()


def main():
    scenarios = {
        "mixed": make_mixed(),
        "giant_tie": make_giant_tie(),
    }

    report = {"scenarios": {}, "config": {
        "memory_limit_records": MEMORY_LIMIT,
        "page_size": PAGE_SIZE,
        "payload_bytes": len(PAYLOAD),
        "seed": SEED,
    }}

    total_pages_mixed = (N_MIXED + PAGE_SIZE - 1) // PAGE_SIZE
    reread_pages = (1, 7, total_pages_mixed)

    for name, records in scenarios.items():
        ref = reference_ranking(records)
        data_bytes = sum(record_size(r) for r in records)
        entry = {
            "records": len(records),
            "one_pass_data_bytes": data_bytes,
            "approaches": {},
        }
        for approach in ("position_key", "repair"):
            rows, pages, reread, phases, totals = run_once(
                approach,
                records,
                MEMORY_LIMIT,
                with_pages=(name == "mixed"),
                reread_pages=reread_pages if name == "mixed" else (),
            )

            # 1) 完整名单逐行核对（含名次、密集名次、同分输入次序）。
            assert rows == ref, f"{name}/{approach} 完整名单与参考实现不一致"
            # 2) 顺序分页拼回来也必须等于参考实现。
            if pages is not None:
                assert [r for p in pages for r in p] == ref
                # 3) 翻完所有页后重读同一页，内容必须与首次完全一致。
                for page_no, again in reread.items():
                    assert again == pages[page_no - 1], (
                        f"{name}/{approach} 第 {page_no} 页重读结果不一致"
                    )

            entry["approaches"][approach] = {
                "phases": phases,
                "totals": totals,
                "write_multiples_of_data": round(
                    totals["write_bytes"] / data_bytes, 3
                ),
                "read_multiples_of_data": round(
                    totals["read_bytes"] / data_bytes, 3
                ),
                "reread_pages_verified": (
                    list(reread.keys()) if pages is not None else []
                ),
            }
        report["scenarios"][name] = entry

    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "reports")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "disk_io.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(_render_text(report))
    print(f"\nJSON 报告已写入: {os.path.relpath(out_path)}")


def _render_text(report):
    lines = []
    cfg = report["config"]
    lines.append(
        f"内存上限 {cfg['memory_limit_records']} 条/缓冲，页大小 {cfg['page_size']}，"
        f"payload {cfg['payload_bytes']} B"
    )
    for name, entry in report["scenarios"].items():
        lines.append("")
        lines.append(f"== 场景 {name}：{entry['records']} 条，"
                     f"单遍数据量 {entry['one_pass_data_bytes']} B ==")
        header = (f"{'做法':<14}{'写字节':>12}{'读字节':>12}"
                  f"{'写/数据':>10}{'读/数据':>10}{'open':>7}")
        lines.append(header)
        for approach, info in entry["approaches"].items():
            t = info["totals"]
            lines.append(
                f"{approach:<14}{t['write_bytes']:>12}{t['read_bytes']:>12}"
                f"{info['write_multiples_of_data']:>10.3f}"
                f"{info['read_multiples_of_data']:>10.3f}{t['opens']:>7}"
            )
        lines.append("  分阶段明细：")
        for approach, info in entry["approaches"].items():
            lines.append(f"  [{approach}]")
            for phase, vals in info["phases"].items():
                lines.append(
                    f"    {phase:<28} 写 {vals['write_bytes']:>10} B / "
                    f"{vals['write_records']:>5} 条   "
                    f"读 {vals['read_bytes']:>10} B / "
                    f"{vals['read_records']:>5} 条"
                )
    return "\n".join(lines)


if __name__ == "__main__":
    main()
