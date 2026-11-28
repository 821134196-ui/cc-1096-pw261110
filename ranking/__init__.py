"""带溢写的外部排序排名算子。

提供两种可处理「单个分组大于内存」的排名实现：

* ``position_key`` —— 比较键直接带原位置 (group, score, seq) 的单次外部排序；
* ``repair``        —— 先按 (group, score) 外部排序，再把同分区间并入原输入顺序。

两种实现都输出完整名次 (rank) 与密集名次 (dense_rank)，同分记录保持输入顺序，
并通过 :class:`~ranking.spill.IOStats` 记录磁盘读写量。
"""

from .records import GROUP, SCORE, SEQ, PAYLOAD, encode_record, decode_header
from .spill import IOStats, CountedIO, SpillDir
from .external import ExternalMerger, PositionKeyStore, RepairStore, build_store
from .ranking import (
    RANK,
    DENSE_RANK,
    POSITION,
    rank_stream,
    reference_ranking,
    paginate,
    read_page,
)

__all__ = [
    "GROUP",
    "SCORE",
    "SEQ",
    "PAYLOAD",
    "encode_record",
    "decode_header",
    "IOStats",
    "CountedIO",
    "SpillDir",
    "ExternalMerger",
    "PositionKeyStore",
    "RepairStore",
    "build_store",
    "RANK",
    "DENSE_RANK",
    "POSITION",
    "rank_stream",
    "reference_ranking",
    "paginate",
    "read_page",
]
