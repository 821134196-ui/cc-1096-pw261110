"""记录的二进制布局。

每条磁盘记录是定长头加变长 payload：

    group   int64 （有符号，分组 id）
    score   int64 （有符号，比较分数；默认按分数降序排名）
    seq     int64 （有符号，全输入范围内单调递增的原位置）
    plen    uint32（payload 字节数）
    payload bytes（plen 个字节，可为空）

头部固定 28 字节、大端序。定长头让溢写文件可以流式解码，读多少算多少，
I/O 字节数因此是确定可核对的。
"""

import struct
from dataclasses import dataclass

# 记录元组中的字段下标，payload 之后允许携带额外的应用字段。
GROUP = 0
SCORE = 1
SEQ = 2
PAYLOAD = 3

_HEADER = struct.Struct(">qqqI")
HEADER_SIZE = _HEADER.size


@dataclass(frozen=True)
class Record:
    group: int
    score: int
    seq: int
    payload: bytes

    def __getitem__(self, index):
        # 与 (group, score, seq, payload) 元组布局一致，便于统一写排序键和序列化。
        return (self.group, self.score, self.seq, self.payload)[index]

    def __iter__(self):
        return iter((self.group, self.score, self.seq, self.payload))


def encode_record(record):
    """把 (group, score, seq, payload[, ...]) 编码成一个字节串。"""
    payload = record[PAYLOAD]
    return _HEADER.pack(record[GROUP], record[SCORE], record[SEQ], len(payload)) + payload


def decode_header(buf):
    """解码头部，返回 (group, score, seq, plen)。"""
    return _HEADER.unpack(buf)


def record_size(record):
    """一条记录落盘后的字节数。"""
    return HEADER_SIZE + len(record[PAYLOAD])
