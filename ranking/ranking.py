"""排名流、参考实现与分页。

输出记录在输入四元组 (group, score, seq, payload) 之后追加三个字段：

    rank       完整名次（竞争排名语义：1,2,2,4 …）
    dense_rank 密集名次（1,2,2,3 …）
    position   组内行号，从 1 开始，同分区间内即原输入次序

排名扫描是流式的：一次只持有当前分组的少量状态，不缓存整个分组，
所以单个分组大过内存也能工作。
"""

from .external import build_store
from .spill import SpillDir

# 输出元组字段下标。
RANK = 4
DENSE_RANK = 5
POSITION = 6


def _assign_ranks(ordered):
    """对已按 (group, score 序, seq) 排好的记录流赋名次。"""
    current_group = None
    row_no = 0
    rank = 0
    dense_rank = 0
    prev_score = None
    for rec in ordered:
        if rec.group != current_group:
            current_group = rec.group
            row_no = 0
            rank = 0
            dense_rank = 0
            prev_score = None
        row_no += 1
        if prev_score is None or rec.score != prev_score:
            rank = row_no          # 完整名次跳到当前行号
            dense_rank += 1        # 密集名次只 +1
            prev_score = rec.score
        yield (
            rec.group,
            rec.score,
            rec.seq,
            rec.payload,
            rank,
            dense_rank,
            row_no,
        )


def rank_stream(store, read_phase=None):
    """从排序存储流式产出带名次的元组。"""
    if read_phase is None:
        ordered = store.scan()
    else:
        ordered = store.scan(read_phase=read_phase)
    yield from _assign_ranks(ordered)


def reference_ranking(records, desc=True):
    """内存充足的参考实现：一次性排序后赋名次。

    用它作为标准答案核对两种外部做法的完整名单。
    """
    score_token = (lambda r: -r.score) if desc else (lambda r: r.score)
    ordered = sorted(records, key=lambda r: (r.group, score_token(r), r.seq))
    return list(_assign_ranks(ordered))


def paginate(store, page_size):
    """顺序扫描，把完整排名结果切成页（每页是一个元组列表）。"""
    if page_size < 1:
        raise ValueError("page_size 必须 >= 1")
    page = []
    for row in rank_stream(store):
        page.append(row)
        if len(page) == page_size:
            yield page
            page = []
    if page:
        yield page


def read_page(store, page_no, page_size, approach=None, read_phase=None):
    """从头重新扫描，只取第 ``page_no`` 页（页号从 1 开始）。

    每次调用都是一次全新扫描，不依赖之前的游标，因此「输出过一页之后
    再读同一页」得到的内容和次序必须与首次完全一致。
    """
    if page_no < 1:
        raise ValueError("page_no 从 1 开始")
    if page_size < 1:
        raise ValueError("page_size 必须 >= 1")
    if read_phase is None:
        name = approach or getattr(store, "_run_prefix", "reread")
        read_phase = f"page_reread/{name}/page_{page_no}"
    skip = (page_no - 1) * page_size
    out = []
    for row in rank_stream(store, read_phase=read_phase):
        if skip:
            skip -= 1
            continue
        out.append(row)
        if len(out) == page_size:
            break
    return out


def run_ranking(approach, records, memory_limit, root=None, desc=True, stats=None):
    """便捷入口：灌数 → 完整排名列表；返回 (rows, stats, spill_dir)。

    调用方负责使用返回的 ``spill_dir`` 做清理（with 即可）。
    """
    spill_dir = SpillDir(root=root)
    own_stats = stats is None
    if own_stats:
        from .spill import IOStats

        stats = IOStats()
    store = build_store(approach, memory_limit, spill_dir, stats, desc)
    store.add_all(records)
    rows = list(rank_stream(store))
    return rows, stats, spill_dir, store
