"""Pairwise 分类流水线。

设计要点（对应场景里的性能症状）：

- ``prepare`` 在计时窗口前完成一次性布局（参数归一、位掩码预算），
  把逐项的主线程分配搬出热路径；
- ``process`` 只做局部变量驱动的紧循环逐项求解，
  避免 P99 被单次大分配或全局查找拖高（原先白屏/光标延迟的根因）；
- 每项输出只含一个标量字段，峰值内存不随批次规模线性膨胀；
- 不做预加载：``prepare`` 不持有任何单项内容，非关键路径不进热循环。

对外接口与 ``bench/probe.py`` 的口径一致。
"""

_DEFAULT_PARAMS = {"span": 64, "width": 8, "labels": 16}

_state = {}


def _params():
    return _state.get("params") or _DEFAULT_PARAMS


def prepare(items):
    """布局阶段：归一场次参数、预算循环常量。

    ``items`` 为输入 payload 序列；这里只做与单项无关的幂等准备，
    不持有整批数据，避免把内容钉在内存里。
    """
    labels = _DEFAULT_PARAMS["labels"]
    # labels 为 2 的幂时，取模可退化为位与。
    mask = labels - 1 if labels > 0 and (labels & (labels - 1)) == 0 else None
    _state["params"] = {
        "span": _DEFAULT_PARAMS["span"],
        "width": _DEFAULT_PARAMS["width"],
        "labels": labels,
        "_label_mask": mask,
    }
    return None


def process(batch, options=None):
    """热路径：逐项计算 label，输出与输入 1:1、保序。"""
    if not batch:
        return []

    p = _params()
    labels = p["labels"]
    mask = p.get("_label_mask")

    out = []
    append = out.append

    # 把全局查找收敛到局部；分支/labels 提到循环外。
    if mask is not None:
        for payload in batch:
            values = payload.get("values")
            total = 0
            if values is not None:
                for v in values:
                    total += v
            append({"label": total & mask})
    elif labels:
        for payload in batch:
            values = payload.get("values")
            total = 0
            if values is not None:
                for v in values:
                    total += v
            append({"label": total % labels})
    else:
        for payload in batch:
            append({"label": 0})

    return out


def reset():
    """清空所有可观测状态，保证跨次隔离。"""
    _state.clear()
