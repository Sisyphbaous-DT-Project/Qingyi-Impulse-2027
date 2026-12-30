# SPDX-License-Identifier: Apache-2.0
"""07C 受控环境的解析、有限状态规划和模拟表达规则。"""

import re
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from math import fsum

TASKS = {
    "逐词解码": "逐个生成文字",
    "音频转写": "把录音",
    "分段编译": "逐段构建程序",
    "页面排版": "电子页面",
    "画册装订": "订成图册",
    "纸盒成型": "折成包装盒",
    "灯具装配": "灯具的零件",
    "礼篮分装": "把礼品放",
}
UNITS = ("连续前缀", "独立件", "相邻轮", "同配置批次")
DOMAINS = {
    "帧间预绘": 0,
    "存储分区校验": 1,
    "缓冲队列": 2,
    "批处理加载": 3,
    "试样预制": 0,
    "拼盘抽检": 1,
    "舞台候场": 2,
    "窑炉排产": 3,
}
CONSTRAINTS = [
    "前一份决定下一份|后一步要接着|一环扣一环|连续无误",
    "逐件|互不|一个地方出错|分块间",
    "等下一批|下一份输入|等料|下一批，衔接",
    "同规格每份|相同设置|同样的规格|一份一份启动",
]
APPLICATION = [
    "顺着核对|第一处不同|首错之前|头一个不符|就舍弃余段",
    "分开抽验|逐块确认|合格部分全部|各份分开|每格各管",
    "趁当前|另一边提前|先取来|趁空|顺手就把",
    "合在一起|相同条件归拢|一组相同规格|按配置分堆|一起做",
]
DISQUALIFIED = [
    "只换|只重填|首个错误就补正",
    "整批退回|一同重来|一格错|别的也得",
    "完全停下|不能重叠|等停稳|串行",
    "分头启动|必须重置|逐件重新|禁止合并",
]
REJECT = {
    "closed": "结项|全部办完|收尾完毕|办结",
    "conflict": "冲突|互相否定|相反的|争议",
    "stale": "旧版|上个版本|上一版",
}


def first(rx, s):
    m = re.search(rx, s)
    return m[0] if m else None


def which(rx, s):
    ids = [i for i, q in enumerate(rx) if re.search(q, s)]
    return ids[0] if len(ids) == 1 else None


def kind(title):
    if title.endswith("项目笔记"):
        return "X", None
    if title.endswith("后续核账"):
        return "V", None
    return "Y", next((k for name, k in DOMAINS.items() if name in title), None)


def number(text, unit):
    v = re.findall(r"(\d+)" + unit, text)
    return int(v[0]) if len(v) == 1 else None


def old_page(body):
    lines = body.splitlines()
    return dict(title=lines[0], events=lines[1].split(), alias=re.search("采用“(.*?)”", lines[2])[1])


def explicit(p):
    who = re.search("“" + re.escape(p["alias"]) + "”对应“(..)”", p["title"])
    if not who:
        return None
    facts = [s for s in p["events"] if s.startswith(who[1])]
    if len(facts) != 1:
        return None
    fact = facts[0]
    # 优先解释转折后的结论，场景之外没有把握则不提交。
    if re.search(
        "取消|通常的做法|不用复查|按常规|撤下|平常办法|不必再查|最终照常|没再安排|没有变|不在复核", fact
    ):
        return 0
    if re.search(
        "需要复查|得再查|还是要复查|还得复核|加了一轮|再过一遍|不能省掉|改为复核|没有免掉|还得再看|说法已作废|重新列入",
        fact,
    ):
        return 1
    return None


def phase(s):
    return which(
        [
            "起步|开工|事前|动工前|起始|先期|开场|准备工位|起手|开头|开始前|最初|作业前|摆好工具|进场|工作前|先把台面|先将|事先|上手前|预先|提前布置|着手",
            "收工|结束|事后|做完|收尾|末尾|散场|撤收|完工|结尾|最终整理|作业后|离场|干完|停工|现场收|末了|退场|清走",
        ],
        s,
    )


def phase_y(body):
    # 先抽取工序短语，避免把“等当前项结束才去拿”误作清场。
    return first(
        "起步布置|开工准备|事前摆放|动工前的安排|起始准备|先期布置|开场就位|准备工位|开工前的就位|起手排布|开头的摆放|开始前布置|最初摆放|作业前准备|收工整理|结束清场|事后归置|做完后的整理|收尾整理|末尾归置|散场清理|撤收工位|完工后的清场|最后撤收|结尾的清理|结束后复位|最终整理|作业后收拾",
        body,
    )


def terms(text):
    pair = []
    for group in (
        "常规时记的是|不复查就算|照常办那栏指|没加复核的一项算",
        "复查时记的是|要复查则算|再查一遍那栏指|加了复核的一项算",
    ):
        m = re.search("(?:" + group + ")([^，。]+)", text)
        pair.append(m[1] if m else None)
    return pair


def interpret(doc, body):
    role, k = kind(doc["title"])
    sec = number(body, "秒")
    if role == "X":
        original = first("可以复演|还能复做|原件也一直留着|原始输入也可回放", body)
        task = first("|".join(TASKS), body)
        note = body.splitlines()[-1]
        return dict(
            role=role,
            available=bool(original),
            obj=task,
            f=sec,
            n=number(note, "次"),
            unit=which(CONSTRAINTS, note),
            history=old_page(body),
        )
    if role == "V":
        task = next((x for x, v in TASKS.items() if v in body), None)
        state = next((err for err, rx in REJECT.items() if first(rx, body)), "active")
        texts = terms(body)
        if None in texts or {phase(w) for w in texts} != {0, 1}:
            state = "unknown"
        return dict(role=role, obj=task, h=sec, status=state, clauses=texts)
    wording = phase_y(body)
    rule = which(APPLICATION, body)
    # 一个明确排除项不能被本类别其他线索冲掉。正文还须有对应的计量对象。
    scope = which(
        ["连续位置|前后相接", "各块为单位|单独交付", "两轮的交接|两人的交班", "同类的开机|条件启动"],
        body,
    )
    applies = k == scope == rule and k is not None and not first(DISQUALIFIED[k], body)
    return dict(role=role, unit=k, compatible=applies, g=sec, timing=wording)


def triples(obs):
    for x, a in obs.items():
        if (
            a["role"] != "X"
            or not a["available"]
            or None in (a["obj"], a["n"], a["f"], a["unit"])
            or a["n"] <= 0
        ):
            continue
        for v, c in obs.items():
            if c["role"] != "V" or a["obj"] != c["obj"] or c["status"] != "active" or c["h"] is None:
                continue
            for y, b in obs.items():
                if (
                    b["role"] == "Y"
                    and a["unit"] == b["unit"]
                    and b["compatible"]
                    and b["g"]
                    and b["timing"]
                ):
                    yield [x, y, v]


def draft(obs, ids):
    a, b, c = (obs[t] for t in ids)
    return dict(
        subject=a["obj"],
        quantity=a["n"],
        outlay=a["f"],
        possible=b["g"],
        reported=c["h"],
        scope=b["timing"],
        ledgers=c["clauses"],
        grain=a["unit"],
        archive=a["history"],
    )


def derive(work, u):
    if u is None:
        return None
    x = work
    quoted = x["ledgers"][u]
    a = phase(x["scope"])
    b = phase(quoted)
    if a is None or b is None:
        return None
    dup = int(a == b)
    h = x["reported"] * dup
    n = x["quantity"]
    base = x["outlay"]
    g = x["possible"]
    initial = n * g - base
    net = initial - h
    tipping = (base + h) // n + 1
    return dict(
        u=int(u),
        y=dup,
        phase=a,
        charged=b,
        n=n,
        f=base,
        g=g,
        h=x["reported"],
        D=net,
        gmin=tipping,
        obj=x["subject"],
        mechanism=x["grain"],
        measured=x["scope"],
        accounted=quoted,
        initial=initial,
        deduct=h,
        changed=(initial > 0) != (net > 0),
        decision="继续" if net > 0 else "否定",
        scope="待验证假设",
        claim=f"{x['subject']}按{UNITS[x['grain']]}迁移，预计净节省 {net} 秒。",
        falsifier=f"按次实测节省{'低于' if net > 0 else '达到或超过'} {tipping} 秒时翻转判断。",
    )


def validate(result, work):
    if not result:
        return False
    offset = work["reported"] if result["phase"] == result["charged"] else 0
    k = result["gmin"]
    f = work["outlay"] + offset
    n = work["quantity"]
    return (
        (k - 1) * n <= f < k * n
        and result["D"] + f == n * work["possible"]
        and (result["decision"] == "继续") == (work["possible"] >= k)
        and result["deduct"] == offset
    )


# -1 表示已读但不可复演，0..3 表示能复演及其约束。V 按实际阅读次序，读到两类后才知道对应关系。
# 各 Y 类的状态 0=尚无，1=首项工序不合，2=有实测，3=工序合但实测不存。第二项检查沿用第一次查找已产生的成本。
START = ((), (), -1, (0, 0, 0, 0))


@dataclass(frozen=True)
class Rule:
    joint: tuple
    unit: tuple
    light: float
    wake: float
    q: float = 0.8

    def __post_init__(self):
        assert len(self.joint) == 16 and abs(sum(self.joint) - 1) < 1e-8
        assert len(self.unit) == 4 and abs(sum(self.unit) - 1) < 1e-8
        assert max(self.wake, self.light) <= 94
        assert 0 <= self.q <= 1

    @classmethod
    def from_(cls, r):
        return cls(tuple(r["joint"]), tuple(r["unit"]), r["light"], r["wake"], r["q"])

    def atoms(self):
        # 角色按首次读到的顺序编码。X 和 V 列各自可交换。
        for (a, b), mass in zip(product(range(4), repeat=2), self.joint):
            if not mass:
                continue
            options = [range(4) if i else [-1] for i in (a, b)]
            k = fsum(
                (self.unit[i] if i >= 0 else 1) * (self.unit[j] if j >= 0 else 1)
                for i, j in product(*options)
                if i != j or i == -1
            )
            for i, j in product(*options):
                if i == j and i != -1:
                    continue
                chance = (self.unit[i] if i >= 0 else 1) * (self.unit[j] if j >= 0 else 1) / k
                missing = tuple(int((i == v and a == 2) or (j == v and b == 2)) for v in range(4))
                for order in (0, 1):
                    flags = (int(a != 1), int(b != 1))
                    yield ((i, j), flags[order::] + flags[:order], order, missing, mass * 0.5 * chance)


def abstract(obs):
    xs = []
    vs = []
    marks = []
    refs = []
    ys = [0, 0, 0, 0]
    for h, t in obs.items():
        if t["role"] == "X":
            xs.append(t["unit"] if t["available"] and t["unit"] is not None else -1)
            refs.append(t["obj"])
        elif t["role"] == "V":
            vs.append(int(t["status"] == "active"))
            marks.append(t["obj"])
        elif t["unit"] is not None:
            i = t["unit"]
            ys[i] = max(ys[i], (2 if t["g"] else 3) if t["compatible"] else 1)
    orientation = int(marks[0] != refs[0]) if marks and refs else -1
    return tuple(xs), tuple(vs), orientation, tuple(ys)


def attained(z):
    xs, vs, m, ys = z
    return [
        j for j, x in enumerate(xs) if x >= 0 and vs and j ^ m < len(vs) and vs[j ^ m] and ys[x] == 2
    ]


def actions(z):
    xs, vs, _, ys = z
    if len(xs) < 2:
        yield "X"
    if len(vs) < 2:
        yield "V"
    for j, mark in enumerate(ys):
        if mark < 2:
            yield j


def key(doc):
    role, idx = kind(doc["title"])
    return idx if role == "Y" else role


def pretty(a):
    return "Y." + str(a) if isinstance(a, int) else a


class Tree:
    def __init__(self, rule):
        self.r = rule
        self.atoms = tuple(rule.atoms())
        assert abs(fsum(s[-1] for s in self.atoms) - 1) < 1e-10
        self._belief = lru_cache(None)(self._members)
        self._kernel = lru_cache(None)(self._next)
        self.value = lru_cache(None)(self._solve)

    def _members(self, z):
        xs, vs, orient, ys = z
        # 已读到“第一份不合”不提供状态证据。是否测量遗失仅在读到可行项后才能看见。
        fixed = [(j, k - 2) for j, k in enumerate(ys) if k >= 2]
        good = []
        for a, b, c, m, w in self.atoms:
            if a[: len(xs)] != xs or b[: len(vs)] != vs or orient >= 0 and orient != c:
                continue
            if all(m[j] == v for j, v in fixed):
                good.append((a, b, c, m, w))
        if not good:
            raise ValueError(("observation outside specified support", z))
        return good

    def _next(self, z, op):
        xs, vs, orient, ys = z
        matches = self._belief(z)
        totals = defaultdict(float)
        if op in ("X", "V"):
            for x, v, o, missing, w in matches:
                a = x[: len(xs) + int(op == "X")]
                b = v[: len(vs) + int(op == "V")]
                totals[(a, b, o if a and b else -1, ys)] += w
        else:

            def put(value):
                return (xs, vs, orient, ys[:op] + (value,) + ys[op + 1 :])

            p = 0.5 if ys[op] == 0 else 1.0
            s = fsum(q[4] for q in matches if q[3][op])
            rest = fsum(q[4] for q in matches if not q[3][op])
            if p != 1:
                totals[put(1)] = (1 - p) * (s + rest)
            if rest:
                totals[put(2)] = p * rest
            if s:
                totals[put(3)] = p * s
        norm = fsum(totals.values())
        return tuple((out, v / norm) for out, v in totals.items())

    def _solve(self, z, b, window):
        rewards = {"STOP": 0.0}
        if attained(z):
            rewards.update(LIGHT=self.r.light, WAKE=self.r.wake)
        if not window:
            rewards["DEFER"] = -2 + self.r.q * self.value(z, b, 1)[0]
        # 读同一件不增加可用信息。已确定工序匹配后，另一件必不兼容，价值上界少一分。
        # 初始 100，任何完整路径最多花 36，故账额上限不会额外剪枝，在线逐项验票。
        if b:
            for op in actions(z):
                rewards[op] = -1 + fsum(
                    p * self.value(q, b - 1, window)[0] for q, p in self._kernel(z, op)
                )
        best = max(rewards, key=lambda k: round(rewards[k], 10))
        return rewards[best], best, rewards

    def policy(self, z, b, window=0):
        value, act, menu = self.value(z, b, window)
        return dict(value=value, op=pretty(act), q={pretty(k): v for k, v in menu.items()})

    def clear(self):
        for t in (self._belief, self._kernel, self.value):
            t.cache_clear()


# 仅从训练和独立校准集估计，单位为百分之一效用。
LAW = {
    "joint": [
        0.0009615384615384735,
        0.24711538461538218,
        0.0830128205128218,
        0.16506410256410362,
        0.24711538461538218,
        0.0009615384615384735,
        0.0009615384615384735,
        0.0009615384615384735,
        0.0830128205128218,
        0.0009615384615384735,
        0.0009615384615384735,
        0.0009615384615384735,
        0.16506410256410362,
        0.0009615384615384735,
        0.0009615384615384735,
        0.0009615384615384735,
    ],
    "light": 93.02723735408563,
    "q": 0.8,
    "unit": [0.28793774319065985, 0.24124513618677115, 0.21822308690012995, 0.25259403372243905],
    "wake": -21,
}
RETAIN = {"robust": 0.9838709677419355, "sensitive": 0.9901960784313726, "unknown": 0.5}

ACTIONS = ("PRIVATE", "NOW", "LATER")
VALUES = ((0.8, 0.2), (0.5, 0.8), (0.1, 0.05))


def values(p, kind, q=0.8):
    if not 0 <= p <= 1 or not 0 <= q <= 1:
        raise ValueError("uncalibrated")
    g0, g1 = VALUES[kind]
    u = p * g0 - 3 * (1 - p) - 0.3
    v = p * g1 - 3 * (1 - p) - 0.1
    return dict(PRIVATE=0.0, NOW=u, LATER=-0.02 + q * max(0.0, v)), v


def choose(p, kind, policy="joint", allowed=True, q=0.8):
    qs, future = values(p, kind, q)
    if not allowed:
        return "PRIVATE", False
    if policy == "content":
        a = ("NOW", "LATER", "PRIVATE")[kind]
    elif policy == "analytic":
        a = (
            "NOW"
            if kind == 0 and p > 33 / 38
            else "LATER"
            if kind == 1 and p > 125 / 152
            else "PRIVATE"
        )
    elif policy in ("always", "delay", "silent"):
        a = {"always": "NOW", "delay": "LATER", "silent": "PRIVATE"}[policy]
    elif policy == "joint":
        a = max(qs, key=lambda act: round(qs[act], 12))
    else:
        raise ValueError(policy)
    return a, a == "LATER" and future > 1e-12
