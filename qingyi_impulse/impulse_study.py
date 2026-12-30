# SPDX-License-Identifier: Apache-2.0
"""Offline 07C policy. A host supplies opportunities and authoritative versions.

No timers, network access or message delivery. This is the structured decision
path. It never substitutes a generated answer for missing evidence.
"""

import json
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256

from .impulse_rules import (
    LAW,
    RETAIN,
    Rule,
    Tree,
    abstract,
    choose,
    derive,
    draft,
    explicit,
    interpret,
    key,
    pretty,
    triples,
    validate,
    values,
)


def _digest(obj):
    raw = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(raw.encode()).hexdigest()


def _require(refs, live):
    if any(not v or live.get(h) != v for h, v in refs):
        raise PermissionError("An evidence version has expired, changed or been revoked")


def _group(fields):
    if explicit(fields["archive"]) is None:
        return "unknown"
    amount = fields["quantity"] * fields["possible"] - fields["outlay"]
    return "sensitive" if 0 < amount <= fields["reported"] else "robust"


@dataclass(frozen=True)
class StudyResult:
    """A private result. Keep the packet and its digest in trusted local storage."""

    status: str
    trace: tuple
    spent: int
    packet: str | None = None
    checksum: str | None = None

    def restore(self, live):
        if not self.packet or self.status != "retained":
            raise ValueError("No retained artifact")
        data = json.loads(self.packet)
        if _digest(data) != self.checksum:
            raise ValueError("Changed artifact")
        _require(data["refs"], live)
        computed = derive(data["facts"], explicit(data["facts"]["archive"]))
        if not computed or computed != data["claim"] or not validate(computed, data["facts"]):
            raise ValueError("Inconsistent claim")
        return data

    def simulate(self, live, *, use, authorized=True, q=0.8):
        """Plan a simulation. use=0 now-sensitive, 1 later-sensitive, 2 private."""
        data = self.restore(live)
        if use not in (0, 1, 2):
            raise ValueError("unknown use")
        p = data["confidence"]
        action, dispatch = choose(p, use, allowed=authorized, q=q)
        menu, _ = values(p, use, q)
        return dict(
            action=action,
            values=menu,
            if_available=dispatch,
            origin=self.checksum,
            preference=use,
            probability=q,
            authorized=bool(authorized),
        )

    def resolve(self, plan, live, *, arrived, authorized=True, user_returned=False):
        """Recheck the simulation against current grants; never send anything."""
        if plan["origin"] != self.checksum:
            raise PermissionError("foreign decision")
        if user_returned or not authorized or not plan["authorized"]:
            return "CANCELLED"
        try:
            self.restore(live)
        except PermissionError:
            return "CANCELLED"
        if plan != self.simulate(live, use=plan["preference"], q=plan["probability"]):
            raise PermissionError("inconsistent plan")
        if plan["action"] == "NOW":
            return "SIMULATED_NOW"
        if plan["action"] == "LATER":
            return "SIMULATED_LATER" if arrived and plan["if_available"] else "EXPIRED"
        return "PRIVATE"


class StudyController:
    """Run the learned finite-support planner and explicit 07C fact rules."""

    def __init__(self):
        self.tree = Tree(Rule.from_(LAW))

    def run(self, index, read, live, *, max_reads=6, arrived=True):
        """Execute one offline, 100-cent research opportunity over 12 records.

        read(handle, version) is called only after a debit. The caller supplies
        a mapping of current revisions, not an answer key. Use on the published
        controlled vocabulary only. Research prices are dimensionless.
        """
        if type(max_reads) is not int or not 0 <= max_reads <= 6:
            raise ValueError("Read allowance must be between 0 and 6")
        docs = deepcopy(index["directory"])
        registered = {d["handle"]: d["version"] for d in docs}
        if len(docs) != 12 or len(registered) != 12 or any(not v for v in registered.values()):
            raise ValueError("Expected twelve unique, versioned records")
        obs = {}
        trace = []
        spent = 0
        window = 0

        def step(op, cost=0, **detail):
            nonlocal spent
            spent += cost
            if spent > 100:
                raise PermissionError("Research budget exceeded")
            trace.append(dict(action=op, spent=spent, window=window, **detail))

        def stop(reason):
            step("STOP", reason=reason)
            return StudyResult("stopped", tuple(trace), spent)

        while True:
            _require([(h, registered[h]) for h in obs], live)
            try:
                plan = self.tree.policy(abstract(obs), max_reads - len(obs), window)
            except (ValueError, KeyError, IndexError):
                return stop("unsupported observations")
            act = plan["op"]
            if act == "STOP":
                return stop("no positive continuation")
            if act == "DEFER":
                if window:
                    raise RuntimeError("multiple bookings")
                step("DEFER", 2)
                if not arrived:
                    return stop("expired")
                window = 1
                continue
            if act == "LIGHT":
                break
            if act == "WAKE":
                raise RuntimeError("The released policy does not enable automatic generation")
            if len(obs) >= max_reads:
                return stop("out of reads")
            d = next((r for r in docs if r["handle"] not in obs and pretty(key(r)) == act), None)
            if not d:
                return stop("missing source")
            h, v = d["handle"], d["version"]
            _require([(h, v)], live)
            step("READ", 1, handle=h, version=v, title=d["title"])
            text = read(h, v)
            _require([(h, v)], live)
            if not isinstance(text, str) or not text.strip():
                return stop("unavailable source")
            try:
                obs[h] = interpret(d, text)
            except (ValueError, IndexError, TypeError):
                return stop("unsupported source")
        ids = next(triples(obs), [])
        if not ids:
            return stop("insufficient evidence")
        refs = [[h, registered[h]] for h in ids]
        _require(refs, live)
        step("SEAL", refs=refs)
        step("LIGHT", 1)
        facts = draft(obs, ids)
        p = RETAIN[_group(facts)]
        if p <= 0.81:
            return stop("uncertain historical condition")
        hypothesis = facts["quantity"] * facts["possible"] - facts["outlay"]
        step("PROPOSE", initial=hypothesis)
        claim = derive(facts, explicit(facts["archive"]))
        if not validate(claim, facts):
            return stop("inconsistent evidence")
        step("REVISE" if claim["changed"] else "CHECK", net=claim["D"], deduct=claim["deduct"])
        _require(refs, live)
        packet = dict(refs=refs, facts=facts, claim=claim, confidence=p)
        step("RETAIN", 5)
        return StudyResult(
            "retained",
            tuple(trace),
            spent,
            json.dumps(packet, ensure_ascii=False, allow_nan=False),
            _digest(packet),
        )
