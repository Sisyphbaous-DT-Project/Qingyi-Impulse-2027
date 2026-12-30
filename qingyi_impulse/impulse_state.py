# SPDX-License-Identifier: Apache-2.0
"""显式的会话与不可变快照。运行者负责提供当前授权版本，不能用旧快照自证权限。"""

import hashlib
import json
import threading
from dataclasses import asdict, dataclass
from pathlib import Path

import torch


@dataclass(frozen=True)
class Event:
    source: str
    version: int
    tokens: tuple
    depends: tuple = ()

    def __post_init__(self):
        object.__setattr__(self, "tokens", tuple(self.tokens))
        object.__setattr__(self, "depends", tuple(tuple(x) for x in self.depends))
        if (
            not self.source
            or not self.tokens
            or self.version < 1
            or any(type(x) is not int or x < 0 for x in self.tokens)
        ):
            raise ValueError("invalid event")


@dataclass(frozen=True)
class Snapshot:
    session_id: str
    events: tuple
    vector: tuple
    mem_hash: str

    def save(self, path):
        # 仅用于私有运行时，不进入模型权重。
        with Path(path).open("x", encoding="utf-8") as fp:
            json.dump(asdict(self), fp, sort_keys=True, allow_nan=False)

    @classmethod
    def load(cls, path):
        o = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            o["session_id"], tuple(Event(**e) for e in o["events"]), tuple(o["vector"]), o["mem_hash"]
        )


class Session:
    def __init__(self, session_id, versions, credit=256):
        if (
            not session_id
            or type(credit) is not int
            or credit < 0
            or any(not k or type(v) is not int or v < 1 for k, v in versions.items())
        ):
            raise ValueError("invalid session or budget")
        self.identity = session_id
        self.versions = dict(versions)
        self.maximum = dict(versions)
        self.left = credit
        self.cancelled = False
        self.events = ()
        self.vector = None
        self.lock = threading.RLock()
        self.costs = []
        self.mem_hash = None

    def reserve(self, kind, units):
        if self.cancelled or self.left < units or units < 0:
            raise PermissionError("cancelled or exhausted")
        self.left -= units
        self.costs.append((kind, units))

    def valid(self, event, seen):
        return self.versions.get(event.source) == event.version and all(
            self.versions.get(k) == v and (k, v) in seen for k, v in event.depends
        )

    def check(self):
        if self.cancelled:
            raise PermissionError("cancelled")
        seen = set()
        for e in self.events:
            if not self.valid(e, seen):
                raise PermissionError("stale source")
            seen.add((e.source, e.version))

    def cancel(self):
        with self.lock:
            self.cancelled = True
            self.events = ()
            self.vector = None

    def poll(self):
        return self.left, len(self.events), self.cancelled


class StateAPI:
    def memory_hash(self):
        h = hashlib.sha256(self.settings.base_sha.encode())
        for name, v in self.memory.state_dict().items():
            if not name.startswith("aux."):
                h.update(v.detach().cpu().numpy().tobytes())
        return h.hexdigest()

    def reset_state(self, session):
        with session.lock:
            session.events = ()
            session.vector = None
            session.mem_hash = None

    @torch.no_grad()
    def _rebuild(self, session, events, action):
        session.reserve(action, len(events))
        u = self.memory(self.embedding, [[e.tokens for e in events]])
        session.events = tuple(events)
        session.vector = u.detach().clone()
        session.mem_hash = self.memory_hash()

    @torch.no_grad()
    def observe(self, session, event):
        with session.lock:
            session.check()
            if event is None:
                return self.snapshot(session)
            if not session.valid(event, {(e.source, e.version) for e in session.events}):
                raise PermissionError("unauthorized source or dependency")
            old = next((e for e in session.events if e.source == event.source), None)
            if old is not None:
                if event != old:
                    raise ValueError("new content requires a new authorized version")
                return self.snapshot(session)
            if max(event.tokens) >= self.embedding.num_embeddings:
                raise ValueError("invalid token index")
            before = self.read_state(session)
            session.reserve("READ", 1)
            h = self.memory.encode(self.embedding, [event.tokens])
            session.vector = self.memory.advance(h, before, (1, 0))
            session.events = session.events + (event,)
            session.mem_hash = self.memory_hash()
            return self.snapshot(session)

    def revise(self, session, versions):
        # 增量撤权或替换后，所有直接和传递依赖同时失效。无重建额度时也先失效。
        with session.lock:
            if session.cancelled:
                raise PermissionError("cancelled session")
            if any(v is not None and v <= session.maximum.get(k, 0) for k, v in versions.items()):
                raise ValueError("versions must increase")
            for k, v in versions.items():
                session.versions[k] = v if v is not None else 0
                if v is not None:
                    session.maximum[k] = v
            keep = []
            for e in session.events:
                if session.valid(e, {(r.source, r.version) for r in keep}):
                    keep.append(e)
            if len(keep) != len(session.events):
                self.reset_state(session)
                self._rebuild(session, keep, "REBUILD")

    def read_state(self, session):
        with session.lock:
            session.check()
            if session.vector is None:
                return self.memory.project.weight.new_zeros(1, self.settings.hidden)
            if session.mem_hash != self.memory_hash():
                raise PermissionError("state belongs to another encoder")
            return session.vector.clone()

    def snapshot(self, session):
        with session.lock:
            return Snapshot(
                session.identity,
                session.events,
                tuple(self.read_state(session)[0].tolist()),
                self.memory_hash(),
            )

    def restore(self, session, snapshot):
        with session.lock:
            session.check()
            if (
                snapshot.session_id != session.identity
                or snapshot.mem_hash != self.memory_hash()
                or len({e.source for e in snapshot.events}) != len(snapshot.events)
            ):
                raise PermissionError("wrong session, encoder or duplicated event")
            seen = set()
            for e in snapshot.events:
                if not session.valid(e, seen):
                    raise PermissionError("revoked snapshot")
                seen.add((e.source, e.version))
            # 不信任序列化向量，不恢复旧预算。按当前许可重放后才交换状态。
            session.reserve("RESTORE", len(snapshot.events))
            with torch.no_grad():
                u = self.memory(self.embedding, [[e.tokens for e in snapshot.events]])
            torch.testing.assert_close(u, u.new_tensor([snapshot.vector]), rtol=1e-4, atol=2e-6)
            session.events = snapshot.events
            session.vector = u.detach().clone()
            session.mem_hash = snapshot.mem_hash
            return self.snapshot(session)
