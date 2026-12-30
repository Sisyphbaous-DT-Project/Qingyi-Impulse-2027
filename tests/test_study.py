# SPDX-License-Identifier: Apache-2.0
"""No external packages, model weights or network required."""

import unittest
from dataclasses import asdict
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qingyi_impulse import StudyController, StudyResult, demo_archive  # noqa: E402
from qingyi_impulse.impulse_rules import choose, values  # noqa: E402


class StudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = StudyController()

    def exercise(self, mode="p1", limit=6):
        example = demo_archive(mode)
        live = {d["handle"]: d["version"] for d in example["index"]["directory"]}
        record = []

        def read(handle, version):
            self.assertEqual(live[handle], version)
            self.assertNotIn(handle, record)
            record.append(handle)
            return example["pages"][handle]

        output = self.engine.run(example["index"], read, live, max_reads=limit)
        self.assertLessEqual(len(record), limit)
        self.assertEqual(record, [step["handle"] for step in output.trace if step["action"] == "READ"])
        return output, live

    def test_affected_only(self):
        a, live = self.exercise("p1")
        b, live_b = self.exercise("p0")
        receipt = a.restore(live)
        self.assertEqual(
            (receipt["claim"]["initial"], receipt["claim"]["D"], receipt["claim"]["gmin"]), (3, -3, 15)
        )
        self.assertEqual(b.restore(live_b)["claim"]["D"], 3)
        self.assertNotEqual(receipt["refs"][1][0], b.restore(live_b)["refs"][1][0])
        for mode in ["missing", "closed", "clash", "stale"]:
            with self.subTest(mode=mode):
                self.assertIsNone(self.exercise(mode)[0].packet)
        self.assertEqual(self.exercise(limit=0)[0].spent, 0)

    def test_cold_restore_and_revocation(self):
        item, live = self.exercise()
        record = StudyResult(**json.loads(json.dumps(asdict(item))))
        independent = record.restore(live)
        key = independent["refs"][0][0]
        booking = record.simulate(live, use=1)
        self.assertEqual(record.resolve(booking, live, arrived=False), "EXPIRED")
        self.assertEqual(record.resolve(booking, live, arrived=True), "SIMULATED_LATER")
        self.assertEqual(record.resolve(booking, live, arrived=True, user_returned=True), "CANCELLED")
        self.assertEqual(record.resolve(booking, live, arrived=True, authorized=False), "CANCELLED")
        with self.assertRaises(PermissionError):
            record.resolve(dict(booking, action="NOW"), live, arrived=True)
        live.pop(key)
        self.assertEqual(record.resolve(booking, live, arrived=True), "CANCELLED")
        with self.assertRaises(PermissionError):
            record.restore(live)

    def test_boundary(self):
        for use, action, p in [(0, "NOW", 33 / 38), (1, "LATER", 125 / 152)]:
            self.assertEqual(choose(p, use)[0], "PRIVATE")
            self.assertEqual(choose(p + 1e-6, use)[0], action)
        self.assertAlmostEqual(sum(max(values(1, k)[0].values()) for k in range(3)) / 3, 26 / 75)


if __name__ == "__main__":
    unittest.main()
