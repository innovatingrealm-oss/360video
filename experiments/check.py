# SPDX-License-Identifier: Apache-2.0
"""CPU-only numerical unit tests. No models, media or dataset."""
import math
import statistics
import unittest
from stripe import choose_offset, strips


def smooth(a, wrap):
    for _ in range(12):
        left, right = (a[-1], a[0]) if wrap else (a[0], a[-1])
        b = [left] + a + [right]
        a = [(b[i] + 2 * b[i+1] + b[i+2]) / 4 for i in range(len(a))]
    return a


def evaluate(frames, offset, halo=3):
    w = len(frames[0])
    errors = []
    for frame in frames:
        target = smooth(frame, True)
        out = [None] * w
        for src, dst in strips(w, 4, offset, halo):
            result = smooth([frame[i] for i in src], False)
            for j, x in enumerate(dst):
                out[x] = result[halo+j]
        errors.extend(abs(x-y) for x, y in zip(out, target))
    return statistics.mean(errors), max(errors)


def benchmark():
    w = 128
    fixed, chosen = [], []
    for phase in range(32):
        frames = [[0.15 * math.sin(6*math.pi*x/w) + float((x-phase-t) % 64 < 10)
                   for x in range(w)] for t in range(8)]
        risk = [max(abs(f[x]-f[x-1]) for f in frames) for x in range(w)]
        fixed.append(evaluate(frames, 0))
        chosen.append(evaluate(frames, choose_offset(risk, 4, 5)))
    for name, results in [('fixed', fixed), ('adaptive', chosen)]:
        print(name, 'MAE', statistics.mean(v[0] for v in results),
              'worst', max(v[1] for v in results))
    print('strict wins', sum(a[0]<b[0] for a,b in zip(chosen,fixed)), '/', len(fixed))


class Tests(unittest.TestCase):
    def test_coverage(self):
        for off in range(32):
            pieces = list(strips(128, 4, off, 3))
            self.assertEqual(sorted(x for _, dst in pieces for x in dst), list(range(128)))
            for src, dst in pieces:
                self.assertEqual(src[3:-3], dst)
                self.assertEqual(len(src), 38)

    def test_exact_with_sufficient_context(self):
        f = [[math.cos(0.2*i) for i in range(128)]]
        for offset in (0, 2, 31):
            self.assertEqual(evaluate(f, offset, 12), (0, 0))

    def test_deterministic(self):
        self.assertEqual(choose_offset([0]*128, 4, 5), 0)
        self.assertGreater(choose_offset([1]+[0]*127, 4, 5), 5)

    def test_bad_inputs(self):
        for r in ([1]*127, [float('nan')]*128, [-1]*128):
            with self.assertRaises(ValueError):
                choose_offset(r, 4, 5)


if __name__ == '__main__':
    benchmark()
    unittest.main()
