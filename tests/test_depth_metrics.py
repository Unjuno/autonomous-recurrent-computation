import json
import unittest
import numpy as np

from research.depth_learning.metrics import transitions, probe


class TestDepthMetrics(unittest.TestCase):
    def test_trajectory(self):
        runs = "1111 1100 1001 1011 0111 0110 0101 0011 0000".split()
        ok = np.array([list(r) for r in runs]).T == "1"
        y = np.arange(len(runs))
        z = np.eye(16)[np.where(ok, y, 15)] * 100
        m = transitions(y, z)
        json.dumps(m, allow_nan=False)
        for pair, counts in (("01", (2, 3, 2, 2)), ("12", (3, 2, 2, 2)),
                             ("23", (4, 2, 1, 2)), ("02", (2, 3, 2, 2))):
            self.assertEqual(tuple(m[k+pair] for k in ("cc","wc","cw","ww")), counts)
            self.assertAlmostEqual(m["net"+pair], m["acc"+pair[1]]-m["acc"+pair[0]])
        self.assertEqual(m["retain02"], 0.5)
        self.assertEqual(m["repair02"], 0.6)
        self.assertEqual([m["stable02"], m["stable03"], m["durable_fix02"],
                          m["durable_fix03"], m["retained_fix023"]], [1, 1, 2, 1, 2])

    def test_zero_denominators_and_shift(self):
        z = np.full((4, 3, 16), 10000.)
        self.assertEqual(transitions([0]*3, z)["bits0"], 4.)
        self.assertIsNone(transitions([0]*3, z)["repair01"])
        self.assertIsNone(transitions([1]*3, z)["retain12"])
        with self.assertRaises(ValueError):
            transitions([0], z)

    def test_readout_exclusion_and_independent_depths(self):
        y = np.arange(8) % 2
        x = np.zeros((4, 8, 14))
        x[:, :, 12] = y
        x[:, :, 13] = 1-y
        x[2, :, 0] = y
        held = x[:, ::-1]
        before = x.copy()
        m = probe(x, y, held, y[::-1])
        np.testing.assert_array_equal(x, before)
        self.assertEqual(m["probe_acc0"], 0.5)
        self.assertEqual(m["probe_r2_1"], 0)
        self.assertEqual(m["probe_acc2"], 1)
        self.assertGreater(m["probe_r2_2"], 0.999)
        self.assertEqual(m["probe_r2_3"], 0)
        self.assertLess(probe(x, y, held, y)["probe_r2_2"], 0)
        json.dumps(m, allow_nan=False)

    def test_training_prior_only(self):
        x = np.zeros((4, 4, 14))
        v = np.ones((4, 2, 14))
        m = probe(x, [0, 0, 0, 1], v, [1, 1])
        self.assertEqual(m["probe_acc0"], 0.)
        self.assertEqual(m["probe_r2_0"], 0.)
        self.assertIsNone(probe(x, [0]*4, v, [0, 0])["probe_r2_0"])

    def test_published_primary_aggregates(self):
        from pathlib import Path
        from research.depth_learning import collect
        folder = Path(collect.__file__).parent
        data = collect.read(folder/'test.csv')
        self.assertEqual(list(collect.report(data)),collect.read(folder/'summary.csv'))
        with self.assertRaises(ValueError):
            collect.validate(data[:-1]+[data[0]])
        pilot = collect.read(folder/'validation.csv')
        self.assertEqual(len(pilot),22)
        best = min((r for r in pilot if r['rule']=='mix'),key=lambda r:r['bits2'])
        self.assertEqual((best['beta'],best['scale']),(7,.1))

    def test_followups(self):
        from pathlib import Path
        from research.depth_learning import followup
        folder = Path(followup.__file__).parent
        pilot = followup.get_rows(folder/'continuation_val.csv')
        best = followup.select(pilot)
        self.assertEqual((best['mode'],best['strength']),('protect',4))
        keep = max((r for r in pilot if r['mode']!='plain' and r['net02']>0),
                   key=lambda r:r['retain02'])
        self.assertEqual((keep['mode'],keep['strength']),('logit',16))
        for filename,modes in [('continuation_test.csv',('start','plain','weighted','protect')),
                               ('stress.csv',('weighted','protect','logit')),
                               ('transfer.csv',('mix','mean','weighted','prefix'))]:
            rows = followup.get_rows(folder/filename)
            cases = [(r['mode'],r['seed']) for r in rows]
            self.assertCountEqual(cases,[(m,s) for m in modes for s in range(1,7)])
            for r in rows:
                for key in ('01','12','02','23'):
                    a,b,c,d = [r[k+key] for k in ('cc','wc','cw','ww')]
                    self.assertEqual(a+b+c+d,8192)
                    self.assertEqual((b-c)/8192,r['net'+key])
                    self.assertEqual(a/(a+c),r['retain'+key])
                    self.assertEqual(b/(b+d),r['repair'+key])
                    self.assertEqual(a+c,8192*r['acc'+key[0]])
                    self.assertEqual(a+b,8192*r['acc'+key[1]])

    def test_prefix_means_and_paired_readout(self):
        from pathlib import Path
        from research.depth_learning import readout
        z = np.random.default_rng(11).normal(size=(4,8,16))
        for j in range(4):
            expected = z[:j+1].mean(0)
            future_changed = z.copy()
            future_changed[j+1:] = 1.e5
            np.testing.assert_allclose(readout.prefix_mean(future_changed)[j],expected)
        rows = readout.get_rows(Path(readout.__file__).with_name('readout.csv'))
        self.assertEqual(len(rows),54)
        lookup = {(r['seed'],r['mode']):r for r in rows}
        self.assertEqual(len(lookup),54)
        for r in rows:
            if r['mode'].endswith('_mean'):
                ref = lookup[r['seed'],r['mode'].replace('_mean','_raw')]
                for k in ('acc0','bits0','probe_r2_0','probe_r2_1','probe_r2_2','probe_r2_3'):
                    self.assertEqual(r[k],ref[k])
            self.assertEqual(r['cc02']+r['cw02']+r['wc02']+r['ww02'],8192)

    def test_probe_sensitivity(self):
        from pathlib import Path
        import csv
        from research.depth_learning import sensitivity
        with Path(sensitivity.__file__).with_name('sensitivity.csv').open() as f:
            rows = list(csv.DictReader(f))
        idx = {(r['seed'],r['rule'],r['decoder']):r for r in rows}
        self.assertEqual(len(idx),36)
        for r in rows:
            self.assertEqual(int(r['fit_n']),16384)
            other = idx[r['seed'],r['rule'],'frozen40']
            for k in ('probe_r2_2','probe_acc2'):
                self.assertEqual(r[k],other[k])
