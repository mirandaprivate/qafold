"""Regression checks for the independent commitment timing experiment."""
import csv
import itertools
from pathlib import Path
import shutil
from statistics import median
import tempfile
import unittest

import verify as v


class CommitReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = v.HERE / 'data'
        cls.jobs = list(v.schedule(v.read(v.HERE / 'params.json')))

    def test_balanced_order(self):
        self.assertEqual(len(self.jobs), 14)
        self.assertEqual(len(set(x[4] for x in self.jobs)), 14)
        blocks = {}
        for trial, key, name, policy, label, argv, env in self.jobs:
            blocks.setdefault(trial, []).append((name, policy))
            self.assertEqual(argv, ['bin/'+name])
            self.assertEqual(env['QA_INPUT_HUGEPAGES'], str(int(policy=='hint')))
            self.assertEqual(env['RAYON_NUM_THREADS'], '32')
            self.assertEqual('QA_COMMIT_TIMING' in env, trial==-1)
            self.assertEqual('QA_OPEN_TIMING' in env, trial==-1)
            if key=='qa64':
                self.assertEqual(env['QAFOLD_COLUMNS'], '64')
            else:
                self.assertEqual(env['LIGERO_NEGATIVE'], str(int(trial==0)))
        for i in range(7):
            self.assertCountEqual(blocks[i], itertools.product(v.PROJECTS,v.POLICIES))
        for i in (1,2,3):
            self.assertEqual(blocks[i+3], blocks[i][::-1])

    def test_reject_mismatched_proof_and_claim(self):
        qa = (self.data / 'current-hint-1.log').read_text()
        lg = (self.data / 'shared-hint-1.log').read_text()
        first = v.measure.measurement_signature('qa64',qa)
        second = v.measure.measurement_signature('lg19',lg)
        cache = {}
        v.measure.bind(cache,'qa64',0,first)
        v.measure.bind(cache,'lg19',0,second)
        self.assertNotEqual(first[1],second[1])
        for k, sig, idx in [('qa64',first,1),('qa64',first,2),('lg19',second,0)]:
            modified = list(sig)
            prefix = 'e' if modified[idx][0]=='f' else 'f'
            modified[idx] = prefix + modified[idx][1:]
            with self.assertRaises(AssertionError):
                v.measure.bind(cache,k,0,tuple(modified))

    def test_reject_wrong_ligero_layout(self):
        s = (self.data / 'shared-hint-1.log').read_text()
        wrong = s.replace('matrix shape: 524288 x 2048', 'matrix shape: 16777216 x 64')
        with self.assertRaises(AssertionError):
            v.measure.measurement_signature('lg19',wrong)

    def test_reject_tampered_samples(self):
        label = 'current-hint-1'
        with tempfile.TemporaryDirectory() as folder:
            dst = Path(folder)
            for suffix in ('.json','.log','.cpu.csv'):
                shutil.copyfile(self.data/(label+suffix),dst/(label+suffix))
            v.audit.receipt(dst,label)
            for suffix in ('.log','.cpu.csv'):
                path = dst/(label+suffix)
                content = path.read_bytes()
                path.write_bytes(content+b' ')
                with self.assertRaises(AssertionError):
                    v.audit.receipt(dst,label)
                path.write_bytes(content)

    def test_total_precedes_aggregation(self):
        with (v.HERE/'trials.csv').open() as f:
            rows = list(csv.DictReader(f))
        with (v.HERE/'summary.csv').open() as f:
            summaries = list(csv.DictReader(f))
        self.assertEqual(len(summaries),2)
        self.assertEqual(len(rows),14)
        for row in summaries:
            trials = [r for r in rows if r['id']==row['id'] and r['policy']==row['policy']
                      and r['warmup']=='0']
            self.assertEqual([int(t['trial']) for t in trials],list(range(1,7)))
            sums = [float(t['commit_s']) + float(t['open_s']) for t in trials]
            released = [s+float(t['additional_release_s']) for s,t in zip(sums,trials)]
            self.assertAlmostEqual(float(row['prover_s']), median(sums), places=10)
            self.assertAlmostEqual(float(row['with_release_s']), median(released), places=10)


if __name__=='__main__':
    unittest.main()
