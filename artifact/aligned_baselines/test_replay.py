"""Regression checks on the recorded logs, without editing them or running a prover."""
import unittest

import measure
import report
from stage import read


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        report.configure(report.ROOT)
        cls.params = read(report.HERE/'params.json')
        cls.data = report.HERE/'data'

    def sample(self, name, i=0):
        return (self.data/f'match-{name}-{i}.log').read_text()

    def test_order_and_worker_budget(self):
        blocks = [[] for _ in measure.SEEDS]
        for i, seed, key, tag, cmd, env in measure.schedule(self.params):
            self.assertEqual(seed, measure.SEEDS[i])
            self.assertEqual(env['RAYON_NUM_THREADS'], '32')
            self.assertEqual(env['OMP_NUM_THREADS'], '32')
            self.assertEqual(env['OMP_WAIT_POLICY'], 'PASSIVE')
            self.assertEqual(env['OMP_DYNAMIC'], 'FALSE')
            self.assertEqual(tag, f'match-{key}-{i}')
            blocks[i].append(key)
        for block in blocks:
            self.assertCountEqual(block, measure.CPP)
        for i in range(1, 4):
            self.assertEqual(blocks[i], blocks[i+3][::-1])

    def test_repeated_seeds(self):
        cache={}
        for i,seed,key,tag,cmd,env in measure.schedule(self.params):
            sig=measure.measurement_signature(key,self.sample(key,i))
            measure.bind(cache,key,seed,sig)
            for field in range(4):
                altered=list(sig)
                if field==3:
                    altered[field]+=1
                else:
                    v=altered[field]
                    altered[field]=('0' if v[0]!='0' else '1')+v[1:]
                with self.assertRaises(AssertionError):
                    measure.bind(cache.copy(),key,seed,tuple(altered))

    def test_binary_timing_and_dimensions(self):
        rows,processes=report.collect(self.data)
        self.assertEqual(len(processes),21)
        self.assertEqual(sum(1-r['warmup'] for r in rows),18)
        for r in rows:
            self.assertEqual(r['first_leaf_payload_bytes'],4096 if r['id']=='sf22' else 65536)
            self.assertAlmostEqual(r['commit_s']+r['open_s'],r['prover_s'])
            self.assertEqual(r['top_queries'],2045)

    def test_wrong_trial(self):
        for i,seed,key,tag,cmd,env in measure.schedule(self.params):
            text=self.sample(key,i)
            with self.assertRaises(AssertionError):
                report.parse(key,seed+1,text,cmd,measure.measurement_signature(key,text))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Use Python with assertions enabled.')
    unittest.main()
