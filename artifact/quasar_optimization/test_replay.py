"""Offline checks for the measured PCS pair."""
import re
import statistics
import tempfile
import unittest
from pathlib import Path

import verify
import run
from stage_quasar import HERE, read, materialize, integrity, sha

DATA = HERE/'data'


class TestComparison(unittest.TestCase):
    def test_schedule(self):
        rows = list(run.schedule(read(DATA/'params.json')))
        self.assertEqual(len(rows), 14)
        for trial in range(7):
            order = [name for t,name,*_ in rows if t==trial]
            self.assertCountEqual(order, list(verify.NAMES))
            for t,name,label,argv,env in rows[trial*2:trial*2+2]:
                meta = read(DATA/(label+'.json'))
                self.assertEqual((argv,env), (meta['argv'],meta['env']))
                self.assertEqual(t,trial)
        self.assertEqual(sum(rows[2*i][1]=='quasar' for i in range(1,7)),3)

    def test_native_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            staged = materialize(Path(tmp))
            native = Path(tmp)/'native'
            files = {p.relative_to(native).as_posix():sha(p) for p in native.rglob('*') if p.is_file()}
            self.assertEqual(staged['projects'], {'native':integrity.fingerprint(files)})
            self.assertEqual({'native':integrity.benchmark_receipt(files)}, read(DATA/'sources.json')['projects'])
            for name in ('experiment_quasar.rs','experiment_qafold_short_nonacc.rs'):
                changed = dict(files)
                changed['brakefold/bench/'+name] = '0'*64
                with self.assertRaises(ValueError):
                    integrity.benchmark_receipt(changed)

    def test_backend(self):
        log = (DATA/'quasar-1.log').read_text()
        verify.check_parallel(log)
        for key in ('standard_encoding','inline_batched','basefold_rounds=parallel',
                    'basefold_verify=standard','precomputed=false'):
            with self.assertRaises(AssertionError):
                verify.check_parallel(log.replace(key,'changed'))

    def test_opening_profile_excludes_setup_and_requires_original_encoding(self):
        parts = re.findall(r'^\[quasar\] section=(\w+) stage=(\w+) seconds=([\d.]+)$',
                           (DATA / 'quasar-0.log').read_text(), re.M)
        profile = verify.opening_profile(parts)
        for phase in ('encode', 'merkle'):
            seconds = [float(x) for section, stage, x in parts if (section, stage)==('bf_commit',phase)]
            self.assertEqual(len(seconds), 6)
            self.assertAlmostEqual(profile[phase], sum(seconds[1:]))
        with self.assertRaises(AssertionError):
            verify.opening_profile(parts[1:])
        with self.assertRaises(AssertionError):
            verify.opening_profile([(s, 'invalid' if s == 'bf_encode' else k, v) for s,k,v in parts])

    def test_changes_to_the_wire_record_fail(self):
        for field, value in (('bytes', 10418279), ('sha256','0'*64)):
            record = read(DATA/'wire.json')
            record[field] = value
            with self.assertRaises(AssertionError):
                verify.validate_wire(record)

    def test_logs_bind_the_hash_suite_and_mode(self):
        for key in verify.NAMES:
            log = (DATA / (key + '-1.log')).read_text()
            run.signature(key, log)
            with self.assertRaises(AssertionError):
                run.signature(key, log.replace('hash_suite=blake3', 'hash_suite=blake2s'))
            if key == 'qafold':
                continue
            for change in (('basefold=blake3', 'basefold=blake2s'),
                           ('verified=true', 'verified=false'),
                           ('actual_rayon_workers=32', 'actual_rayon_workers=16'),
                           ('bytes=10418280', 'bytes=10418281')):
                # Missing or duplicated receipt fields fail tuple unpacking.
                with self.assertRaises((AssertionError, ValueError)):
                    run.signature(key, log.replace(*change))
            with self.assertRaises(AssertionError):
                run.signature(key, log.replace('precomputed=false', 'precomputed=true'))
            with self.assertRaises(AssertionError):
                run.signature('quasar', log.replace('panels_avx512ifma', 'unknown'))

    def test_median_of_sums_excludes_warmups(self):
        trials = []
        commits = [99, 5, 6, 3, 4, 1, 2]
        opens = [99, 2, 1, 1, 6, 2, 9]
        for key in verify.NAMES:
            for trial, (c, o) in enumerate(zip(commits, opens)):
                row = dict.fromkeys(verify.FIELDS, 1)
                row.update(id=key, trial=trial, warmup=int(trial == 0), proof_bytes=2**20,
                           commit_s=c, open_s=o, prover_s=c + o)
                trials.append(row)
        rows, pairs = verify.summarize(trials)
        self.assertEqual(len(pairs), 6)
        for row in rows:
            self.assertEqual(row['prover_s'], statistics.median([7, 7, 4, 10, 3, 11]))
            self.assertNotEqual(row['prover_s'], row['commit_s'] + row['open_s'])
            self.assertEqual(row['max_s'], 11)


if __name__ == '__main__':
    unittest.main()
