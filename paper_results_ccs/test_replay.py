"""Small, offline checks. Deliberately alter copies of inputs in temporary directories."""
from pathlib import Path
import csv, json, math, shutil, tempfile, unittest
import audit, ledger, render, project, spin

DATA=audit.ROOT/'data'

class ReplayTests(unittest.TestCase):
    def test_trial_sums(self):
        rows=[dict(commit_s=x,open_s=y,prover_s=x+y) for x,y in ((1,10),(3,1),(2,2))]
        v=audit.stats(rows)
        self.assertEqual(v['prover_s'],4)
        self.assertEqual(v['commit_s']+v['open_s'],4)
        rows[-1].update(commit_s=9,open_s=3,prover_s=12)
        v=audit.stats(rows)
        self.assertEqual(v['prover_s'],11)
        self.assertNotEqual(v['commit_s']+v['open_s'],v['prover_s'])

    def test_equal_input_bytes(self):
        for n in ('qa64','castor','flock','p3-whir','p3-fri','bolt-xor','binary-hyperfold',
                  'binius64','ligerito','blaze','la-clear','spinfold','spin-imt','tensor-binius','bitz'):
            _,w,k=ledger.specs(n)
            self.assertAlmostEqual(w*2**k/2**33,16,places=10,msg=n)
        self.assertEqual(ledger.specs('sift-2')[1:],(64,30))
        self.assertEqual(ledger.specs('whir')[1:],(192,30))

    def test_qa_schedule(self):
        s=(audit.ROOT.parent/'artifact/quasar_optimization/data/qafold-1.log').read_text()
        rows=audit.check_schedule(s)
        self.assertEqual([r['queries'] for r in rows],[488,458,432,128,2])
        self.assertEqual(sum(r['full'] for r in rows),2)
        with self.assertRaises(AssertionError):
            audit.check_schedule(s.replace('queries_top_to_bottom=488/','queries_top_to_bottom=487/'))

    def test_archive(self):
        archived=audit.extract_archive.parse()
        self.assertEqual(len(archived),50)
        for row in archived:
            self.assertAlmostEqual(row['prover_s'],row['commit_s']+row['open_s'],delta=0.00001)
        self.assertEqual(len({r['source'] for r in archived}),44)
        report,detail=project.project(archived,False)
        self.assertNotIn('verifier_ms',report['blaze'])
        for r in detail:
            values=list(map(float,r['fit_values'].split()))
            a,b,h=map(int,r['fit_k'].split())
            self.assertEqual((b-a,h-b),(2,2))
            x=(lambda k:k) if r['abscissa']=='k' else math.log2
            expected=values[-1]*(values[-1]/values[0])**((x(r['target_k'])-x(h))/(x(h)-x(a)))
            self.assertTrue(math.isclose(expected,r['estimate'],rel_tol=1e-12))
            held=values[1]*(values[1]/values[0])**((x(h)-x(b))/(x(b)-x(a)))
            self.assertTrue(math.isclose(held,r['holdout_prediction'],rel_tol=1e-12))
            self.assertEqual(report[r['scheme']]['reps'],0)

    def test_spinfold_two_paths(self):
        import spinfold_audit as sf
        rows,procs,checks=sf.collect(DATA)
        self.assertEqual((len(rows),len(procs),len(checks)),(16,20,28))
        self.assertEqual(sum(d['warmup'] for d in rows),4)
        self.assertEqual({d['log_k'] for d in checks},{14,16,18,20,22,24})
        summary=sf.summarize(rows)
        self.assertEqual(summary['spinfold']['gen_B'],12800)
        self.assertEqual(summary['split24']['gen_B'],15008)
        self.assertEqual(summary['spinfold']['encode_workers'],32)
        self.assertEqual(summary['split24']['encode_workers'],32)
        self.assertEqual(summary['wide24']['encode_workers'],16)
        for profile,k in [('spinfold',22),('direct',22),('split24',24),('wide24',24)]:
            row=summary[profile]
            width=256 if profile=='split24' else 512
            self.assertEqual(row['encode_width_bits'],width)
            self.assertEqual(row['encode_stripes']*width,1 << (37-k))
            self.assertEqual(row['pack_input_s']>0,width==256)
            self.assertEqual(row['leaf_bytes'] * (2<<k), 1<<35)
            self.assertLessEqual(row['prover_min_s'],row['prover_s'])
            self.assertGreaterEqual(row['prover_max_s'],row['prover_s'])
        self.assertTrue(summary['spinfold']['listed_lengths'])
        self.assertTrue(summary['split24']['listed_lengths'])
        self.assertEqual(summary['direct']['gen_B'],0)
        self.assertEqual(summary['spinfold']['rows_B']-summary['split24']['rows_B'],2045*2304)
        self.assertEqual(summary['split24']['aux_rows_B']-summary['spinfold']['aux_rows_B'],2045*256)
        self.assertIn('tab:spinfold',sf.latex_table(summary))
        for d in rows:
            self.assertEqual(d['proof_bytes'],sum(v for k,v in d.items() if k.endswith('_B')))
            self.assertEqual(d['tail_B'],256*1024)
            width={'direct':0,'split24':512,'wide24':512,'spinfold':256}[d['profile']]
            self.assertEqual(d['aux_rows_B'],2045*width)
            if d['profile']=='spinfold':
                self.assertEqual(d['rows_B'],2045*(4096+256+256))
                self.assertEqual(d['u_B'],557568)
        with self.assertRaises(AssertionError):sf.summarize(rows[:-1])

    def test_spinfold_k24_packing(self):
        import spinfold_runs as runner, spinfold_audit as sf, spinfold_layout as layout
        specs = dict(runner.cases())
        for trial in range(4):
            packed, control = [f'{label}-{trial}' for label in ('sf-k24', 'sf-k24-512')]
            d, b = [runner.decode(audit.read(DATA/(tag+'.log')), specs[tag]) for tag in (packed, control)]
            sf.same(d,b,sf.OUTPUT)
            self.assertEqual((d['encode_width_bits'],d['encode_workers'],d['encode_stripes']),(256,32,32))
            self.assertEqual((b['encode_width_bits'],b['encode_workers'],b['encode_stripes']),(512,16,16))
            self.assertEqual(b['pack_input_s'],0)
            self.assertGreater(d['encode_s'],d['pack_input_s'])
            for k,v in [('encode_width_bits',512),('pack_input_s',0),('encode_workers',16),
                        ('encode_stripes',16),('pack_input_s',d['encode_s'])]:
                with self.assertRaises(AssertionError):
                    runner.decode({**d,k:v},specs[packed])
            for k in ('claim','commitment','proof_hash','proof_bytes'):
                with self.assertRaises(AssertionError):sf.same(d,{**b,k:None},sf.OUTPUT)
        test='sf-k24-equal'
        log=audit.read(DATA/(test+'.log'))
        args=dict(layout.cases())[test]
        self.assertEqual(layout.decode(json.dumps(log),args)['root'],audit.read(DATA/'sf-k24-1.log')['commitment'])
        for k,v in [('projections_equal',False),('encode_workers',16),('wide_workers',32),
                    ('encoded_bytes',2**34),('nodes',2**26),('log_k',18)]:
            with self.assertRaises(AssertionError):layout.decode(json.dumps({**log,k:v}),args)

    def test_spinfold_distance_coverage(self):
        import spinfold_audit as sf
        self.assertEqual(sf.run.KS, [22, 18, 14])
        self.assertEqual(sf.run.PREVIOUS, [24, 18, 14])
        self.assertEqual(set(sf.TURBO_BOUNDS), set(range(14, 27, 2)))
        sf.check_distance(sf.TURBO_BOUNDS)
        # The paper rounds the union bound down, without assuming independent setups.
        for schedule, margin in ((sf.run.KS, 5626), (sf.run.PREVIOUS, 5433)):
            failure = sum(2.0 ** (-sf.TURBO_BOUNDS[e][1]) for e in schedule)
            self.assertEqual(math.floor(-math.log2(failure) * 100), margin)
        for ks in (sf.run.KS, sf.run.PREVIOUS, [18, 14]):
            sf.check_distance(ks)
            for k in ks:
                d, margin = sf.TURBO_BOUNDS[k]
                self.assertEqual(d, (2 << k) // 10 + 1)
                self.assertGreater(margin, 52)
        for ks in ([23, 18, 14], [22, 17, 14], [22, 18, 13], [28, 18, 14]):
            with self.assertRaises(ValueError):
                sf.check_distance(ks)
        # 2045 is the first integer meeting this per-row-event target.
        q = sf.run.Q - 1
        self.assertGreaterEqual(96667 ** q << 100, 100000 ** q)

    def test_spinfold_record_binding(self):
        import spinfold_runs as driver, spinfold_audit as sf
        tag,argv=next(driver.cases())
        d=json.loads((DATA/(tag+'.log')).read_text())
        driver.decode(d,argv)
        for k,v in [('trial',1),('log_bits',36),('threads',1),('log_k',[24,16,14]),
                    ('encode_workers',16),('encode_stripes',16),('listed_lengths',False),
                    ('q',2044),('aux_width_bits',[0,1536,1024]),('accepted',False),
                    ('proof_bytes',d['proof_bytes']+1),('prover_s',d['open_s']),
                    ('V',{**d['V'],'gen_B':0})]:
            with self.assertRaises(AssertionError,msg=k):driver.decode({**d,k:v},argv)
        for key in ('commitment','claim'):
            with self.assertRaises(AssertionError):sf.same(d,{**d,key:'00'})
        self.assertEqual(d['log_k'],driver.KS)
        sf.same(d,audit.read(DATA/'spinfold-linear-0.log'))
        with tempfile.TemporaryDirectory() as temp:
            tmp=Path(temp)
            for f in (tag+'.json','spinfold-build.json','spin-build.json'):
                shutil.copyfile(DATA/f,tmp/f)
            sf.check_build(tmp,tag)
            build=tmp/'spinfold-build.json'
            meta=json.loads(build.read_text())
            for k in ('src/reduction.hpp','bench.py'):
                changed={**meta,'sources':{**meta['sources'],k:'0'*64}}
                build.write_text(json.dumps(changed))
                with self.assertRaises(AssertionError):sf.check_build(tmp,tag)
            # A fresh run uses the installed launcher and the same compiled sources.
            meta['sources']['bench.py']=sf.spinfold_sources()['spinfold/bench.py']
            build.write_text(json.dumps(meta))
            sf.check_build(tmp,tag)
            meta['sources']['src/reduction.hpp']='0'*64
            build.write_text(json.dumps(meta))
            with self.assertRaises(AssertionError):sf.check_build(tmp,tag)

    def test_layout_and_projection(self):
        import spinfold_layout as layouts
        p=layouts.check(DATA)
        self.assertEqual(p['physical_cores'],32)
        self.assertEqual(p['tag'],'sf-k24-equal')

    def test_spin_measurements(self):
        trials,procs=spin.collect(DATA)
        cases=spin.summary(trials)
        self.assertEqual((len(trials),len(procs),len(cases)),(8,8,2))
        self.assertEqual(len([d for d in trials if d['warmup']]),2)
        self.assertEqual(len(spin.published()),2)
        self.assertEqual({d['profile'] for d in cases},{'imt','turbo'})
        for d in cases:
            self.assertEqual((d['log_bits'],d['log_k'],d['workers'],d['reps']),(32,16,1,3))
            self.assertGreater(d['author_prover_s'],0)
            self.assertLessEqual(d['lo_s'],d['prover_s'])
            self.assertGreaterEqual(d['hi_s'],d['prover_s'])

    def test_spin_reject_inconsistent_records(self):
        import spin_runs
        tag,argv,w=next(spin_runs.cases())
        d=json.loads((DATA/(tag+'.log')).read_text())
        for key,val in [('workers',32),('queries',2044),('accepted',False),('proof_bytes',d['proof_bytes']+1),
                        ('extra_checks',False),('log_k',18),('trial',2)]:
            with self.assertRaises(AssertionError):
                spin_runs.decode(json.dumps({**d,key:val}),argv,w)
        for key in ['proof_hash','cm_hash','claim']:
            with self.assertRaises(AssertionError):
                spin_runs.compare([d,{**d,'workers':32,key:'0'*len(d[key])}])

    def test_incomplete_or_altered_run(self):
        tag='owned-1'
        self.assertEqual(audit.receipt(DATA,tag)['configured'],32)
        with tempfile.TemporaryDirectory() as temp:
            tmp=Path(temp)
            for suffix in ('.json','.cpu.csv','.log'):
                name=tag+suffix
                shutil.copyfile(DATA/name,tmp/name)
            audit.receipt(tmp,tag)
            file=tmp/(tag+'.json')
            original=json.loads(file.read_text())
            for key,new in [('exit',1),('cpus',[1]),('interleaved',False),('masks',[[16]]),('peak_tasks',1)]:
                file.write_text(json.dumps({**original,key:new}))
                with self.assertRaises(AssertionError,msg=key):
                    audit.receipt(tmp,tag)
            file.write_text(json.dumps(original))
            with (tmp/(tag+'.log')).open('a') as f:f.write('changed\n')
            with self.assertRaises(AssertionError):
                audit.receipt(tmp,tag)
            with self.assertRaises(AssertionError):
                audit.collect(tmp,strict=True)

    def test_build_binding(self):
        with tempfile.TemporaryDirectory() as temp:
            dest=Path(temp)
            for f in ('owned-1.json','native.json','hyperfold-qa.json','machine.txt'):
                shutil.copyfile(DATA/f,dest/f)
            for scheme,tag in (('owned','owned-1'),('hyperfold-qa','hyperfold-qa')):
                audit.check_build(dest,scheme,tag)
                file=dest/(tag+'.json')
                receipt=json.loads(file.read_text())
                receipt['binary_sha256']='0'*64
                file.write_text(json.dumps(receipt))
                with self.assertRaises(AssertionError):audit.check_build(dest,scheme,tag)

    def test_binary_profile(self):
        path=audit.ROOT/'diagnostics/analytic'
        for d,mode,queries in [(path,'Analytic',1281),(DATA,'PrimalDual',2001)]:
            audit.check_build(d,'binary-hyperfold','binary-hyperfold')
            rows=audit.binary_runs.rows('binary-hyperfold',d)
            self.assertEqual(len(rows),3)
            for row in rows:
                self.assertEqual((row['distance_mode'],row['queries']),(mode,queries))
                self.assertEqual(row['native_bytes'],row['cm_bytes']+row['proof_bytes'])

    def test_controls_match(self):
        evidence=set()
        for name in ('owned','b3'):
            log=(DATA/(name+'-1.log')).read_text()
            result=audit.local(log,name,1)
            evidence.add(tuple(result[k] for k in ('claim','cm_hash','proof_hash','proof_bytes')))
        self.assertEqual(len(evidence),1)

    def test_bitz_limit(self):
        import hashlib
        folder=DATA.parent/'limits'
        p=folder/'bitz-37-0.json'
        receipt=json.loads(p.read_text())
        self.assertNotEqual(receipt['exit'],0)
        self.assertEqual(receipt['env']['BITZ_BENCH_SHAPES'],'22:15:1')
        self.assertEqual(receipt['binary_sha256'],json.loads((DATA/'additional.json').read_text())['BitZ-PoC']['executable'])
        for suffix,key in [('.log','log_sha256'),('.cpu.csv','cpu_sha256')]:
            self.assertEqual(hashlib.sha256(p.with_suffix(suffix).read_bytes()).hexdigest(),receipt[key])
        self.assertIn('committed-bit exponent 37, target 100; require m=20..35',p.with_suffix('.log').read_text())
        self.assertFalse(any(DATA.glob('bitz-37-*')))
        self.assertEqual(project.TARGET['bitz'],37)

    def test_sift_receipt(self):
        import rs_runs
        tag='sift-2-0'
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)
            for end in ['.log','.metrics.json']:
                shutil.copyfile(DATA/(tag+end),path/(tag+end))
            r,=rs_runs.decode(tag,path)
            self.assertGreaterEqual(r['plan_bits'],100)
            # Keep the JSON total internally consistent but no longer in accord with stdout.
            summary=path/(tag+'.metrics.json')
            d=json.loads(summary.read_text())
            d['commit_total_ms']+=5
            d['prover_total_ms']+=5
            summary.write_text(json.dumps(d))
            with self.assertRaises(AssertionError):rs_runs.decode(tag,path)

    def test_gust_inputs(self):
        import gust_runs
        measured={}
        for name in audit.GUST:
            for k in (24,26,28):
                prefix=f'{name}-{k}'
                is_binary='binary128' in name
                tags=[prefix+'-'+str(i) for i in range(4)] if is_binary else [prefix]
                rows=[row for tag in tags for row in gust_runs.decode(tag,DATA)]
                self.assertEqual([r['rep'] for r in rows],[0,1,2,3])
                sizes={r['public_parameter_bytes'] for r in rows}
                self.assertEqual(len(sizes),1)
                measured[name,k]=sizes.pop()
                for r in rows:
                    self.assertEqual(r['native_bytes']-r['proof_bytes'],
                                     0 if is_binary else r['cm_bytes'])
                    self.assertGreater(r['verify_hashes'],0)
        self.assertEqual([round(measured['gust-m127-inflated',k]/2**30,1)
                          for k in (24,26,28)],[20.0,20.0,161.0])

    def test_separation(self):
        table,records,procs,levels,anchors,diag=ledger.merged()
        self.assertEqual(list(table),ledger.ORDER)
        self.assertFalse(ledger.PAIRED & table.keys())
        self.assertEqual(len(table),39)
        self.assertEqual(len({d['scheme'] for d in diag}),11)
        self.assertTrue(all(r['measured_k']==r['fit_k'] for r in diag))
        self.assertEqual(len({p['tag'] for p in procs}),len(procs))
        self.assertEqual({r['scheme'] for r in diag},{n for n,r in table.items() if r['status']=='projected'})
        for entry in diag:
            self.assertLess(entry['measured_last_k'],entry['target_k'])
            self.assertEqual(entry['target_k'],table[entry['scheme']]['k'])
        self.assertTrue(all(r['rep']>0 for r in records))
        for r in records:
            if r['origin']=='fresh':
                self.assertGreater(r['input_bytes'],0)
                if r['scheme'] not in ('bolt32','bolt-xor'):
                    self.assertGreater(r['prover_s'],0)
        self.assertIn(r'\label{tab:projection}',render.projection_table(diag))
        for scheme,r in table.items():
            display=render.display(r)
            if r['status']=='projected':
                self.assertEqual(r['reps'],0)
                self.assertIn(r'\dagger',display[5])
                self.assertEqual(display[3:5],['--','--'])
                for value,col in zip(('prover_s','proof_mib','verifier_ms'),display[5:8]):
                    self.assertEqual(r'\dagger' in col,r.get(value) is not None)
                self.assertTrue('to' in display[-1])
                self.assertFalse(any(t['scheme']==scheme and t['k']==r['k'] for t in records))
            else:
                self.assertNotIn(r'\dagger',display[5])
                self.assertGreater(r['reps'],0)
            if scheme.startswith('bolt'):
                self.assertEqual(display[4:8],['--']*4)
if __name__=='__main__':
    if not __debug__:raise SystemExit('Disable -O to run these tests.')
    unittest.main()
