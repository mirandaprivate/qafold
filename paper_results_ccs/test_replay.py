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
        s=(DATA/'qa64-1.log').read_text()
        rows=audit.check_schedule(s)
        self.assertEqual([r['queries'] for r in rows],[488,458,432,128,2])
        self.assertEqual(sum(r['full'] for r in rows),2)
        with self.assertRaises(AssertionError):
            audit.check_schedule(s.replace('queries_top_to_bottom=488/','queries_top_to_bottom=487/'))

    def test_archive(self):
        archived=audit.extract_archive.parse()
        self.assertEqual(len(archived),68)
        for row in archived:
            self.assertAlmostEqual(row['prover_s'],row['commit_s']+row['open_s'],delta=0.00001)
        self.assertEqual(len({r['source'] for r in archived}),59)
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
        self.assertEqual((len(rows),len(procs),len(checks)),(12,15,30))
        self.assertEqual(sum(d['warmup'] for d in rows),3)
        self.assertEqual({d['log_k'] for d in checks},{14,16,18,20,22,23,24})
        summary=sf.summarize(rows)
        self.assertEqual(summary['spinfold']['gen_B'],15344)
        self.assertEqual(summary['previous']['gen_B'],15008)
        self.assertEqual(summary['spinfold']['encode_workers'],32)
        self.assertEqual(summary['previous']['encode_workers'],16)
        for profile,k in [('spinfold',23),('direct',23),('previous',24)]:
            row=summary[profile]
            self.assertEqual(row['encode_stripes'],row['encode_workers'])
            self.assertEqual(row['leaf_bytes'] * (2<<k), 1<<35)
            self.assertLessEqual(row['prover_min_s'],row['prover_s'])
            self.assertGreaterEqual(row['prover_max_s'],row['prover_s'])
        self.assertFalse(summary['spinfold']['listed_lengths'])
        self.assertTrue(summary['previous']['listed_lengths'])
        self.assertEqual(summary['direct']['gen_B'],0)
        self.assertEqual(summary['spinfold']['rows_B']-summary['previous']['rows_B'],2045*512)
        self.assertEqual(summary['previous']['aux_rows_B']-summary['spinfold']['aux_rows_B'],2045*192)
        self.assertIn('tab:spinfold',sf.latex_table(summary))
        for d in rows:
            self.assertEqual(d['proof_bytes'],sum(v for k,v in d.items() if k.endswith('_B')))
            self.assertEqual(d['tail_B'],256*1024)
            width={'direct':0,'previous':512,'spinfold':320}[d['profile']]
            self.assertEqual(d['aux_rows_B'],2045*width)
            if d['profile']=='spinfold':
                self.assertEqual(d['rows_B'],2045*(2048+512+256))
                self.assertEqual(d['u_B'],303872)
        with self.assertRaises(AssertionError):sf.summarize(rows[:-1])

    def test_spinfold_record_binding(self):
        import spinfold_runs as driver, spinfold_audit as sf
        tag,argv=next(driver.cases())
        d=json.loads((DATA/(tag+'.log')).read_text())
        driver.decode(d,argv)
        for k,v in [('trial',1),('log_bits',36),('threads',1),('log_k',[24,16,14]),
                    ('encode_workers',16),('encode_stripes',16),('listed_lengths',True),
                    ('q',2044),('aux_width_bits',[0,1024,1024]),('accepted',False),
                    ('proof_bytes',d['proof_bytes']+1),('prover_s',d['open_s']),
                    ('V',{**d['V'],'gen_B':0})]:
            with self.assertRaises(AssertionError,msg=k):driver.decode({**d,k:v},argv)
        for key in ('commitment','claim'):
            with self.assertRaises(AssertionError):sf.same(d,{**d,key:'00'})
        turbo=json.loads((DATA/'spin-turbo-37-18-32-0.log').read_text())
        sf.primary_row(d,turbo)
        with self.assertRaises(AssertionError):sf.primary_row(d,{**turbo,'claim':'00'})
        with tempfile.TemporaryDirectory() as temp:
            tmp=Path(temp)
            for f in (tag+'.json','spinfold-build.json','spin-build.json'):
                shutil.copyfile(DATA/f,tmp/f)
            sf.check_build(tmp,tag)
            build=tmp/'spinfold-build.json'
            meta=json.loads(build.read_text())
            meta['sources']['src/reduction.hpp']='0'*64
            build.write_text(json.dumps(meta))
            with self.assertRaises(AssertionError):sf.check_build(tmp,tag)

    def test_matched_turbo_layout(self):
        import layout_audit as matched, spinfold_layout as run
        trials,procs=matched.collect(DATA)
        self.assertEqual((len(trials),len(procs)),(8,10))
        self.assertEqual(sum(d['warmup'] for d in trials),2)
        summary=matched.summary(trials)
        self.assertEqual(set(summary),{'spinfold-k18','spin-turbo-repeat'})
        self.assertEqual(summary['spinfold-k18']['width_bits']//8,65536)
        tag='sf-wide-1'
        d=audit.read(DATA/(tag+'.log'))
        for k,v in [('commitment','00'*32),('claim','00'*16)]:
            with self.assertRaises(AssertionError):
                matched.validate_statement(DATA,{**d,k:v},True)
        argv=dict(run.cases())[tag]
        for k,v in [('log_k',[23,18,14]),('proof_bytes',d['proof_bytes']-1),
                    ('encode_workers',16),('encode_stripes',32),('accepted',False)]:
            with self.assertRaises(AssertionError):run.decode(json.dumps({**d,k:v}),argv)
        equality=audit.read(DATA/'sf-equal.log')
        for k,v in [('equal',False),('root','00'*32),('nodes',2**20),('encoded_bytes',2**34)]:
            with self.assertRaises(AssertionError):
                matched.validate_equivalence(DATA,{**equality,k:v})

    def test_spin_measurements(self):
        trials,procs=spin.collect(DATA)
        cases=spin.summary(trials)
        self.assertEqual((len(trials),len(procs),len(cases)),(48,48,12))
        self.assertEqual(len([d for d in trials if d['warmup']]),12)
        self.assertEqual(sum(1 for d in cases if 'author_bytes' in d),4)
        main=[d for d in cases if d['main_profile']]
        self.assertEqual({r['profile'] for r in main},{'turbo','imt'})
        for d in main:
            self.assertEqual((d['log_bits'],d['log_k'],d['workers'],d['reps']),(37,18,32,3))
            self.assertNotIn('author_bytes',d)
            self.assertGreater(d['proof_bytes'],2**23)
            self.assertGreater(d['with_claim_s'],d['prover_s'])
        self.assertEqual(len(spin.published()),4)
        tables=[block for block in spin.text(cases).split('\n\n') if block.startswith('|')]
        self.assertEqual(len(tables),3)
        for block in tables:
            self.assertEqual(len({line.count('|') for line in block.splitlines()}),1)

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
        tag='qa64-1'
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
            for f in ('qa64-1.json','native.json','hyperfold-qa.json','machine.txt'):
                shutil.copyfile(DATA/f,dest/f)
            for scheme,tag in (('qa64','qa64-1'),('hyperfold-qa','hyperfold-qa')):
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
        for variants in [('owned','direct','b3'),('quasar','qcached')]:
            evidence=set()
            for n in variants:
                log=(DATA/(n+'-1.log')).read_text()
                d=audit.local(log,n,1)
                evidence.add((d['claim'],d['cm_hash'],d['proof_hash'],d['proof_bytes']))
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
        import figure
        for n,label in figure.SHOW:
            if table[n]['status']=='measured':
                self.assertEqual((table[n]['scope'],table[n]['workers'],table[n]['input_gib']),('pcs',32,16))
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
        tex=render.latex_table(table)
        self.assertIn(r'\textbf{Notes.}',tex)
        self.assertLess(tex.index(r'\textbf{Notes.}'),tex.index(r'\end{table*}'))
        self.assertEqual(tex.count(r'\vphantom{1}^{\dagger}'),len(diag))
        self.assertIn('16{,}384',tex)
        self.assertIn(r'2^{37}',tex)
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
