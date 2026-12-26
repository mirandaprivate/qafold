"""Only adjust Bolt's input dimensions and add post-timing byte counters."""
import json
from pathlib import Path
from observe import sha
base=Path('binary')
def adapt():
    changes={}
    def save(f,original,updated):
        assert updated!=original
        before=sha(f)
        f.write_text(updated)
        changes[str(f)]=[before,sha(f)]
    f=base/'bolt-rs/src/bin/quick_bench.rs'
    original=s=f.read_text()
    assert s.count('single run, 2^30 message elements')==1
    s=s.replace('single run, 2^30 message elements','single run, 2^32 message elements')
    for scheme,fn in [('bolt32','bench_bolt32_with_degree(degree: usize)'),('bolt-xor','bench_bolt_xor()')]:
        pos=s.index('fn '+fn+' {')
        end=s.index('\n}',pos)
        part=s[pos:end]
        assert part.count('let log_m = 23;')==1 and 'let log_n = 7;' in part
        assert part.count('let t_total = t0.elapsed();')==1
        assert 'build_merkle_selected::<BinaryElem32>(&mat);' in part
        part=part.replace('let log_m = 23;', 'let log_m = 25;')
        part+="""
    let bytes = m * n * std::mem::size_of::<BinaryElem32>();
    assert_eq!(bytes, 1usize << 34);
    assert_eq!(rayon::current_num_threads(), 32);
    println!("BOLT16,SCHEME,{bytes},{degree},32,{:.9},{:.9},{:.9},{:.9}",
             t_exp.as_secs_f64(), t_rs.as_secs_f64(), t_merkle.as_secs_f64(), t_total.as_secs_f64());""".replace("SCHEME",scheme)
        s=s[:pos]+part+s[end:]
    save(f,original,s)
    f=base/'binary-hyperfold/src/bin/bench_pcs.rs'
    original=f.read_text()
    marker='if trial >= a.warmup {'
    assert original.count(marker)==2
    s=original.replace(marker,marker+"""
                        assert_eq!(std::mem::size_of_val(&message[..]), 1usize << 34);
                        eprintln!("BINARY16,{},{},{},{},{}", trial-a.warmup,
                            rayon::current_num_threads(), std::mem::size_of_val(&message[..]),
                            cm.size_in_bytes(), bincode::serialized_size(&cm).unwrap());""",1)
    save(f,original,s)
    f=base/'Castor/src/bin/bench_pcs.rs'
    original=f.read_text()
    marker='let input = [witness.len(), witness.len() * W::NUM_BYTES];'
    assert original.count(marker)==1
    s=original.replace(marker,marker+"""
    assert_eq!(input[1], 1usize << 34);
    println!("CASTOR16,{},{}", input[0], input[1]);""")
    save(f,original,s)
    (base/'adapters.json').write_text(json.dumps(changes,indent=2,sort_keys=True)+'\n')

if __name__=='__main__':adapt()
