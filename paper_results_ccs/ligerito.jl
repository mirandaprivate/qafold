# Ligerito's native combined prover. Never expose an inferred Commit / Open split.
using BinaryFields, Ligerito, Random
function bench(trial)
    threads = Threads.nthreads()
    @assert threads == 32
    setup = @elapsed begin
        pp = Ligerito.hardcoded_config_30(BinaryElem128, BinaryElem128)
        vp = Ligerito.hardcoded_config_30_verifier()
    end
    Random.seed!(0x5eed)
    input = @elapsed poly = rand(BinaryElem128, 1 << 30)
    @assert sizeof(poly) == (1 << 34)
    GC.gc()
    proving = @elapsed proof = prover(pp, poly)
    verifying = @elapsed ok = verifier(vp, proof)
    ok || error("native verification failed")
    println(join(("LIGERITO16",trial,threads,sizeof(poly),setup,input,proving,
                  sizeof(proof),sizeof(proof.initial_ligero_cm),verifying,ok), ','))
    flush(stdout)
    nothing
end
for i in 0:3
    GC.gc()
    bench(i)
end
