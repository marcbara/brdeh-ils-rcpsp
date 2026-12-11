# Paired timing campaign of V0, V5, V6 and V7sb on one machine (Marc's desktop, 12/2026).
# Same timing contract as scripts/run_campaign.py (final 50k experiment of the paper):
# the CPU and wall times of a run surround reading the instance, the RNG and state
# initialization and the search; a symmetric warm-up before the queue and the
# validation decodings after each run are excluded. The four variants of a block
# (instance, seed) run consecutively in a shuffled order, in one single-threaded
# process pinned (from outside) to one physical core.
#
# usage: julia --project=. --threads=1 --gcthreads=1 experiments/timing_campaign.jl \
#            <instance_list> <shard_k> <n_shards> <seeds a:b> <budget> <out_prefix>
const _TC = copy(ARGS); empty!(ARGS)
include(joinpath(abspath(joinpath(@__DIR__, "..")), "experiments", "v7_driver.jl"))
append!(ARGS, _TC)
using Random
Base.cumulative_compile_timing(true)

const VARIANTS = ["V0", "V5", "V6", "V7sb"]
const QUEUE_SEED = 20261210

# process CPU time in ns (Windows: GetProcessTimes, 100 ns units; Linux: CLOCK_PROCESS_CPUTIME_ID)
function proc_cpu_ns()
    if Sys.iswindows()
        h = ccall((:GetCurrentProcess, "kernel32"), stdcall, Ptr{Cvoid}, ())
        c = Ref{UInt64}(0); x = Ref{UInt64}(0); k = Ref{UInt64}(0); u = Ref{UInt64}(0)
        ok = ccall((:GetProcessTimes, "kernel32"), stdcall, Cint,
                   (Ptr{Cvoid}, Ref{UInt64}, Ref{UInt64}, Ref{UInt64}, Ref{UInt64}), h, c, x, k, u)
        ok == 0 && error("GetProcessTimes failed")
        return Int64(k[] + u[]) * 100
    else
        ts = Ref{NTuple{2, Int64}}((0, 0))
        ccall(:clock_gettime, Cint, (Cint, Ptr{NTuple{2, Int64}}), 2, ts)
        return ts[][1] * 1_000_000_000 + ts[][2]
    end
end

# one run; returns (state, elite-or-nothing, counters)
function run_variant(var::String, inst::String, rev, si::Int, budget::Int)
    if var == "V0"
        s = ado_start(inst, SEEDS[si], true, 1, 0.8)
        ado_advance!(s, budget - s.schedules)
        return s, nothing, Int[]
    elseif var == "V5"
        seed = SEEDS[si]
        s, side, e, n, ridx, back, tie = ado_gen_start(inst, rev, seed, 1_000_003 * si + 7, 3, "hyb")
        c = ado_ils_run!(s, side, budget, e, Int(n), Int(ridx), Bool(back), S_STALL, CAP, 0, 0, 0,
                         7919 * seed + 13, 1)
        return s, e, [Int(x) for x in c]
    elseif var == "V6" || var == "V7sb"
        s, e, c = v7_run(inst, rev, si, var, budget)
        return s, e, [Int(x) for x in c]
    end
    error("unknown variant $var")
end

atcap(s, budget) = minimum(Int(p.makespan) for p in s.traj if p.schedules <= budget)

function timed_run(var, inst, si, budget)
    rev = var == "V0" ? nothing : write_reversed(inst)
    b0 = SCHEDULE_COUNT[]
    gc0 = Base.gc_time_ns(); comp0 = Base.cumulative_compile_time_ns()[1]
    c0 = proc_cpu_ns(); w0 = time_ns()
    s, e, cnt = run_variant(var, inst, rev, si, budget)
    wall = time_ns() - w0; cpu = proc_cpu_ns() - c0
    gc = Base.gc_time_ns() - gc0; comp = Base.cumulative_compile_time_ns()[1] - comp0
    actual = SCHEDULE_COUNT[] - b0
    mk = atcap(s, budget)
    # validation (not timed)
    vb = SCHEDULE_COUNT[]
    vm, vs = var == "V0" ? ado_state_starts_at(s, mk) : ado_elite_starts_at(e, mk)
    vsgs = SCHEDULE_COUNT[] - vb
    feas = Int(vm) == mk && v7_feasible(inst, mk, collect(Int, vs))
    return (charged = Int(s.schedules), actual = actual, validation = vsgs, mk = mk,
            cpu = cpu, wall = Int64(wall), gc = Int64(gc), comp = Int64(comp), feas = feas,
            c2 = length(cnt) >= 2 ? cnt[2] : -1)
end

function main_tc(args)
    list, k, P, seedspec, budget, prefix = args
    k = parse(Int, k); P = parse(Int, P); budget = parse(Int, budget)
    a, b = parse.(Int, split(seedspec, ":")); seeds = collect(a:b)
    insts = String.(filter(!isempty, strip.(readlines(list))))
    mine = [insts[i] for i in eachindex(insts) if (i - 1) % P == k]
    blocks = [(i, s) for i in mine for s in seeds]
    shuffle!(Xoshiro(QUEUE_SEED + k), blocks)
    out = prefix * "_s$(k).csv"
    done = Set{Tuple{String, Int, String}}()
    if isfile(out)
        for l in readlines(out)[2:end]
            f = split(l, ","); push!(done, (String(f[2]), parse(Int, f[3]), String(f[4])))
        end
    end
    # symmetric warm-up (excluded): first instance of each set in this shard, every variant
    wl = open(prefix * "_s$(k)_warmup.txt", "a")
    for set in ("j30", "j60", "j120")
        i = findfirst(x -> startswith(x, set * "/"), mine)
        i === nothing && continue
        for v in VARIANTS
            r = timed_run(v, mine[i], 1, 2000)
            println(wl, "$(mine[i]),$v,$(r.wall),$(r.comp)")
        end
    end
    println(wl, "runtime threads=$(Threads.nthreads()) gcthreads=$(Threads.ngcthreads()) julia=$(VERSION) cpu=$(Sys.cpu_info()[1].model)")
    close(wl)
    newfile = !isfile(out)
    io = open(out, "a")
    newfile && println(io, "order,instance,seed_idx,variant,charged,actual,validation,makespan_at_cap,cpu_ns,wall_ns,gc_ns,compile_ns,feasible,c2")
    order = 0
    for (inst, si) in blocks
        vs = shuffle(Xoshiro(hash((QUEUE_SEED, inst, si))), copy(VARIANTS))
        for v in vs
            order += 1
            (inst, si, v) in done && continue
            r = timed_run(v, inst, si, budget)
            r.feas || error("infeasible $inst $si $v")
            println(io, "$order,$inst,$si,$v,$(r.charged),$(r.actual),$(r.validation),$(r.mk),$(r.cpu),$(r.wall),$(r.gc),$(r.comp),$(r.feas),$(r.c2)")
            flush(io)
        end
    end
    close(io)
    open(prefix * "_s$(k)_DONE.txt", "w") do f; println(f, "done"); end
end
main_tc(ARGS)
