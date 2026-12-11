# alternatives_driver.jl — run the arms of ils_alternatives.jl (and V6 / V7sb for reference).
#
#   julia --project=. experiments/alternatives_driver.jl <instance_list> <seeds a:b> <arms,comma> <budget> <out_prefix>
#
# Arms: V6, V7sb (original code), and any "+"-combination of the switches of
# ils_alternatives.jl: B, W, SP, H, D, SA, V, VH, V10 (for example "W+H+D").
# Same start, seeds and parameters as experiments/v7_driver.jl (arm V7sb).
# Output: <out_prefix>_runs.csv and <out_prefix>_traj.csv; the runs file has the
# columns of v7_driver.jl plus hash_reuses, worse_accepted, resets, level_moves and the
# diagnostics hash_key_known, hash_same, demon_credit, sched_off_best and moves
# ("class:moves:improvements:records:schedules;...", see ils_alternatives.jl).

const ALT_REPO = abspath(joinpath(@__DIR__, ".."))
# v7_driver.jl runs main(ARGS) when ARGS is not empty; hide ARGS while including it
# so the frozen V7 file stays unchanged.
const _ALT_ARGS = copy(ARGS); empty!(ARGS)
include(joinpath(ALT_REPO, "experiments", "v7_driver.jl"))      # defines v7_run, write_reversed, v7_feasible
append!(ARGS, _ALT_ARGS)
include(joinpath(ALT_REPO, "experiments", "ils_alternatives.jl"))

function alt_run(inst::String, rev::String, si::Int, arm::String, budget::Int)
    G = length(V7_GRID)
    if arm in ("V6", "V7sb")
        s, e, c, wfix, uses, impr, r0, back = v7_run(inst, rev, si, arm, budget)
        z = Dict(:hash => 0, :worse => 0, :resets => 0, :lvlup => 0, :hkey => 0, :hsame => 0, :credit => 0, :offbest => 0)
        return s, e, c, uses, impr, r0, back, z, Dict{String,Vector{Int}}()
    end
    opts = alt_opts(arm)
    seed = SEEDS[si]; tieseed = 1_000_003 * si + 7; ilsseed = 7919 * seed + 13
    s, side, e, n, ridx, back, tie = v7_gen_start(inst, rev, seed, tieseed, 3, "w11")
    n = Int(n); nreal = n - 2
    k = max(2, round(Int, 0.1 * nreal)); L = max(1, round(Int, 0.5 * n))
    c, uses, impr, cnt, moves = alt_ils_run!(s, side, budget, e, n, Int(ridx), Bool(back), S_STALL, CAP,
                                        k, L, ilsseed, opts)
    return s, e, c, uses, impr, Int(ridx), Bool(back), cnt, moves
end

function alt_main(args)
    list, seedspec, armspec, budgetspec, prefix = args
    insts = filter(!isempty, strip.(readlines(list)))
    a, b = parse.(Int, split(seedspec, ":"))
    arms = String.(split(armspec, ","))
    foreach(x -> x in ("V6", "V7sb") || alt_opts(x), arms)   # fail early on bad arm names
    budget = parse(Int, budgetspec)
    let rev = write_reversed("j30/j301_1.sm")
        for arm in arms
            alt_run("j30/j301_1.sm", rev, 1, arm, 600)
        end
    end
    open(prefix * "_runs.csv", "w") do fr
        open(prefix * "_traj.csv", "w") do ft
            println(fr, "instance,seed_idx,arm,budget,makespan_at_cap,schedules,init_rule,init_back,ils_start,ils_iters,ils_accepted,ils_records,uses,improvements,hash_reuses,worse_accepted,resets,level_moves,hash_key_known,hash_same,demon_credit,sched_off_best,moves,feasible,cpu_s")
            println(ft, "instance,seed_idx,arm,schedules,makespan")
            for (ni, inst) in enumerate(insts)
                rev = write_reversed(String(inst))
                for si in a:b, arm in arms
                    t0 = time()
                    s, e, c, uses, impr, r0, back, cnt, moves = alt_run(String(inst), rev, si, arm, budget)
                    dt = time() - t0
                    rows = [(Int(r.schedules), Int(r.makespan)) for r in s.traj if r.schedules <= budget]
                    atcap = minimum(x[2] for x in rows)
                    i = findfirst(==(atcap), e.mk)
                    ok = i !== nothing && v7_feasible(String(inst), atcap, e.st[i])
                    ok || error("feasibility failure $inst $si $arm")
                    println(fr, join([inst, si, arm, budget, atcap, s.schedules, r0, back, c[8], c[5], c[6], c[7],
                                      join(uses, " "), join(impr, " "), cnt[:hash], cnt[:worse], cnt[:resets],
                                      cnt[:lvlup], cnt[:hkey], cnt[:hsame], cnt[:credit], cnt[:offbest],
                                      alt_moves_str(moves), ok, round(dt, digits = 3)], ","))
                    for (sc, mk) in rows
                        println(ft, "$inst,$si,$arm,$sc,$mk")
                    end
                end
                flush(fr); flush(ft)
                println(stderr, "[alt] $ni/$(length(insts)) $inst")
            end
        end
    end
end

isempty(ARGS) || alt_main(ARGS)
