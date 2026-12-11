# ils_alternatives.jl — the ILS of V7sb with alternative designs as independent switches
#
# Protocol: analysis/alternatives/README.md
#
# Switches (AltOpts):
#   win    :fixed  V7sb: k = max(2, round(0.1 n_real)), random position
#          :var    k ~ U[max(2, round(0.05 n_real)), max(2, round(0.20 n_real))], random position
#          :split  the list (dummies excluded) is cut into 10 contiguous blocks of equal
#                  size; perturbations visit the blocks cyclically 1, 2, ..., 10, 1, ...
#   hash   window hashmap: key = set of activities of the window, value = the window
#          order that gave the best complete makespan (after FBI + LS) with that key.
#          A known key with a stored order different from the current one is reused
#          with probability 0.5 instead of a biased rebuild.
#   acc    :noworse  V7sb (accept if not worse)
#          :demon    also accept a worse base if the loss is smaller than the last
#                    improvement of the base (as Arnau et al. 2022); the demon is then reset
#          :sa       also accept a worse base with prob. exp(-d/T), T linear in the
#                    ILS budget from T0 (a 1 % loss accepted with prob. 0.5) to 0
#   vns    0  off (ILS)
#          5  VNS: level m = 5..1; at level m the base is cut into m contiguous blocks and
#             every block is rebuilt (biased) + FBI + LS in turn; a strict improvement
#             returns to m = nmax, no improvement on the whole level moves to m - 1;
#             m = 1 rebuilds the whole list (reset), accepted by the acceptance rule,
#             and returns to m = nmax
#          10 the same from m = 10 (our variant: first level with the V7 window size)
#   vhash  one window hashmap per VNS level (needs vns > 0)
#
# B (all switches off) reproduces V7sb run for run (checked against analysis/v7/data).

Base.@kwdef struct AltOpts
    win::Symbol = :fixed
    wlo::Float64 = 0.05          # W: window size range, fraction of n_real
    whi::Float64 = 0.20
    nsplit::Int = 10             # SP: number of blocks
    hash::Bool = false
    hprob::Float64 = 0.5         # H: probability of reusing a known window
    acc::Symbol = :noworse
    demon_le::Bool = false       # D: accept d <= demon instead of d < demon
    sa_loss::Float64 = 0.01      # SA: T0 such that this relative loss is accepted with prob. 0.5
    vns::Int = 0                 # VNS: first (largest n) level
    vmin::Int = 1                # VNS: last level; 1 = whole-list reset, 2 = no reset
    vhash::Bool = false
    vbest::Bool = false          # VNS: best improvement over all blocks of a level (random order)
    tie::Int = 0                 # tie-break of equal makespans by the secondary objective of
                                 # Paraskevopoulos et al. (2016, eq. 1): 1 = ILS acceptance, 2 = also in the LS
    vnt::Bool = false            # VNS over neighbourhood TYPES: N1 random insertion moves, N2 V7 window rebuild
end

# Robustness settings (fixed on 08/12/2026, before running them):
#   Wlo  window 2-10 %      Whi  window 10-30 %
#   SP5  5 blocks           SP20 20 blocks
#   Hall reuse a known window always (prob. 1)
#   Dle  demon accepts d <= credit
#   SA01 T0 for a 0.1 % loss   SA05 T0 for a 0.5 % loss
#   Vnr  VNS levels 5..2 (no reset)   V20  VNS levels 20..2 (no reset)
# Alternative interpretations (fixed on 08/12/2026 after the code review, before running them):
#   DA   demon as in Arnau et al. (2022) / _ils_ax!: d < 0 accepted (credit = -d); any d >= 0
#        accepted only if d < credit, then credit = 0 (equal moves use up the credit)
# RCPSP-adapted variants (fixed on 08/12/2026, before running them):
#   T    equal-makespan moves of the ILS are accepted only if the secondary objective
#        f2 = mean_j (F_j - EFT_j) / (EFT_j + 1) does not increase (lexicographic (mk, f2),
#        Paraskevopoulos et al. 2016, eq. 1; EFT_j = CPM earliest finish)
#   TL   T, and the same lexicographic rule inside the insertion LS
#   VN   VNS over neighbourhood types: N1 = k1 = max(2, round(0.05 n_real)) random feasible
#        insertion moves (pert 4), N2 = the V7 biased window rebuild (pert 1, k = 10 %);
#        a strict improvement of the base returns to N1, otherwise N1 -> N2 -> N1
#   VN+T VN with the T acceptance; "strict improvement" is then lexicographic
#   Vbi  VNS 5..1 with best improvement: all blocks of a level evaluated (random order),
#        the best candidate is kept; strict improvement -> level 5, otherwise acceptance
#        rule on the best candidate and level - 1
function alt_opts(arm::AbstractString)
    o = Dict{Symbol,Any}()
    for t in split(arm, "+")
        t == "B"    ? nothing :
        t == "W"    ? (o[:win] = :var) :
        t == "Wlo"  ? (o[:win] = :var; o[:wlo] = 0.02; o[:whi] = 0.10) :
        t == "Whi"  ? (o[:win] = :var; o[:wlo] = 0.10; o[:whi] = 0.30) :
        t == "SP"   ? (o[:win] = :split) :
        t == "SP5"  ? (o[:win] = :split; o[:nsplit] = 5) :
        t == "SP20" ? (o[:win] = :split; o[:nsplit] = 20) :
        t == "H"    ? (o[:hash] = true) :
        t == "Hall" ? (o[:hash] = true; o[:hprob] = 1.0) :
        t == "D"    ? (o[:acc] = :demon) :
        t == "Dle"  ? (o[:acc] = :demon; o[:demon_le] = true) :
        t == "SA"   ? (o[:acc] = :sa) :
        t == "SA01" ? (o[:acc] = :sa; o[:sa_loss] = 0.001) :
        t == "SA05" ? (o[:acc] = :sa; o[:sa_loss] = 0.005) :
        t == "V"    ? (o[:vns] = 5) :
        t == "VH"   ? (o[:vns] = 5; o[:vhash] = true) :
        t == "V10"  ? (o[:vns] = 10) :
        t == "Vnr"  ? (o[:vns] = 5; o[:vmin] = 2) :
        t == "V20"  ? (o[:vns] = 20; o[:vmin] = 2) :
        t == "DA"   ? (o[:acc] = :demon_arnau) :
        t == "Vbi"  ? (o[:vns] = 5; o[:vbest] = true) :
        t == "T"    ? (o[:tie] = 1) :
        t == "TL"   ? (o[:tie] = 2) :
        t == "VN"   ? (o[:vnt] = true) :
        t == "TB"   ? (o[:tie] = -1) :     # test only: the T/VN code path with plain V7 rules (must equal B)
        error("unknown switch $t in arm $arm")
    end
    opts = AltOpts(; o...)
    opts.vns > 0 && opts.win != :fixed && error("$arm: VNS defines its own blocks; W/SP do not apply")
    opts.vns > 0 && opts.hash && error("$arm: use VH for hashmaps inside the VNS")
    return opts
end

# Biased rebuild of base[p0 : p0+kk-1] (same code as _ils_perturb with pert = 1).
function _alt_rebuild(s, base, p0::Int, kk::Int, rng, pol)
    Lc = length(base)
    seg = base[p0:p0+kk-1]
    out = base[1:p0-1]
    placed = falses(Lc)
    for id in out
        placed[id] = true
    end
    rest = copy(seg)
    beta = rand(rng, Float64)
    while !isempty(rest)
        el = [id for id in rest if all(placed[pid] for (pid, _) in s.inputs.tasks[id].predecessors)]
        @assert !isempty(el)
        sort!(el, by = id -> (hybridScore(pol, s.inputs.tasks[id]), id))
        pick = el[getRandomPosition(beta, length(el), rng)]
        push!(out, pick); placed[pick] = true
        deleteat!(rest, findfirst(==(pick), rest))
    end
    append!(out, base[p0+kk:end])
    return out
end

# Blocks of positions 2..Lc-1 cut into m contiguous parts of (almost) equal size.
function _alt_blocks(Lc::Int, m::Int)
    nreal = Lc - 2; m = clamp(m, 1, nreal)
    cuts = [2 + round(Int, b * nreal / m) for b in 0:m]
    return [(cuts[b], cuts[b+1] - cuts[b]) for b in 1:m]      # (p0, kk)
end

# Window candidate, possibly taken from a hashmap. Returns (cand, from_hash, key).
# The random stream is the same as in the first round for hprob = 0.5.
function _alt_candidate(s, base, p0::Int, kk::Int, rng, pol, H, hprob::Float64, cnt)
    if H !== nothing
        key = sort(base[p0:p0+kk-1])
        known = haskey(H, key)
        known && (cnt[:hkey] += 1)
        if known && rand(rng, Float64) < hprob
            stored = H[key][1]
            if stored != base[p0:p0+kk-1]
                cand = vcat(base[1:p0-1], stored, base[p0+kk:end])
                return cand, true, key
            end
            cnt[:hsame] += 1
        end
        return _alt_rebuild(s, base, p0, kk, rng, pol), false, key
    end
    return _alt_rebuild(s, base, p0, kk, rng, pol), false, nothing
end

function _alt_hash_store!(H, key, cand, p0, kk, mk)
    (H === nothing || key === nothing) && return
    if !haskey(H, key) || mk < H[key][2]
        H[key] = (cand[p0:p0+kk-1], mk)
    end
end

# Acceptance of a candidate base. Returns (accept, worse_accepted).
mutable struct AltAcc
    kind::Symbol
    demon::Int
    T0::Float64
    start::Int
    target::Int
    le::Bool
end
function _alt_accept!(A::AltAcc, d::Int, schedules::Int, rng)
    if A.kind == :demon_arnau
        d < 0 && (A.demon = -d; return true, false)
        d < A.demon && (A.demon = 0; return true, d > 0)
        return false, false
    end
    d <= 0 && (d < 0 && (A.demon = -d); return true, false)
    if A.kind == :demon
        if d < A.demon || (A.le && d <= A.demon)
            A.demon = 0; return true, true
        end
    elseif A.kind == :sa
        T = A.T0 * max(0.0, 1.0 - (schedules - A.start) / max(1, A.target - A.start))
        if T > 0 && rand(rng, Float64) < exp(-d / T)
            return true, true
        end
    end
    return false, false
end

# Evaluate one candidate list: decode + FBI + LS. Returns (cur, curmk) or nothing if
# the budget ran out.
function _alt_eval!(s, e, n, gbest, cand, L, target, ft, rng, cnt)
    @assert _order_ok(cand, s.inputs)
    c1 = SCHEDULE_COUNT[]
    mk = decodeOrder!(s.inputs, s.availability_units, cand, ft)
    s.schedules += SCHEDULE_COUNT[] - c1
    s.schedules + 2 <= target || return nothing
    mk2, st2 = _fbi_ft!(s, ft, mk, n)
    cnt[:rec] += _improve!(s, gbest, e, st2, mk2)
    cur, curmk = _order(st2), mk2
    cur, curmk, f = _ils_ls!(s, e, n, gbest, cur, curmk, L, target, ft, rng); cnt[:rec] += f
    return cur, curmk
end

# Diagnostics (no random numbers): per move class [moves, improvements of the base,
# new global records, schedules spent].
function _alt_move!(moves, cls::String, d::Int, rec::Int, sched::Int)
    v = get!(moves, cls, [0, 0, 0, 0])
    v[1] += 1; v[2] += d < 0; v[3] += rec; v[4] += sched
end
alt_moves_str(moves) = join(["$c:$(v[1]):$(v[2]):$(v[3]):$(v[4])" for (c, v) in sort(collect(moves))], ";")

# Copy of v7_ils_run! with ilsmode = 1 and the "w11" grid (= V7sb), plus the switches.
function alt_ils_run!(s, side, target::Int, e::Elite, n::Int, ridx::Int, back::Bool, S::Int, cap::Int,
                        k::Int, L::Int, ilsseed::Int, opts::AltOpts)
    gbest = Ref(Int(s.bestSolution.makespan))
    pols = s.sortPolicies
    since = 0; episodes = 0; used = 0; found = 0
    ils_start = -1; ils_used = 0
    G = length(V7_GRID)
    uses = zeros(Int, G); impr = zeros(Int, G)
    cnt = Dict(:its => 0, :acc => 0, :rec => 0, :hash => 0, :worse => 0, :resets => 0, :lvlup => 0,
               :hkey => 0, :hsame => 0, :credit => 0, :offbest => 0)
    moves = Dict{String,Vector{Int}}()
    while s.schedules < target
        c0 = SCHEDULE_COUNT[]
        beta = rand(s.rng, Float64)
        pol = rand(s.rng, Float64) < s.policyKeepProb ? pols[ridx] : rand(s.rng, pols)
        idx = findfirst(p -> p === pol, pols)
        if back
            sol = MPJ_Heuristic(side.inputs, side.at, beta, side.pols[idx], true, s.rng)
            st0 = _flip(sol, n); mk0 = Int(sol.makespan)
            sol = localSearch(sol, side.inputs, side.au; maxPasses = 1)
            mk = Int(sol.makespan)
            st = mk < mk0 ? _flip(sol, n) : st0
        else
            sol = MPJ_Heuristic(s.inputs, s.availability_times, beta, pol, true, s.rng)
            st0 = _snap(sol, n); mk0 = Int(sol.makespan)
            sol = localSearch(sol, s.inputs, s.availability_units; maxPasses = 1)
            mk = Int(sol.makespan)
            st = mk < mk0 ? _snap(sol, n) : st0
        end
        spent = SCHEDULE_COUNT[] - c0
        s.schedules += spent
        s.iter += 1
        if mk < gbest[]
            gbest[] = mk; ridx = idx; since = 0
            _offer!(e, st, mk)
            push!(s.traj, (iter = s.iter, schedules = s.schedules, makespan = Float64(mk), time = 0.0))
        else
            since += spent
        end
        if since >= S && s.schedules < target
            rng = Xoshiro(ilsseed)
            grid = v7_grid(s.inputs)
            ils_start = s.schedules
            ft = Vector{Int64}(undef, s.inputs.nTasks)
            i0 = sortperm(e.mk)[1]
            base = _order(e.st[i0]); basemk = e.mk[i0]
            if opts.tie != 0 || opts.vnt
                # own initial LS (tracks the schedule of the base for the secondary objective)
                _alt_tie_loop!(s, e, n, gbest, base, basemk, copy(e.st[i0]), L, target, ft, rng, grid,
                                 G, k, opts, cnt, uses, impr, moves)
                ils_used = s.schedules - ils_start
                break
            end
            base, basemk, f = _ils_ls!(s, e, n, gbest, base, basemk, L, target, ft, rng); cnt[:rec] += f
            Lc = length(base); nreal = Lc - 2
            A = AltAcc(opts.acc, 0, opts.sa_loss * basemk / log(2), ils_start, target, opts.demon_le)
            if opts.vns == 0
                _alt_ils_loop!(s, e, n, gbest, base, basemk, L, target, ft, rng, grid, G, k, nreal, Lc,
                                 opts, A, cnt, uses, impr, moves)
            else
                _alt_vns_loop!(s, e, n, gbest, base, basemk, L, target, ft, rng, grid, G, Lc,
                                 opts, A, cnt, uses, impr, moves)
            end
            ils_used = s.schedules - ils_start
            break
        end
    end
    @assert s.schedules <= target + 2
    @assert minimum(e.mk) == gbest[]
    return (s.iter, episodes, used, found, cnt[:its], cnt[:acc], cnt[:rec], ils_start, ils_used,
            s.schedules - target), uses, impr, cnt, moves
end

function _alt_ils_loop!(s, e, n, gbest, base, basemk, L, target, ft, rng, grid, G, k, nreal, Lc,
                          opts, A, cnt, uses, impr, moves)
    H = opts.hash ? Dict{Vector{Int},Tuple{Vector{Int},Int}}() : nothing
    kmin = max(2, round(Int, opts.wlo * nreal)); kmax = max(2, round(Int, opts.whi * nreal))
    blocks = _alt_blocks(Lc, opts.nsplit); b = 0
    while s.schedules + 3 <= target
        cnt[:its] += 1
        s0 = s.schedules; r0 = cnt[:rec]; off = basemk > gbest[]
        j = rand(rng, 1:G)
        if opts.win == :fixed && H === nothing
            cand = _ils_perturb(s, base, 1, k, rng, grid[j])       # exactly V7sb
            p0 = 0; kk = 0; key = nothing; fromh = false; cls = "fixed"
        else
            if opts.win == :fixed
                kk = min(k, Lc - 2); p0 = rand(rng, 2:(Lc - kk))
                cls = "fixed"
            elseif opts.win == :var
                kk = min(rand(rng, kmin:kmax), Lc - 2); p0 = rand(rng, 2:(Lc - kk))
                cls = "w" * lpad(5 * floor(Int, 100 * kk / nreal / 5), 2, "0")
            else
                b = b % length(blocks) + 1; p0, kk = blocks[b]
                cls = "b" * lpad(b, 2, "0")
            end
            cand, fromh, key = _alt_candidate(s, base, p0, kk, rng, grid[j], H, opts.hprob, cnt)
            fromh && (cnt[:hash] += 1)
            H !== nothing && (cls = fromh ? "hash" : "rebuild")
        end
        r = _alt_eval!(s, e, n, gbest, cand, L, target, ft, rng, cnt)
        r === nothing && break
        cur, curmk = r
        off && (cnt[:offbest] += s.schedules - s0)
        _alt_hash_store!(H, key, cand, p0, kk, curmk)
        uses[j] += 1
        d = curmk - basemk
        d < 0 && (impr[j] += 1)
        _alt_move!(moves, cls, d, cnt[:rec] - r0, s.schedules - s0)
        d > 0 && A.kind == :demon && A.demon > 0 && (cnt[:credit] += 1)
        ok, worse = _alt_accept!(A, d, s.schedules, rng)
        if ok
            cnt[:acc] += 1; worse && (cnt[:worse] += 1)
            base, basemk = cur, curmk
        end
    end
end

function _alt_vns_loop!(s, e, n, gbest, base, basemk, L, target, ft, rng, grid, G, Lc,
                          opts, A, cnt, uses, impr, moves)
    nmax = opts.vns
    Hs = Dict(m => Dict{Vector{Int},Tuple{Vector{Int},Int}}() for m in 1:nmax)
    m = nmax
    while s.schedules + 3 <= target
        improved = false
        H = opts.vhash ? Hs[m] : nothing
        if opts.vbest
            bl = _alt_blocks(Lc, m)
            bl = bl[randperm(rng, length(bl))]
            bestc = nothing; bestmk = typemax(Int)
            for (p0, kk) in bl
                s.schedules + 3 <= target || return
                cnt[:its] += 1
                s0 = s.schedules; r0 = cnt[:rec]
                m == 1 && (cnt[:resets] += 1)
                j = rand(rng, 1:G)
                cand = _alt_rebuild(s, base, p0, kk, rng, grid[j])
                r = _alt_eval!(s, e, n, gbest, cand, L, target, ft, rng, cnt)
                r === nothing && return
                cur, curmk = r
                uses[j] += 1
                curmk < basemk && (impr[j] += 1)
                _alt_move!(moves, "n" * lpad(m, 2, "0"), curmk - basemk, cnt[:rec] - r0, s.schedules - s0)
                if curmk < bestmk
                    bestc, bestmk = cur, curmk
                end
            end
            d = bestmk - basemk
            ok, worse = _alt_accept!(A, d, s.schedules, rng)
            if ok
                cnt[:acc] += 1; worse && (cnt[:worse] += 1)
                base, basemk = bestc, bestmk
            end
            if d < 0 || m <= opts.vmin
                m = nmax
            else
                m -= 1; cnt[:lvlup] += 1
            end
            continue
        end
        for (p0, kk) in _alt_blocks(Lc, m)
            s.schedules + 3 <= target || return
            cnt[:its] += 1
            s0 = s.schedules; r0 = cnt[:rec]; off = basemk > gbest[]
            m == 1 && (cnt[:resets] += 1)
            j = rand(rng, 1:G)
            cand, fromh, key = _alt_candidate(s, base, p0, kk, rng, grid[j], H, opts.hprob, cnt)
            fromh && (cnt[:hash] += 1)
            r = _alt_eval!(s, e, n, gbest, cand, L, target, ft, rng, cnt)
            r === nothing && return
            cur, curmk = r
            off && (cnt[:offbest] += s.schedules - s0)
            _alt_hash_store!(H, key, cand, p0, kk, curmk)
            uses[j] += 1
            d = curmk - basemk
            d < 0 && (impr[j] += 1)
            _alt_move!(moves, "n" * lpad(m, 2, "0") * (fromh ? "h" : ""), d, cnt[:rec] - r0, s.schedules - s0)
            d > 0 && A.kind == :demon && A.demon > 0 && (cnt[:credit] += 1)
            ok, worse = _alt_accept!(A, d, s.schedules, rng)
            if ok
                cnt[:acc] += 1; worse && (cnt[:worse] += 1)
                base, basemk = cur, curmk
            end
            if d < 0
                improved = true
                break                       # back to the first level
            end
        end
        if improved || m <= opts.vmin
            m = nmax
        else
            m -= 1; cnt[:lvlup] += 1
        end
    end
end


# ---------------------------------------------------------------------------------------
# RCPSP-adapted variants: tie-break of equal makespans (T, TL) and VNS over neighbourhood
# types (VN). Secondary objective of Paraskevopoulos et al. (2016, eq. 1).
function _alt_eft(inp)
    ef = zeros(Int, length(inp.tasks))
    for t in sort(inp.tasks, by = x -> x.id)
        es = 0
        for (pid, _) in t.predecessors
            @assert pid < t.id
            es = max(es, ef[pid])
        end
        ef[t.id] = es + t.duration
    end
    return ef
end
function _alt_f2(inp, st, eft)
    v = 0.0
    for t in inp.tasks
        v += (st[t.id] + t.duration - eft[t.id]) / (eft[t.id] + 1)
    end
    return v / length(inp.tasks)
end
# lexicographic (mk, f2) comparison: -1 better, 0 equal, 1 worse
_alt_lex(mk, f, bmk, bf) = mk < bmk ? -1 : mk > bmk ? 1 : (f < bf - 1e-12 ? -1 : f > bf + 1e-12 ? 1 : 0)

# Copy of _ils_ls! (extensions.jl) that also returns the schedule of the current list;
# with lex = true an equal-makespan move must not increase f2 (TL).
function _alt_ls_t!(s, e, n, gbest, cur, curmk, curst, L::Int, target::Int, ft, rng, lex::Bool, eft)
    Lc = length(cur); fails = 0; found = 0; idle = 0
    curf = _alt_f2(s.inputs, curst, eft)
    while fails < L && s.schedules + 3 <= target && idle < 50 * L
        where = zeros(Int, Lc)
        for (p, id) in enumerate(cur)
            where[id] = p
        end
        pos = rand(rng, 2:Lc-1)
        lo, hi = _window(cur, pos, s.inputs, where)
        newpos = lo < hi ? rand(rng, lo:hi) : pos
        if newpos == pos
            idle += 1; continue
        end
        idle = 0
        cand = copy(cur)
        id = cand[pos]; deleteat!(cand, pos); insert!(cand, newpos, id)
        c0 = SCHEDULE_COUNT[]
        mk = decodeOrder!(s.inputs, s.availability_units, cand, ft)
        s.schedules += SCHEDULE_COUNT[] - c0
        if mk > curmk
            fails += 1; continue
        end
        mk2, st2 = _fbi_ft!(s, ft, mk, n)
        if lex
            f2 = _alt_f2(s.inputs, st2, eft)
            c = _alt_lex(mk2, f2, curmk, curf)
            if c <= 0
                cur = _order(st2); curmk = mk2; curst = st2; curf = f2
                found += _improve!(s, gbest, e, st2, mk2)
                fails = c < 0 ? 0 : fails + 1
            else
                fails += 1
            end
        elseif mk2 <= curmk
            better = mk2 < curmk
            cur = _order(st2); curmk = mk2; curst = st2
            found += _improve!(s, gbest, e, st2, mk2)
            fails = better ? 0 : fails + 1
        else
            fails += 1
        end
    end
    return cur, curmk, curst, found
end

function _alt_tie_loop!(s, e, n, gbest, base, basemk, basest, L, target, ft, rng, grid, G, k,
                          opts, cnt, uses, impr, moves)
    eft = _alt_eft(s.inputs)
    lex = opts.tie == 2
    base, basemk, basest, f = _alt_ls_t!(s, e, n, gbest, base, basemk, basest, L, target, ft, rng, lex, eft)
    cnt[:rec] += f
    basef = _alt_f2(s.inputs, basest, eft)
    nreal = length(base) - 2
    k1 = max(2, round(Int, 0.05 * nreal))
    nb = 1
    while s.schedules + 3 <= target
        cnt[:its] += 1
        s0 = s.schedules; r0 = cnt[:rec]
        j = rand(rng, 1:G)
        if opts.vnt && nb == 1
            cand = _ils_perturb(s, base, 4, k1, rng, grid[j]); cls = "N1"
        else
            cand = _ils_perturb(s, base, 1, k, rng, grid[j]); cls = opts.vnt ? "N2" : "fixed"
        end
        @assert _order_ok(cand, s.inputs)
        c1 = SCHEDULE_COUNT[]
        mk = decodeOrder!(s.inputs, s.availability_units, cand, ft)
        s.schedules += SCHEDULE_COUNT[] - c1
        s.schedules + 2 <= target || break
        mk2, st2 = _fbi_ft!(s, ft, mk, n)
        cnt[:rec] += _improve!(s, gbest, e, st2, mk2)
        cur, curmk, curst, f = _alt_ls_t!(s, e, n, gbest, _order(st2), mk2, st2, L, target, ft, rng, lex, eft)
        cnt[:rec] += f
        curf = _alt_f2(s.inputs, curst, eft)
        uses[j] += 1
        d = curmk - basemk
        d < 0 && (impr[j] += 1)
        _alt_move!(moves, cls, d, cnt[:rec] - r0, s.schedules - s0)
        c = opts.tie > 0 ? _alt_lex(curmk, curf, basemk, basef) : sign(d)
        if c <= 0
            cnt[:acc] += 1
            base, basemk, basest, basef = cur, curmk, curst, curf
        end
        if opts.vnt
            nb = c < 0 ? 1 : (nb == 1 ? 2 : 1)
        end
    end
end
