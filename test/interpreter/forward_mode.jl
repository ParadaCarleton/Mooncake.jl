function foo(x)
    y = 0.0
    try
        if x > 0
            error("")
        end
        y = x
    catch
        y = 2x
    end
    return y
end

# `y` is undefined at `try` entry, so the try-entry `UpsilonNode` for `y` has no value.
function undef_at_try_entry(x)
    local y
    try
        y = 2x
        x > 0 && error("")
    catch
    end
    return y
end

# The catch block reads the caught exception through an `Expr(:the_exception)`.
# Two exception types keep inference from folding the `isa` check.
function read_caught_exception(x)
    try
        x > 0 && error("")
        x < -10 && throw(DomainError(x))
        return 2x
    catch e
        return e isa ErrorException ? 3x : 4x
    end
end

# Helpers for the world-advance staleness test below (issue #1218).
# `stale_fwd_lazy` uses LazyFRule; `stale_fwd_dyn` uses DynamicFRule.
stale_fwd_inner(x) = Float32(x) * 2.0f0
@noinline stale_fwd_callee(x) = stale_fwd_inner(x)
# Two `:invoke` levels: one for the pinned rebuild, one for the rules that rebuild itself
# constructs, which predicted at the current world until they were given the pinned one.
@noinline stale_fwd_mid(x) = stale_fwd_callee(x)
stale_fwd_lazy(x) = stale_fwd_mid(x)
const STALE_FWD_FNS = Function[stale_fwd_mid]
stale_fwd_dyn(x) = (STALE_FWD_FNS[1])(x)

@noinline refined_fwd_inner(x) =
    sizeof(x) == sizeof(typeof(x)) ? x : Base.inferencebarrier(x)
@noinline refined_fwd_outer(x) = refined_fwd_inner(x)
refined_fwd(x) = refined_fwd_outer(x)

const GC_PRESERVE_OWNERS = Ref((WeakRef(nothing), WeakRef(nothing)))
gc_preserve_storage(x) = @static VERSION >= v"1.11-" ? x.ref.mem : x
function gc_preserve_observe(x)
    GC_PRESERVE_OWNERS[] = (
        WeakRef(gc_preserve_storage(x)), WeakRef(gc_preserve_storage(x))
    )
    return x
end
Mooncake.@is_primitive DefaultCtx ForwardMode Tuple{
    typeof(gc_preserve_observe),Vector{Float64}
}
function Mooncake.frule!!(::Dual{typeof(gc_preserve_observe)}, x::Dual)
    GC_PRESERVE_OWNERS[] = (
        WeakRef(gc_preserve_storage(primal(x))), WeakRef(gc_preserve_storage(tangent(x)))
    )
    return x
end
@noinline function gc_preserve_alive(::Ptr{Float64})
    GC.gc(true)
    return map(w -> w.value !== nothing, GC_PRESERVE_OWNERS[])
end
Mooncake.@zero_derivative DefaultCtx Tuple{typeof(gc_preserve_alive),Ptr{Float64}}
function gc_preserve_probe(x)
    a = gc_preserve_observe(copy(x))
    return GC.@preserve a gc_preserve_alive(pointer(a))
end

# Helpers for the shared-rule tests. `shared_fwd_lazy` reaches its callee through a
# LazyFRule and `shared_fwd_dyn` through a DynamicFRule; neither holds per-call state.
@noinline shared_fwd_inner(x) = sin(x) * x
shared_fwd_lazy(x) = shared_fwd_inner(x)
const SHARED_FWD_FNS = Function[shared_fwd_inner]
shared_fwd_dyn(x) = (SHARED_FWD_FNS[1])(x)

# `stateful_fwd_prim`'s primitive rule counts its calls, so a rule capturing it is unshared.
stateful_fwd_prim(x) = 2x
struct StatefulFRule
    calls::Vector{Int}
end
function (rule::StatefulFRule)(::Dual{typeof(stateful_fwd_prim)}, x::Dual{Float64})
    rule.calls[1] += 1
    return Dual(2 * primal(x), 2 * tangent(x))
end
Mooncake._copy(::StatefulFRule) = StatefulFRule([0])
Mooncake.@is_primitive DefaultCtx ForwardMode Tuple{typeof(stateful_fwd_prim),Float64}
function Mooncake.build_primitive_frule(::Type{<:Tuple{typeof(stateful_fwd_prim),Float64}})
    return StatefulFRule([0])
end
@noinline stateful_fwd_mid(x) = stateful_fwd_prim(x) + 1.0
stateful_fwd_outer(x) = stateful_fwd_mid(x)

# Helpers for the nested forward-mode tests: `f`'s derivative by its prepared inner forward
# `cache`, so an outer forward pass runs `f`'s inner rule and its lazy callee rules.
@noinline nested_fwd_inner(x) = x^3 + sin(x)
nested_fwd_outer(x) = 2 * nested_fwd_inner(x)
nested_fwd_stateful(x) = sin(stateful_fwd_outer(x))
# Memory copies: `push!` grows `v` and `copy` copies it through `unsafe_copyto!` on memory.
nested_fwd_grow(x) = (v=[x]; push!(v, x^2); sum(abs2, copy(v)))
function nested_fwd_pointer_copy(x)
    a, b = [x, x^2], zeros(2)
    GC.@preserve a b unsafe_copyto!(pointer(b), pointer(a), 2)
    return sum(b)
end
# Each primitive frule that copies or fills memory: `copy` and `fill!` on arrays, `deepcopy`.
nested_fwd_copy(x) = sum(abs2, copy([x, x^2]))
nested_fwd_fill(x) = x^2 * sum(fill!(zeros(UInt8, 3), 0x02))
nested_fwd_deepcopy(x) = sum(abs2, deepcopy([x, x^2]))
function nested_fwd_slope(f, x, cache)
    return last(Mooncake.value_and_derivative!!(cache, (f, NoTangent()), (x, 1.0)))
end

@testset "s2s_forward_mode_ad" begin
    @testset "rule return type after normalisation (#1327)" begin
        for x in (1.0f0, 1.0), debug_mode in (false, true)
            rule = build_frule(refined_fwd, x; debug_mode)
            result = rule(zero_dual(refined_fwd), Dual(x, one(x)))
            @test primal(result) === x
            @test tangent(result) === one(x)
        end
    end

    @testset "GC preservation of primal and tangent storage (issue #1303)" begin
        # Observe collection without dereferencing a potentially stale pointer.
        @test gc_preserve_probe([1.0, 2.0]) == (true, true)
        rule = build_frule(gc_preserve_probe, [1.0, 2.0])
        for _ in 1:2
            result = rule(zero_dual(gc_preserve_probe), Dual([1.0, 2.0], [3.0, 4.0]))
            @test primal(result) == (true, true)
            GC.gc(true)
            @test all(w -> w.value === nothing, GC_PRESERVE_OWNERS[])
        end
    end

    test_cases = collect(enumerate(TestResources.generate_test_functions()))
    @testset "$n - $(_typeof((fx)))" for (n, (int_only, pf, _, fx...)) in test_cases
        @info "$n: $(_typeof(fx))"
        rng = Xoshiro(123546)
        mode = ForwardMode
        TestUtils.test_rule(
            rng, fx...; perf_flag=pf, interface_only=int_only, is_primitive=false, mode
        )
    end

    @testset "integration testing for invalid global ref errors" begin
        @static if VERSION > v"1.12-"
            @test_throws(
                Mooncake.UnhandledLanguageFeatureException,
                Mooncake.build_frule(Mooncake.TestResources.non_const_global_ref, 5.0)
            )
        end
    end

    # Try try-catch statements.
    @testset "try-catch" begin
        rng = StableRNG(123)
        perf_flag = :none
        interface_only = false
        is_primitive = false
        mode = ForwardMode
        TestUtils.test_rule(rng, foo, 5.0; perf_flag, interface_only, is_primitive, mode)
    end

    @testset "try-entry upsilon without a value" begin
        stmts = Mooncake.stmt(
            only(Base.code_ircode(undef_at_try_entry, (Float64,)))[1].stmts
        )
        @test any(s -> s isa Core.UpsilonNode && !isdefined(s, :val), stmts)
        @testset "$x" for x in (-1.0, 1.0)
            TestUtils.test_rule(
                StableRNG(123),
                undef_at_try_entry,
                x;
                perf_flag=:none,
                is_primitive=false,
                mode=ForwardMode,
            )
        end
    end

    @testset "caught exception read in the catch block" begin
        stmts = Mooncake.stmt(
            only(Base.code_ircode(read_caught_exception, (Float64,)))[1].stmts
        )
        @test any(s -> Meta.isexpr(s, :the_exception), stmts)
        @testset "$x" for x in (-1.0, 1.0)
            TestUtils.test_rule(
                StableRNG(123),
                read_caught_exception,
                x;
                perf_flag=:none,
                is_primitive=false,
                mode=ForwardMode,
            )
        end
    end

    @testset "capture in ReturnNode regression test" begin
        struct RegTestStruct
            x::Vector{Float64}
            RegTestStruct() = new()
        end
        f(x) = RegTestStruct()
        TestUtils.test_rule(
            StableRNG(123), f, 1.0; perf_flag=:none, is_primitive=false, mode=ForwardMode
        )
    end

    # Both paths must return the build-world result (Float32), not the post-advance
    # (Float64); a lazy rule built at a later world fails to `convert` to its predicted type.
    @testset "stale rule build-world after world advance (issue #1218)" begin
        lazy = Mooncake.build_frule(stale_fwd_lazy, 1.5)
        dyn = Mooncake.build_frule(stale_fwd_dyn, 1.5)
        @eval stale_fwd_inner(x::Float64) = x * 2.0  # advance world; tightens callee's type
        lazy_out = Base.invokelatest(
            lazy, Mooncake.zero_dual(stale_fwd_lazy), Mooncake.Dual(1.5, 1.0)
        )
        dyn_out = Base.invokelatest(
            dyn, Mooncake.zero_dual(stale_fwd_dyn), Mooncake.Dual(1.5, 1.0)
        )
        @test Mooncake.primal(lazy_out) === 3.0f0
        @test Mooncake.primal(dyn_out) === 3.0f0
    end

    @testset "a rule without per-call state is shared" begin
        for f in (shared_fwd_lazy, shared_fwd_dyn), debug_mode in (false, true)
            rule = build_frule(f, 1.5; debug_mode)
            @test Mooncake._shared(rule)
            @test Mooncake._copy(rule) === rule
            # Fetches from the cache share one instance rebased to their world.
            @test build_frule(f, 1.5; debug_mode) === build_frule(f, 1.5; debug_mode)
            xs = collect(range(-2.0, 2.0; length=64))
            serial = map(x -> rule(zero_dual(f), Dual(x, 1.0)), xs)
            tasks = map(x -> Threads.@spawn(rule(zero_dual(f), Dual(x, 1.0))), xs)
            @test map(fetch, tasks) == serial
            @test map(primal, serial) == map(f, xs)
            @test map(tangent, serial) ≈ map(x -> cos(x) * x + sin(x), xs)
        end
    end

    @testset "an unshared rule is reused by single-threaded calls and copied under contention" begin
        rule = build_frule(stateful_fwd_outer, 1.5)
        @test Mooncake._shared(rule)
        lazy = only(filter(c -> c isa Mooncake.LazyFRule, collect(rule.fwd_oc.oc.captures)))
        rule(zero_dual(stateful_fwd_outer), Dual(1.5, 1.0))
        inner = @atomic lazy.rule
        @test !Mooncake._shared(inner)
        @test Mooncake._copy(inner) !== inner
        rule(zero_dual(stateful_fwd_outer), Dual(1.5, 1.0))
        @test (@atomic lazy.rule) === inner
        stateful = only(filter(c -> c isa StatefulFRule, collect(inner.fwd_oc.oc.captures)))
        @test stateful.calls == [2]

        # Take `inner` out, as a concurrent call would: the next call runs on its own copy.
        @test (@atomicreplace lazy.rule inner => nothing).success
        output = rule(zero_dual(stateful_fwd_outer), Dual(1.5, 1.0))
        @test output == Dual(4.0, 2.0)
        @test stateful.calls == [2]
        @test (@atomic lazy.rule) !== inner
        xs = collect(range(-2.0, 2.0; length=64))
        tasks = map(
            x -> Threads.@spawn(rule(zero_dual(stateful_fwd_outer), Dual(x, 1.0))), xs
        )
        @test map(fetch, tasks) == map(x -> Dual(2x + 1.0, 2.0), xs)
    end

    # The outer pass reads the atomic `LazyFRule.rule`, builds an unbuilt inner rule, and
    # takes and puts back an unshared one (`stateful_fwd_mid`) through `replacefield!`.
    # `inner` warms the inner cache by a plain call before or after its tangent exists.
    @testset "nested forward mode, inner $inner" for inner in (:cold, :warm, :warmed_late)
        cases = (
            (nested_fwd_outer, x -> 2 * (3x^2 + cos(x)), x -> 2 * (6x - sin(x))),
            (nested_fwd_stateful, x -> 2cos(2x + 1), x -> -4sin(2x + 1)),
            (nested_fwd_grow, x -> 2x + 4x^3, x -> 2 + 12x^2),
            (nested_fwd_pointer_copy, x -> 1 + 2x, x -> 2.0),
            (nested_fwd_copy, x -> 2x + 4x^3, x -> 2 + 12x^2),
            (nested_fwd_fill, x -> 12x, x -> 12.0),
            (nested_fwd_deepcopy, x -> 2x + 4x^3, x -> 2 + 12x^2),
        )
        @testset "$(nameof(f))" for (f, slope, bend) in cases
            cache = Mooncake.prepare_derivative_cache(f, 0.7)
            inner === :warm && nested_fwd_slope(f, 0.7, cache)
            outer = Mooncake.prepare_derivative_cache(nested_fwd_slope, f, 0.7, cache)
            dcache = zero_tangent(cache)
            inner === :warmed_late && nested_fwd_slope(f, 0.7, cache)
            for x in (0.7, -1.3)
                y, dy = Mooncake.value_and_derivative!!(
                    outer,
                    (nested_fwd_slope, NoTangent()),
                    (f, NoTangent()),
                    (x, 1.0),
                    (cache, dcache),
                )
                @test y ≈ slope(x)
                @test dy ≈ bend(x)
            end
        end
    end

    # A derived rule runs inlined IR, but keeps IR with `frule!!` calls for nested passes.
    @testset "nested forward IR keeps frule!! calls" begin
        rule = Mooncake.build_frule(nested_fwd_grow, 0.7)
        nested = Mooncake.stmt(rule.fwd_oc.ir[].stmts)
        @test !any(node -> Meta.isexpr(node, :foreigncall), nested)
        callee(node) = Meta.isexpr(node, :invoke) ? node.args[2] : node.args[1]
        resolved(f) = f isa GlobalRef ? getglobal(f.mod, f.name) : f
        is_frule(node) =
            Meta.isexpr(node, (:call, :invoke)) &&
            resolved(callee(node)) === Mooncake.frule!!
        @test any(is_frule, nested)
    end
end;
