module ThreadSafetyFixtures
using Mooncake

square(x) = x * x
cubic(x) = x * x * x
sine(x) = sin(x) + x * x
const dynamic_targets = Any[cubic]
dynamic_call(x) = dynamic_targets[1](x)
const nondifferentiable_targets = Any[length]
dynamic_length(x) = x[1]^nondifferentiable_targets[1](x)
@noinline nested_cubic(x) = dynamic_call(x)
type_argument(::Type, x) = x * x

mutable struct StatefulForwardRule
    calls::Int
    entered::Channel{Nothing}
    release::Channel{Nothing}
end
Mooncake._copy(rule::StatefulForwardRule) = StatefulForwardRule(0, rule.entered, rule.release)
function (rule::StatefulForwardRule)(::Mooncake.Dual, x::Mooncake.Dual)
    rule.calls += 1
    put!(rule.entered, nothing)
    take!(rule.release)
    return Mooncake.Dual(Mooncake.primal(x)^3, 3 * Mooncake.primal(x)^2 * Mooncake.tangent(x))
end

end

@test Threads.nthreads() > 1

@testset "concurrent ID creation" begin
    ids = fetch.([Threads.@spawn [Mooncake.ID() for _ in 1:1000] for _ in 1:16])
    @test length(unique(Iterators.flatten(ids))) == 16000
end

@testset "concurrent rule construction" begin
    functions = (ThreadSafetyFixtures.square, ThreadSafetyFixtures.cubic, ThreadSafetyFixtures.sine)
    slopes = (4.0, 12.0, cos(2.0) + 4.0)
    curvatures = (2.0, 12.0, 2.0 - sin(2.0))
    for _ in 1:3
        Mooncake.empty_mooncake_caches!()
        tasks = map(1:12) do index
            Threads.@spawn begin
                function_index = mod1(index, length(functions))
                f = functions[function_index]
                x = 2.0
                reverse_cache = Mooncake.prepare_gradient_cache(f, x)
                primal_value, gradient = Mooncake.value_and_gradient!!(reverse_cache, f, x)
                forward_cache = Mooncake.prepare_derivative_cache(f, x)
                forward_value, derivative = Mooncake.value_and_derivative!!(
                    forward_cache, (f, Mooncake.zero_tangent(f)), (x, 1.0)
                )
                hvp_cache = Mooncake.prepare_hvp_cache(f, x)
                hvp_value, hvp_gradient, hvp = Mooncake.value_and_hvp!!(hvp_cache, f, 1.0, x)
                return primal_value ≈ f(x) && gradient[2] ≈ slopes[function_index] &&
                    forward_value ≈ f(x) && derivative ≈ slopes[function_index] &&
                    hvp_value ≈ f(x) && hvp_gradient ≈ slopes[function_index] &&
                    hvp ≈ curvatures[function_index]
            end
        end
        inspector = Threads.@spawn begin
            sig = Tuple{typeof(ThreadSafetyFixtures.square),Float64}
            Mooncake.empty_mooncake_caches!()
            Mooncake.dual_ir(sig)
            Mooncake.fwd_ir(sig)
            Mooncake.primal_ir(Mooncake.get_interpreter(Mooncake.ReverseMode), sig)
            Mooncake.inspect_ir(ThreadSafetyFixtures.square, 2.0)
            return true
        end
        @test all(fetch, tasks)
        @test fetch(inspector)
    end
end

@testset "cold dynamic rule pools" begin
    for debug_mode in (false, true), target in (ThreadSafetyFixtures.cubic, sin)
        reverse_rule = Mooncake.DynamicDerivedRule(debug_mode, Base.get_world_counter())
        forward_rule = Mooncake.DynamicFRule(debug_mode, Base.get_world_counter())
        count = Threads.nthreads()
        arrived = Channel{Nothing}(count)
        start = Channel{Nothing}(count)
        forward_done = Channel{Nothing}(count)
        finish = Channel{Nothing}(count)
        tasks = map(1:count) do index
            Threads.@spawn begin
                put!(arrived, nothing)
                take!(start)
                x = Float64(index)
                result, pullback = reverse_rule(
                    Mooncake.zero_fcodual(target), Mooncake.zero_fcodual(x)
                )
                forward = forward_rule(Mooncake.zero_dual(target), Mooncake.Dual(x, 1.0))
                put!(forward_done, nothing)
                take!(finish)
                expected = target === sin ? cos(x) : 3x^2
                Mooncake.primal(result) ≈ target(x) &&
                    pullback(1.0)[2] ≈ expected && Mooncake.tangent(forward) ≈ expected
            end
        end
        foreach(_ -> take!(arrived), 1:count)
        foreach(_ -> put!(start, nothing), 1:count)
        @test timedwait(() -> Base.n_avail(forward_done) == count, 60.0) == :ok
        foreach(_ -> put!(finish, nothing), 1:count)
        @test all(fetch, tasks)
    end
end

@testset "warm dynamic rule reuse" begin
    reverse_rule = Mooncake.DynamicDerivedRule(false, Base.get_world_counter())
    forward_rule = Mooncake.DynamicFRule(false, Base.get_world_counter())
    reverse_args = (Mooncake.zero_fcodual(ThreadSafetyFixtures.cubic), Mooncake.zero_fcodual(2.0))
    forward_args = (Mooncake.zero_dual(ThreadSafetyFixtures.cubic), Mooncake.Dual(2.0, 1.0))
    _, pullback = reverse_rule(reverse_args...)
    pullback(1.0)
    forward_rule(forward_args...)
    reverse_pool = only(values(reverse_rule.cache))
    forward_pool = only(values(forward_rule.cache))
    reverse_instance = only(reverse_pool.available)
    @test_throws ErrorException pullback(1.0)
    @test only(reverse_pool.available) === reverse_instance
    @test Mooncake._shared(forward_pool.template)
    @test isempty(forward_pool.available)
    task = nothing
    lock(Mooncake.MOONCAKE_INFERENCE_LOCK)
    try
        task = Threads.@spawn begin
            _, pb = reverse_rule(reverse_args...)
            pb(1.0)
            forward_rule(forward_args...)
        end
        @test timedwait(() -> istaskdone(task), 10.0) == :ok
    finally
        unlock(Mooncake.MOONCAKE_INFERENCE_LOCK)
    end
    fetch(task)
    @test only(reverse_pool.available) === reverse_instance
    @test isempty(forward_pool.available)
    warm_allocations = @allocated begin
        _, pb = reverse_rule(reverse_args...)
        pb(1.0)
        forward_rule(forward_args...)
    end
    @info "Warm dynamic reverse and forward call allocations" bytes=warm_allocations
end

@testset "unshared forward rule pool" begin
    count = Threads.nthreads()
    entered = Channel{Nothing}(count)
    release = Channel{Nothing}(count)
    template = ThreadSafetyFixtures.StatefulForwardRule(0, entered, release)
    pool = Mooncake.DynamicRulePool(template, Any[])
    sig = Tuple{typeof(ThreadSafetyFixtures.cubic),Float64}
    cache = Dict{Any,Any}(sig => pool)
    rule = Mooncake.DynamicFRule(cache, false, Base.get_world_counter())
    args = (Mooncake.zero_dual(ThreadSafetyFixtures.cubic), Mooncake.Dual(2.0, 1.0))
    @test !Mooncake._shared(template)
    tasks = [Threads.@spawn rule(args...) for _ in 1:count]
    @test timedwait(() -> Base.n_avail(entered) == count, 60.0) == :ok
    foreach(_ -> put!(release, nothing), 1:count)
    @test all(task -> Mooncake.tangent(fetch(task)) ≈ 12.0, tasks)
    @test length(pool.available) == count
    @test all(instance -> instance.calls == 1, pool.available)
    instances = copy(pool.available)
    put!(release, nothing)
    @test Mooncake.tangent(rule(args...)) ≈ 12.0
    @test all(instance -> any(candidate -> candidate === instance, pool.available), instances)
    @test sum(instance -> instance.calls, pool.available) == count + 1
end

@testset "dynamic rule cache constructors" begin
    world = Base.get_world_counter()
    for constructor in (Mooncake.DynamicFRule, Mooncake.DynamicDerivedRule)
        cache = Dict{Any,Any}()
        @test constructor(cache, false, world).cache === cache
    end
end

@testset "dynamic HVP" begin
    for f in (ThreadSafetyFixtures.dynamic_call, ThreadSafetyFixtures.nested_cubic)
        cache = Mooncake.prepare_hvp_cache(f, 2.0)
        for _ in 1:2
            primal, gradient, hvp = Mooncake.value_and_hvp!!(cache, f, 1.0, 2.0)
            @test primal ≈ 8.0
            @test gradient ≈ 12.0
            @test hvp ≈ 12.0
        end
    end
    f = ThreadSafetyFixtures.dynamic_length
    x = [2.0, 3.0]
    cache = Mooncake.prepare_hvp_cache(f, x)
    for _ in 1:2
        primal, gradient, hvp = Mooncake.value_and_hvp!!(cache, f, [1.0, 0.0], x)
        @test primal ≈ 4.0
        @test gradient ≈ [4.0, 0.0]
        @test hvp ≈ [2.0, 0.0]
    end
end

@testset "concurrent dynamic HVP" begin
    count = min(Threads.nthreads(), 4)
    f = ThreadSafetyFixtures.dynamic_call
    caches = [Mooncake.prepare_hvp_cache(f, Float64(index)) for index in 1:count]
    arrived = Channel{Nothing}(count)
    start = Channel{Nothing}(count)
    tasks = map(1:count) do index
        Threads.@spawn begin
            put!(arrived, nothing)
            take!(start)
            x = Float64(index)
            primal, gradient, hvp = Mooncake.value_and_hvp!!(caches[index], f, 1.0, x)
            primal ≈ x^3 && gradient ≈ 3x^2 && hvp ≈ 6x
        end
    end
    @test timedwait(() -> Base.n_avail(arrived) == count, 60.0) == :ok
    foreach(_ -> put!(start, nothing), 1:count)
    @test all(fetch, tasks)

    for debug_mode in (false, true), target in (ThreadSafetyFixtures.cubic, sin)
        dynamic_rule = Mooncake.DynamicDerivedRule(debug_mode, Base.get_world_counter())
        ready = Channel{Nothing}(count)
        finish = Channel{Nothing}(count)
        tasks = map(1:count) do index
            Threads.@spawn begin
                x = Float64(index)
                output = Mooncake.frule!!(
                    Mooncake.zero_dual(dynamic_rule),
                    Mooncake.zero_dual(Mooncake.zero_fcodual(target)),
                    Mooncake.zero_dual(Mooncake.zero_fcodual(x)),
                )
                result, pullback = Mooncake.primal(output)
                put!(ready, nothing)
                take!(finish)
                derivative = Mooncake.frule!!(
                    Mooncake.zero_dual(pullback), Mooncake.Dual(1.0, 0.0)
                )
                expected = target === sin ? cos(x) : 3x^2
                Mooncake.primal(result) ≈ target(x) &&
                    Mooncake.primal(derivative)[2] ≈ expected
            end
        end
        @test timedwait(() -> Base.n_avail(ready) == count, 60.0) == :ok
        foreach(_ -> put!(finish, nothing), 1:count)
        @test all(fetch, tasks)
        pool = only(values(dynamic_rule.cache))
        @test length(pool.available) == count
    end
end

@testset "warm dynamic HVP pullback" begin
    dynamic_rule = Mooncake.DynamicDerivedRule(false, Base.get_world_counter())
    function run_pullback()
        output = Mooncake.frule!!(
            Mooncake.zero_dual(dynamic_rule),
            Mooncake.zero_dual(Mooncake.zero_fcodual(ThreadSafetyFixtures.cubic)),
            Mooncake.zero_dual(Mooncake.zero_fcodual(2.0)),
        )
        _, pullback = Mooncake.primal(output)
        derivative = Mooncake.frule!!(Mooncake.zero_dual(pullback), Mooncake.Dual(1.0, 0.0))
        @test_throws ErrorException Mooncake.frule!!(
            Mooncake.zero_dual(pullback), Mooncake.Dual(1.0, 0.0)
        )
        return Mooncake.primal(derivative)[2]
    end
    @test run_pullback() ≈ 12.0
    lock(Mooncake.MOONCAKE_INFERENCE_LOCK)
    try
        task = Threads.@spawn run_pullback()
        @test timedwait(() -> istaskdone(task), 10.0) == :ok
    finally
        unlock(Mooncake.MOONCAKE_INFERENCE_LOCK)
    end
    @test fetch(task) ≈ 12.0
end

@testset "dynamic HVP wrapper types" begin
    dynamic_rule = Mooncake.DynamicDerivedRule(false, Base.get_world_counter())
    type_arguments = (
        Mooncake.CoDual{DataType,Mooncake.NoFData}(Float64, Mooncake.NoFData()),
        Mooncake.CoDual(Float64, Mooncake.NoFData()),
    )
    for type_argument in (type_arguments..., type_arguments...)
        output = Mooncake.frule!!(
            Mooncake.zero_dual(dynamic_rule),
            Mooncake.zero_dual(Mooncake.zero_fcodual(ThreadSafetyFixtures.type_argument)),
            Mooncake.zero_dual(type_argument),
            Mooncake.zero_dual(Mooncake.zero_fcodual(2.0)),
        )
        result, pullback = Mooncake.primal(output)
        @test Mooncake.primal(result) ≈ 4.0
        derivative = Mooncake.frule!!(Mooncake.zero_dual(pullback), Mooncake.Dual(1.0, 0.0))
        @test Mooncake.primal(derivative)[3] ≈ 4.0
    end
    @test length(dynamic_rule.cache) == 2
end

@testset "concurrent dynamic reverse rules" begin
    dynamic_rule = Mooncake.DynamicDerivedRule(false, Base.get_world_counter())
    _, first_pullback = dynamic_rule(
        Mooncake.zero_fcodual(ThreadSafetyFixtures.cubic), Mooncake.zero_fcodual(2.0)
    )
    _, second_pullback = dynamic_rule(
        Mooncake.zero_fcodual(ThreadSafetyFixtures.cubic), Mooncake.zero_fcodual(3.0)
    )
    @test first_pullback(1.0)[2] ≈ 12.0
    @test second_pullback(1.0)[2] ≈ 27.0
    _, sin_pullback = dynamic_rule(Mooncake.zero_fcodual(sin), Mooncake.zero_fcodual(2.0))
    @test sin_pullback(1.0)[2] ≈ cos(2.0)
    tasks = map(1:16) do index
        Threads.@spawn begin
            x = Float64(index)
            result, pullback = dynamic_rule(
                Mooncake.zero_fcodual(ThreadSafetyFixtures.cubic), Mooncake.zero_fcodual(x)
            )
            return Mooncake.primal(result) ≈ x^3 && pullback(1.0)[2] ≈ 3x^2
        end
    end
    @test all(fetch, tasks)
end
