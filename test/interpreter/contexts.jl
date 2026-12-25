module ContextsTestModule

using Mooncake: Mooncake, @is_primitive, DefaultCtx, MinimalCtx

foo(x) = x

@is_primitive DefaultCtx Tuple{typeof(foo),Float64}
@is_primitive MinimalCtx Tuple{typeof(foo),Float32}

struct Doubler{T} end
(::Doubler)(x) = 2x
struct Tripler{T} end
(::Tripler)(x) = 3x
bar(x...) = x

# One declaration for each way to name the function: a concrete type, a type with a free
# parameter, a union, a type object, and a signature that a method parameter holds.
@is_primitive DefaultCtx Tuple{Doubler{Int},Float64}
@is_primitive DefaultCtx Tuple{Tripler,Float64}
@is_primitive MinimalCtx Tuple{Union{typeof(bar),Doubler{Bool}},Float64}
@is_primitive MinimalCtx Mooncake.ReverseMode Tuple{Type{<:Tripler},Vararg}
@is_primitive MinimalCtx Tuple{typeof(bar),P,P} where {P<:Integer}
function Mooncake._is_primitive(
    ::Type{MinimalCtx}, ::Type{<:Mooncake.Mode}, ::Type{T}
) where {T<:Tuple{typeof(bar),String,Vararg}}
    return length(T.parameters) == 3
end

end

@testset "contexts" begin
    @testset "$mode" for mode in [Mooncake.ForwardMode, Mooncake.ReverseMode]
        Tf = typeof(ContextsTestModule.foo)
        world = Base.get_world_counter()

        # If declared a primitive in the DefaultCtx, it ought to be a primitive in this
        # context only. Same for `maybe_primitive`.
        @test Mooncake.is_primitive(DefaultCtx, mode, Tuple{Tf,Float64}, world)
        @test !Mooncake.is_primitive(MinimalCtx, mode, Tuple{Tf,Float64}, world)

        # If something is declared a primitive in the MinimalCtx, it should automatically
        # also be one in the DefaultCtx. Same for `maybe_primitive`.
        @test Mooncake.is_primitive(MinimalCtx, mode, Tuple{Tf,Float32}, world)
        @test Mooncake.is_primitive(DefaultCtx, mode, Tuple{Tf,Float32}, world)

        # A concrete type not directly declared a primitive should be a primitive in none
        # of the contexts. Same for `maybe_primitive`.
        @test !Mooncake.is_primitive(DefaultCtx, mode, Tuple{Tf,Int}, world)
        @test !Mooncake.is_primitive(MinimalCtx, mode, Tuple{Tf,Int}, world)

        # `is_primitive` must also return true for signatures which are supertypes of the
        # declared signature. Note here that `Float64 <: Real` and `Float32 <: Real`.
        @test !Mooncake.is_primitive(DefaultCtx, mode, Tuple{Tf,Real}, world)
        @test !Mooncake.is_primitive(MinimalCtx, mode, Tuple{Tf,Real}, world)
    end

    # An interpreter looks a signature up in its index of declarations first. That must not
    # change any answer.
    @testset "an interpreter's index agrees with dispatch, $mode" for mode in [
        ForwardMode, ReverseMode
    ]
        (; foo, bar, Doubler, Tripler) = ContextsTestModule
        interp = Mooncake.get_interpreter(mode)
        functions = Any[
            typeof(foo),
            typeof(bar),
            Doubler{Int},
            Doubler{Bool},
            Doubler,
            Tripler{Int},
            Tripler,
            Type{Tripler{Int}},
            Type{Tripler},
            Union{typeof(bar),Doubler{Bool}},
            Union{typeof(foo),typeof(bar)},
            Union{Tripler{Int},Tripler{Bool}},
            typeof(sin),
            Type{Int},
            DataType,
            Function,
            Any,
        ]
        arguments = Any[
            (),
            (Float64,),
            (Float32,),
            (Int,),
            (Real,),
            (Int, Int),
            (Int, Bool),
            (String,),
            (String, Int),
            (Vararg{Float64},),
            (Vararg{Any},),
        ]
        signatures = Any[Tuple{F,args...} for F in functions for args in arguments]
        push!(signatures, Tuple{typeof(bar),P,P} where {P<:Integer}, Tuple{Vararg{Any}})
        push!(signatures, Tuple{F,Float64} where {F<:Tripler}, Tuple{})
        answers = map(signatures) do sig
            answer = is_primitive(DefaultCtx, mode, sig, interp.world)
            @test is_primitive(interp, mode, sig) == answer
            return answer
        end
        @test any(answers) && !all(answers)

        # The index spares dispatch where no declaration can cover the signature.
        @test !Mooncake.is_covered(interp.declarations, Tuple{typeof(foo),Int})
        @test Mooncake.is_covered(interp.declarations, Tuple{typeof(foo),Float64})
    end

    @testset "a new declaration reaches the next interpreter" begin
        f = @eval ContextsTestModule later_primitive(x) = x
        sig = Tuple{typeof(f),Float64}
        old = Mooncake.get_interpreter(ReverseMode)
        @test !is_primitive(old, ReverseMode, sig)
        @eval ContextsTestModule @is_primitive DefaultCtx Tuple{
            typeof(later_primitive),Float64
        }
        new = invokelatest(Mooncake.get_interpreter, ReverseMode)
        @test is_primitive(new, ReverseMode, sig)
        @test !is_primitive(old, ReverseMode, sig)
    end

    # `is_primitive` is called once per call-node signature during the AD transform, so
    # specialising on the signature would make compile time scale with their count (#1222).
    @testset "no per-signature specialisation" begin
        nspecialisations(f) =
            sum(methods(f); init=0) do m
                specs = m.specializations
                specs isa Core.MethodInstance ? 1 : count(!isnothing, specs)
            end
        Tf = typeof(ContextsTestModule.foo)
        world = Base.get_world_counter()
        Mooncake.is_primitive(DefaultCtx, Mooncake.ReverseMode, Tuple{Tf,Bool}, world)
        n = nspecialisations(Mooncake.is_primitive)
        for T in (Int8, Int16, Int32, Int64)
            Mooncake.is_primitive(DefaultCtx, Mooncake.ReverseMode, Tuple{Tf,T}, world)
        end
        @test nspecialisations(Mooncake.is_primitive) == n
    end
end
