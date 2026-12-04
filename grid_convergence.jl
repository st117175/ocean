# Independent LES grid-sensitivity experiment (Oceananigans + JLD2).
# Run: julia --threads=auto --project grid_convergence.jl debug
#      julia --threads=auto --project grid_convergence.jl study
#      julia --threads=auto --project grid_convergence.jl fine
#      julia --threads=auto --project grid_convergence.jl compare
# Default output interval: 30 s. Detailed legacy diagnostics are kept for L1–L4 time-study directories.
# CPU by default. From Julia, use run_case(...; architecture=GPU()) if configured.
using Oceananigans
using Oceananigans.TurbulenceClosures: AnisotropicMinimumDissipation, ScalarDiffusivity
using Oceananigans.Fields: interior
using Statistics, Random, JLD2, Printf

const H = 2.0
const Lx = 4.0
const Ly = 4.0
const h0 = 0.5
const ρ0 = 1026.0
const CP = 3990.0
const α = 2e-4
const β = 7.5e-4
const g = 9.81
const νmol = 1e-6
const κT = 1.4e-7
const κS = 1.5e-9
const T0 = 20.0
const S0 = 35.0
const Tz = 0.10
const Sz = -0.02
const N2 = g * (α*Tz - β*Sz)
const OUT = joinpath(@__DIR__, "grid_study")
const GRIDS = (32, 64, 128, 256) # Nx=Ny=n, Nz=n÷2
const CASES = ((name="convection", Q=100.0, τ=0.0),
               (name="mixed", Q=100.0, τ=0.00850),
               (name="shear", Q=0.0, τ=0.0340))

# Same continuous perturbation on all meshes (no grid-scale white noise).
function initial_temperature(seed)
    rng = MersenneTwister(seed)
    modes = [(a,b,rand(rng)*2π,rand(rng)*2π) for a in 1:4 for b in 1:4]
    return (x,y,z) -> T0 + Tz*min(z+h0,0.0) +
        1e-3/sqrt(length(modes)) * sin(π*(z+H)/H) *
        sum(sin(2π*a*x/Lx+p)*cos(2π*b*y/Ly+q) for (a,b,p,q) in modes)
end

# Density-threshold MLD: first crossing of b_surface - b(z) = g*Δρ/ρ0.
# Use a small FIXED physical threshold; interpolate between cell centers.
function mixed_depth(b,z; Δρ=0.005)
    target = b[end] - g*Δρ/ρ0
    for k in length(z)-1:-1:1
        if b[k] <= target < b[k+1]
            return -(z[k] + (z[k+1]-z[k])*(target-b[k])/(b[k+1]-b[k]))
        end
    end
    return H # no crossing: threshold extends to bottom
end

hmean(a) = vec(mean(a; dims=(1,2)))
# Convert face velocities to centers, periodic x/y; w includes both walls.
function snapshot(model,z,dz; detailed=false)
    T = Array(interior(model.tracers.T)); S = Array(interior(model.tracers.S))
    uf = Array(interior(model.velocities.u)); vf = Array(interior(model.velocities.v))
    wf = Array(interior(model.velocities.w))
    u = (uf .+ circshift(uf,(-1,0,0)))./2
    v = (vf .+ circshift(vf,(0,-1,0)))./2
    @assert size(wf,3)==length(z)+1 "Unexpected vertical face layout"
    w = (wf[:,:,1:end-1] .+ wf[:,:,2:end])./2
    tm,sm,um,vm,wm = hmean(T),hmean(S),hmean(u),hmean(v),hmean(w)
    anomaly(a,m) = a .- reshape(m,1,1,:)
    up,vp,wp = anomaly(u,um),anomaly(v,vm),anomaly(w,wm)
    e = 0.5 .* hmean(up.^2 .+ vp.^2 .+ wp.^2)
    if !detailed
        return (; T=tm,S=sm,u=um,E=mean(e),Tbulk=mean(tm),Sbulk=mean(sm),Ubulk=mean(um))
    end
    b = g .* (α.*(tm.-T0) .- β.*(sm.-S0))
    # Center-interpolated resolved turbulent fluxes (NOT total fluxes).
    FT = hmean(wp .* anomaly(T,tm)); FS = hmean(wp .* anomaly(S,sm))
    Fu = hmean(wp .* up); Fv = hmean(wp .* vp)
    return (; T=tm,S=sm,u=um,v=vm,w=wm,b,e,FT,FS,Fu,Fv,
             h=mixed_depth(b,z), E=mean(e), Tbulk=mean(tm), Sbulk=mean(sm),
             Ubulk=mean(um), Vbulk=mean(vm), maxw=maximum(abs,w))
end

function run_case(c,n; duration=3600.0, output_dt=30.0, seed=1,
                  architecture=CPU(), outdir=OUT, max_dt=1.0, cfl=0.3,
                  diffusive_cfl=0.1, overwrite=false,
                  detailed=basename(normpath(outdir)) in ("L1","L2","L3","L4"))
    @assert n in GRIDS && duration>0 && output_dt>0
    @assert isapprox(duration/output_dt,round(duration/output_dt))
    mkpath(outdir)
    path=joinpath(outdir,"$(c.name)_n$(n)_seed$(seed).jld2")
    if isfile(path) && !overwrite
        old=JLD2.load(path)
        @assert old["duration"]==duration && old["output_dt"]==output_dt && old["max_dt"]==max_dt && old["cfl"]==cfl && old["diffusive_cfl"]==diffusive_cfl && old["case"]==c "Existing run has different settings; use overwrite=true or another outdir"
        @assert !detailed || haskey(old["profiles"], :FT) "Detailed diagnostics missing; use overwrite=true"
        @info "Using existing run" path
        return path
    end
    nz=n÷2; dz=H/nz; z=collect(range(-H+dz/2,step=dz,length=nz))
    grid=RectilinearGrid(architecture; size=(n,n,nz),
          topology=(Periodic,Periodic,Bounded), x=(0,Lx), y=(0,Ly), z=(-H,0))
    FTtop=c.Q/(ρ0*CP); Futop=-c.τ/ρ0
    bcs=(T=FieldBoundaryConditions(top=FluxBoundaryCondition(FTtop)),
         S=FieldBoundaryConditions(top=FluxBoundaryCondition(0.0)),
         u=FieldBoundaryConditions(top=FluxBoundaryCondition(Futop)),
         v=FieldBoundaryConditions(top=FluxBoundaryCondition(0.0)))
    model=NonhydrostaticModel(grid; tracers=(:T,:S),
        buoyancy=SeawaterBuoyancy(gravitational_acceleration=g,
                     equation_of_state=LinearEquationOfState(thermal_expansion=α, haline_contraction=β)),
        closure=(AnisotropicMinimumDissipation(),ScalarDiffusivity(ν=νmol,κ=(T=κT,S=κS))),
        advection=WENO(), timestepper=:RungeKutta3, boundary_conditions=bcs)
    # Evaluate analytic initial conditions on CPU as GPU closures cannot capture Vector modes.
    Tf=initial_temperature(seed)
    xc=range(Lx/(2n),step=Lx/n,length=n); yc=range(Ly/(2n),step=Ly/n,length=n)
    Ti=[Tf(x,y,zz) for x in xc,y in yc,zz in z]
    Si=[S0+Sz*min(zz+h0,0.0) for x in xc,y in yc,zz in z]
    set!(model,T=Ti,S=Si,u=0.0,v=0.0,w=0.0)
    sim=Simulation(model; Δt=min(0.05,max_dt),stop_time=duration)
    conjure_time_step_wizard!(sim,IterationInterval(1); cfl, diffusive_cfl, max_Δt=max_dt,max_change=1.1,min_change=0.0)
    times=Float64[]; records=NamedTuple[]; dts=Float64[]
    function record!(sim)
        t=Float64(sim.model.clock.time)
        !isempty(times) && isapprox(t,times[end];atol=1e-8,rtol=0) && return nothing
        r=snapshot(model,z,dz; detailed)
        all(isfinite,r.T) && all(isfinite,r.S) && isfinite(r.E) || error("Non-finite diagnostic at t=$t")
        push!(times,t); push!(records,r); push!(dts,Float64(sim.Δt))
        if isapprox(t/60,round(t/60);atol=1e-8)
            @info "LES" case=c.name n t dt=sim.Δt E=r.E
        end
        return nothing
    end
    record!(sim)
    sim.callbacks[:diagnostics]=Callback(record!,TimeInterval(output_dt))
    run!(sim)
    record!(sim)
    @assert length(times)==round(Int,duration/output_dt)+1 "Missing diagnostic times"
    @assert all(isapprox.(times,collect(0:output_dt:duration);atol=1e-6,rtol=0))
    fields=detailed ? (:T,:S,:u,:v,:w,:b,:e,:FT,:FS,:Fu,:Fv) : (:T,:S,:u)
    profiles=Dict(k=>hcat([getproperty(r,k) for r in records]...) for k in fields)
    scalar_keys=detailed ? (:h,:E,:Tbulk,:Sbulk,:Ubulk,:Vbulk,:maxw) : (:E,:Tbulk,:Sbulk,:Ubulk)
    scalar=Dict(k=>[getproperty(r,k) for r in records] for k in scalar_keys)
    # Exact column-budget definition (interval-mean total flux, including numerical effects).
    # Bottom flux zero, dC/dt = -dF/dz. This is NOT a direct AMD flux diagnostic.
    total=Dict{Symbol,Matrix{Float64}}()
    for key in (detailed ? (:T,:S,:u,:v) : (:T,:S))
        p=profiles[key]; tend=diff(p;dims=2)./reshape(diff(times),1,:)
        total[key]=vcat(zeros(1,size(tend,2)),-dz.*cumsum(tend;dims=1))
    end
    heat_error=scalar[:Tbulk].-scalar[:Tbulk][1].+FTtop.*times./H
    salt_error=scalar[:Sbulk].-scalar[:Sbulk][1]
    momentum_error=scalar[:Ubulk].-scalar[:Ubulk][1].+Futop.*times./H
    JLD2.jldsave(path; case=c,n,nz,dz,z,times,dts,profiles,scalar,total,
        seed,duration,output_dt,max_dt,cfl,diffusive_cfl,FTtop,Futop,detailed,
        heat_error,salt_error,momentum_error)
    @info "Saved" path max_heat_error=maximum(abs,heat_error) max_salt_error=maximum(abs,salt_error) max_momentum_error=maximum(abs,momentum_error)
    return path
end

# Conservative vertical restriction of cell-center profiles on nested grids.
function restrict_centers(p,nz)
    r,rem=divrem(size(p,1),nz); @assert rem==0
    return dropdims(mean(reshape(p,r,nz,size(p,2));dims=1);dims=1)
end
function restrict_faces(p,nz)
    r,rem=divrem(size(p,1)-1,nz); @assert rem==0
    return p[1:r:end,:]
end
rms(a)=sqrt(mean(abs2,a))
# Normalize by fixed initial stratification contrasts or fixed forcing scales,
# not by absolute temperature (20 °C) or absolute salinity (35 psu).
function compare_pair(coarse,fine; burn=600.0)
    a=JLD2.load(coarse); b=JLD2.load(fine)
    @assert a["case"]==b["case"] && a["seed"]==b["seed"] && a["times"]==b["times"]
    @assert a["n"]<b["n"]
    t=a["times"]; nz=a["nz"]; idx=findall(>=(burn),t)
    @assert length(idx)>=2 "Not enough samples after burn-in"
    c=a["case"]; B=g*α*c.Q/(ρ0*CP); us=sqrt(abs(c.τ)/ρ0); ws=cbrt(B*h0); U=max(us,ws,1e-8)
    result=Dict{String,Float64}()
    scales=Dict(:T=>abs(Tz)*(H-h0),:S=>abs(Sz)*(H-h0),:u=>U)
    for (k,scale) in scales
        x=a["profiles"][k][:,idx]; y=restrict_centers(b["profiles"][k],nz)[:,idx]
        result["profile_$(k)"]=rms(x-y)/scale
    end
    # Compare interval-mean flux profiles over the post-spin-up window.
    mid=(t[1:end-1]+t[2:end])/2; ii=findall(>=(burn),mid)
    @assert !isempty(ii) "No flux intervals after burn-in"
    for (k,scale) in ((:T,U*scales[:T]),(:S,U*scales[:S]))
        x=a["total"][k][:,ii]; y=restrict_faces(b["total"][k],nz)[:,ii]
        result["total_$(k)"]=rms(mean(x;dims=2)-mean(y;dims=2))/scale
    end
    ea=mean(a["scalar"][:E][idx]); eb=mean(b["scalar"][:E][idx])
    result["E_mean_relative"]=abs(ea-eb)/max(abs(eb),1e-12)
    return result
end

const GRID_TOLERANCES = Dict("profile_T"=>0.05,"profile_S"=>0.05,"profile_u"=>0.05,
    "total_T"=>0.10,"total_S"=>0.10,"E_mean_relative"=>0.10)

function compare_all(;outdir=OUT,seed=1,burn=600.0)
    mkpath(outdir)
    path=joinpath(outdir,"comparison_seed$(seed).csv")
    open(path,"w") do io
        println(io,"case,coarse_n,fine_n,metric,value,tolerance,within_tolerance")
        for c in CASES, (n,m) in zip(GRIDS[1:end-1],GRIDS[2:end])
            a=joinpath(outdir,"$(c.name)_n$(n)_seed$(seed).jld2"); b=joinpath(outdir,"$(c.name)_n$(m)_seed$(seed).jld2")
            isfile(a)&&isfile(b)||continue
            result=compare_pair(a,b;burn)
            for k in sort(collect(keys(result)))
                tol=GRID_TOLERANCES[k]
                println(io,"$(c.name),$n,$m,$k,$(result[k]),$tol,$(result[k]<=tol)")
            end
        end
    end
    @info "Comparison CSV" path
end

function main(mode="debug")
    if mode=="debug"
        run_case(CASES[1],32;duration=600.0,outdir=joinpath(OUT,"debug"))
    elseif mode=="study"
        for c in CASES,n in (32,64,128)
            run_case(c,n)
        end
        compare_all()
    elseif mode=="fine"
        for c in CASES
            run_case(c,256)
        end
        compare_all()
    elseif mode=="compare"
        compare_all()
    else
        error("Use debug, study, fine or compare")
    end
end
if abspath(PROGRAM_FILE)==abspath(@__FILE__)
    main(isempty(ARGS) ? "debug" : ARGS[1])
end
