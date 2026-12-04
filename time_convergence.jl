# Temporal sensitivity of the SAME LES as grid_convergence.jl.
# Place both files in the same folder. No neural networks are involved.
# julia --threads=auto --project time_convergence.jl debug
# julia --threads=auto --project time_convergence.jl study
# julia --threads=auto --project time_convergence.jl fine
# julia --threads=auto --project time_convergence.jl compare
include(joinpath(@__DIR__, "grid_convergence.jl"))

const TIME_OUT = joinpath(@__DIR__, "time_study")
const LEVELS = (
    (name="L1", max_dt=1.0, cfl=0.30, diffusive_cfl=0.10),
    (name="L2", max_dt=0.5, cfl=0.15, diffusive_cfl=0.05),
    (name="L3", max_dt=0.25, cfl=0.075, diffusive_cfl=0.025),
    (name="L4", max_dt=0.125, cfl=0.0375, diffusive_cfl=0.0125),
)

function time_path(c,n,level; seed=1,outdir=TIME_OUT)
    joinpath(outdir,level.name,"$(c.name)_n$(n)_seed$(seed).jld2")
end

function run_time_case(c,n,level; duration=3600.0,output_dt=10.0,
                       seed=1,architecture=CPU(),outdir=TIME_OUT,overwrite=false)
    run_case(c,n; duration,output_dt,seed,architecture,overwrite,
             outdir=joinpath(outdir,level.name),
             max_dt=level.max_dt,cfl=level.cfl,diffusive_cfl=level.diffusive_cfl)
end

# Compare on the IDENTICAL spatial grid at identical physical times.
# Fixed physical normalization, identical to grid_convergence.jl.
function compare_time_pair(path_a,path_b; burn=600.0)
    a,b=JLD2.load(path_a),JLD2.load(path_b)
    for key in ("case","seed","n","nz","z","times","duration","output_dt")
        @assert a[key]==b[key] "Incompatible runs: $key"
    end
    @assert b["max_dt"] < a["max_dt"]
    t=a["times"]; idx=findall(>=(burn),t)
    mid=(t[1:end-1]+t[2:end])/2; ii=findall(>=(burn),mid)
    @assert length(idx)>=2 && !isempty(ii) "Not enough samples after burn-in"
    c=a["case"]; U=max(sqrt(abs(c.τ)/ρ0),cbrt(g*α*c.Q*h0/(ρ0*CP)),1e-8)
    Ts=abs(Tz)*(H-h0); Ss=abs(Sz)*(H-h0)
    scales=Dict(:T=>Ts,:S=>Ss,:u=>U,:v=>U,:b=>N2*(H-h0),:e=>U^2)
    result=Dict{String,Float64}()
    for (k,s) in scales
        x=a["profiles"][k][:,idx]; y=b["profiles"][k][:,idx]
        result["profile_$(k)"]=rms(x-y)/s
        result["meanprofile_$(k)"]=rms(mean(x;dims=2)-mean(y;dims=2))/s
    end
    for (k,s) in ((:FT,U*Ts),(:FS,U*Ss),(:Fu,U^2),(:Fv,U^2))
        x=a["profiles"][k][:,idx]; y=b["profiles"][k][:,idx]
        result["resolved_$(k)"]=rms(mean(x;dims=2)-mean(y;dims=2))/s
    end
    for (k,s) in ((:T,U*Ts),(:S,U*Ss),(:u,U^2),(:v,U^2))
        x=a["total"][k][:,ii]; y=b["total"][k][:,ii]
        result["total_$(k)"]=rms(mean(x;dims=2)-mean(y;dims=2))/s
    end
    ha=a["scalar"][:h][idx]; hb=b["scalar"][:h][idx]
    result["h_rms_m"]=rms(ha-hb)
    result["h_relative"]=rms(ha-hb)/max(mean(hb),eps())
    slope(x,y)=sum((x.-mean(x)).*(y.-mean(y)))/sum(abs2,x.-mean(x))
    ea,eb=slope(t[idx],ha),slope(t[idx],hb)
    result["entrainment_a_m_s"]=ea; result["entrainment_b_m_s"]=eb
    result["entrainment_difference_m_s"]=abs(ea-eb)
    E1=mean(a["scalar"][:E][idx]); E2=mean(b["scalar"][:E][idx])
    result["E_mean_relative"]=abs(E1-E2)/max(abs(E2),1e-12)
    result["bottom_contact_flag"]=Float64(max(maximum(ha),maximum(hb))>=0.9H)
    for (tag,d) in (("a",a),("b",b))
        # The parent script records dt only at diagnostic times, NOT every step.
        sampled=d["dts"][idx]
        result["sampled_dt_min_$tag"]=minimum(sampled)
        result["sampled_dt_median_$tag"]=median(sampled)
        result["sampled_dt_max_$tag"]=maximum(sampled)
        for k in ("heat_error","salt_error","momentum_error")
            result["max_$(k)_$tag"]=maximum(abs,d[k])
        end
    end
    return result
end

# Provisional engineering tolerances, NOT a proof of convergence.
# Flux tolerances are relative to fixed physical scales, not tiny reference fluxes.
const TIME_TOLERANCES = Dict("profile_T"=>0.01,"profile_S"=>0.01,
    "h_relative"=>0.02,"total_T"=>0.02,"total_S"=>0.02,
    "E_mean_relative"=>0.05)

function compare_time_all(; cases=CASES, meshes=(64,),seed=1,burn=600.0,outdir=TIME_OUT)
    mkpath(outdir)
    csv=joinpath(outdir,"comparison_seed$(seed).csv")
    open(csv,"w") do io
        println(io,"case,n,level_a,level_b,metric,value,tolerance,within_tolerance")
        for c in cases,n in meshes,(la,lb) in zip(LEVELS[1:end-1],LEVELS[2:end])
            pa=time_path(c,n,la;seed,outdir); pb=time_path(c,n,lb;seed,outdir)
            if !(isfile(pa)&&isfile(pb))
                continue
            end
            r=compare_time_pair(pa,pb;burn)
            for k in sort(collect(keys(r)))
                tol=get(TIME_TOLERANCES,k,nothing)
                verdict=isnothing(tol) ? "" : string(r[k]<=tol)
                println(io,"$(c.name),$n,$(la.name),$(lb.name),$k,$(r[k]),$(isnothing(tol) ? "" : string(tol)),$verdict")
            end
            passed=all(r[k]<=v for (k,v) in TIME_TOLERANCES)
            @info "Temporal comparison" case=c.name n levels=(la.name,lb.name) provisional_pass=passed bottom_contact=r["bottom_contact_flag"]
        end
    end
    @info "Comparison CSV" csv
    return csv
end

function time_main(mode="debug")
    if mode=="debug"
        out=joinpath(TIME_OUT,"debug")
        for l in LEVELS[1:2]
            run_time_case(CASES[1],32,l;duration=600.0,outdir=out)
        end
        compare_time_all(;cases=CASES[1:1],meshes=(32,),burn=0.0,outdir=out)
    elseif mode=="study"
        for c in CASES,l in LEVELS[1:3]
            run_time_case(c,64,l)
        end
        compare_time_all()
    elseif mode=="fine"
        for c in CASES
            run_time_case(c,64,LEVELS[4])
        end
        compare_time_all()
    elseif mode=="compare"
        compare_time_all()
    else
        error("Use debug, study, fine or compare")
    end
end

if abspath(PROGRAM_FILE)==abspath(@__FILE__)
    time_main(isempty(ARGS) ? "debug" : ARGS[1])
end
