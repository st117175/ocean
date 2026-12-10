# Plot saved LES diagnostics; no Oceananigans simulation is launched.
# julia --project plot_diagnostics.jl time_study/debug
# julia --project plot_diagnostics.jl time_study
# julia --project plot_diagnostics.jl grid_study
using CairoMakie, JLD2, Statistics, Printf

const COLORS = [:steelblue, :darkorange, :seagreen, :purple, :brown, :black]
const G = 9.81
const ALPHA = 2e-4
const RHO = 1026.0
const CP = 3990.0
const H0 = 0.5

function load_runs(root)
    files = sort([joinpath(dir, f) for (dir, _, fs) in walkdir(root)
                  for f in fs if endswith(f, ".jld2")])
    isempty(files) && error("No JLD2 files in $root")
    runs = NamedTuple[]
    for path in files
        d = JLD2.load(path)
        required = ("case", "n", "seed", "z", "dz", "times", "dts", "profiles", "scalar", "total")
        if !all(k -> haskey(d,k), required)
            @warn "Skipping unrelated file" path
            continue
        end
        c = d["case"]
        level = basename(dirname(path))
        label = occursin(r"^L[0-9]+$",level) ? "$level, n=$(d["n"]), dtmax=$(d["max_dt"]) s" : "n=$(d["n"]), dtmax=$(d["max_dt"]) s"
        push!(runs,(;d,path,label,case=c.name,n=d["n"],seed=d["seed"],duration=d["times"][end],Q=c.Q,tau=c.τ))
    end
    isempty(runs) && error("No compatible LES files")
    return runs
end

# Each time series is plotted on its own actual output times.
function series_plot(runs,out,name,ylabel,getdata; factor=1.0, reference=nothing)
    fig=Figure(size=(1000,620),fontsize=17)
    ax=Axis(fig[1,1];xlabel="Time (min)",ylabel,title=name)
    for (i,r) in enumerate(runs)
        t=r.d["times"]./60
        lines!(ax,t,factor .* getdata(r.d);label=r.label,color=COLORS[mod1(i,length(COLORS))],linestyle=isodd(i) ? :solid : :dash,linewidth=2)
    end
    if !isnothing(reference)
        hlines!(ax,[reference];color=:gray,linestyle=:dot,label="Characteristic scale")
    end
    axislegend(ax;position=:rb)
    save(joinpath(out,name*".png"),fig)
end

# Instantaneous center profiles at selected common physical times.
function profile_plot(runs,out,key,xlabel; factor=1.0, offset=0.0)
    endtime=minimum(r.duration for r in runs)
    targets=range(0,endtime,length=4)
    fig=Figure(size=(1500,650),fontsize=16)
    for (j,target) in enumerate(targets)
        ax=Axis(fig[1,j];xlabel,ylabel=j==1 ? "z (m)" : "",title=@sprintf("Target t = %.1f min",target/60))
        for (i,r) in enumerate(runs)
            d=r.d; k=argmin(abs.(d["times"].-target))
            lines!(ax,factor .* (d["profiles"][key][:,k].-offset),d["z"];color=COLORS[mod1(i,length(COLORS))],linestyle=isodd(i) ? :solid : :dash,linewidth=2,label=@sprintf("%s; %.2f min",r.label,d["times"][k]/60))
        end
        axislegend(ax;position=:lb,labelsize=10)
    end
    save(joinpath(out,"profile_$(key).png"),fig)
end

# Compare time averaged fluxes over a common interval. Total flux is the
# finite-volume budget reconstructed on faces, not a direct AMD diagnostic.
function flux_plot(runs,out,key,xlabel,burn)
    stop=minimum(r.duration for r in runs)
    fig=Figure(size=(850,650),fontsize=16)
    ax=Axis(fig[1,1];xlabel,ylabel="z (m)",title=@sprintf("Mean budget flux: %.1f–%.1f min",burn/60,stop/60))
    for (i,r) in enumerate(runs)
        d=r.d; t=d["times"]; z=d["z"]; dz=d["dz"]
        widths=max.(0.0,min.(t[2:end],stop).-max.(t[1:end-1],burn))
        sum(widths)>0 || error("Empty averaging interval")
        a=d["total"][key]
        total=vec(sum(a .* reshape(widths,1,:);dims=2))./sum(widths)
        zf=vcat(z[1]-dz/2,z.+dz/2)
        lines!(ax,total,zf;label=r.label,color=COLORS[mod1(i,length(COLORS))],linestyle=isodd(i) ? :solid : :dash,linewidth=2)
    end
    axislegend(ax;position=:lb,labelsize=12)
    save(joinpath(out,"flux_$(key).png"),fig)
end

function write_summary(runs,out,burn)
    open(joinpath(out,"summary.txt"),"w") do io
        for r in runs
            d=r.d; s=d["scalar"]; t=d["times"]; idx=findall(>=(burn),t)
            B=G*ALPHA*r.Q/(RHO*CP); ws=cbrt(max(B,0.0)*H0); us=sqrt(abs(r.tau)/RHO)
            U=max(ws,us); escale=U^2/2
            println(io,"\n",r.path,"\n",r.label)
            @printf(io,"E initial/final/max [m²/s²]: %.6g / %.6g / %.6g\n",first(s[:E]),last(s[:E]),maximum(s[:E]))
            @printf(io,"E sample mean after burn [m²/s²]: %.6g\n",mean(s[:E][idx]))
            @printf(io,"w* / u* [m/s]: %.6g / %.6g\n",ws,us)
            @printf(io,"E scale U²/2 [m²/s²]: %.6g\n",escale)
            @printf(io,"sampled dt min/median/max [s]: %.6g / %.6g / %.6g\n",minimum(d["dts"]),median(d["dts"]),maximum(d["dts"]))
            for k in ("heat_error","salt_error","momentum_error")
                haskey(d,k) && @printf(io,"max %s: %.6g\n",k,maximum(abs,d[k]))
            end
        end
    end
end

function plot_group(runs,out;burn=0.0)
    mkpath(out)
    for (key,label) in ((:T,"Temperature (°C)"),(:S,"Salinity (psu)"),(:u,"u (m/s)"))
        profile_plot(runs,out,key,label)
    end
    r=first(runs); U=max(cbrt(max(G*ALPHA*r.Q/(RHO*CP),0.0)*H0),sqrt(abs(r.tau)/RHO))
    series_plot(runs,out,"turbulent_energy","Depth-mean resolved TKE (m²/s²)",d->d["scalar"][:E];reference=U^2/2)
    for (k,label) in ((:T,"Temperature flux (K m/s)"),(:S,"Salinity flux (psu m/s)"))
        flux_plot(runs,out,k,label,burn)
    end
    write_summary(runs,out,burn)
    println("Saved plots and summary: ",out)
end

function main()
    root=abspath(isempty(ARGS) ? joinpath(@__DIR__,"time_study","debug") : ARGS[1])
    isdir(root) || error("Directory does not exist: $root")
    burn=length(ARGS)>=2 ? parse(Float64,ARGS[2]) : 0.0
    runs=load_runs(root)
    # Never overlay different forcing, seeds or experiment durations.
    # Time-study subdirectories L1/L2/... compare only identical meshes.
    groups=Dict{Tuple,Vector{NamedTuple}}()
    for r in runs
        temporal=occursin(r"^L[0-9]+$",basename(dirname(r.path)))
        key=(r.case,r.Q,r.tau,r.seed,r.duration,temporal ? r.n : 0,temporal)
        push!(get!(groups,key,NamedTuple[]),r)
    end
    for (key,rs) in groups
        sort!(rs;by=r->(r.n,-r.d["max_dt"]))
        0<=burn<first(rs).duration || error("Burn-in must be within simulation duration")
        name="$(key[1])_Q$(key[2])_tau$(key[3])_seed$(key[4])_t$(key[5])_"*(key[7] ? "time_n$(key[6])" : "grid")
        plot_group(rs,joinpath(root,"plots_basic",name);burn)
    end
end

if abspath(PROGRAM_FILE)==abspath(@__FILE__)
    main()
end
