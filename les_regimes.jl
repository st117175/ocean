using Oceananigans
using Oceananigans.Units
using Oceananigans.Fields: Field
using Oceananigans.OutputReaders: FieldTimeSeries
using JLD2
using Random

# All quantities in SI units. The model surface is z = 0.
const RHO_REF = 1026.0
const CP = 3990.0
const ALPHA = 2.0e-4
const BETA = 7.5e-4
const GRAVITY = 9.81

Base.@kwdef struct LESCase
    name::String = "convective"
    Qloss::Float64 = 100.0       # W/m², positive = cooling
    tau_x::Float64 = 0.0        # N/m², positive = eastward momentum input
    tau_y::Float64 = 0.0
    salt_flux::Float64 = 0.0    # salinity * m/s, positive upward (freshening)
    mixed_depth::Float64 = 2.0  # m, initial surface mixed layer
    T_surface::Float64 = 20.0
    S_surface::Float64 = 35.0
    dTdz_below::Float64 = 0.10  # K/m; positive -> colder below
    dSdz_below::Float64 = -0.02 # salinity/m; negative -> saltier below
    f::Float64 = 0.0            # s^-1, set same f in 1D model
    seed::Int = 1
    stop_time::Float64 = 6hours
end

# A spatially uniform top flux, held constant throughout one LES case.
# This matches the forcing structure used by the 1D training code.
function run_les_case(c::LESCase;
                      Nx=128, Ny=64, Nz=128,
                      Lx=64.0, Ly=32.0, H=8.0,
                      output_interval=60.0,
                      initial_dt=0.05,
                      save_full_fields=false,
                      output_dir="les_runs")
    0 < c.mixed_depth < H || throw(ArgumentError("mixed_depth must be between 0 and H"))
    c.stop_time > 0 || throw(ArgumentError("stop_time must be positive"))
    output_interval > 0 || throw(ArgumentError("output_interval must be positive"))
    initial_dt > 0 || throw(ArgumentError("initial_dt must be positive"))
    isapprox(c.stop_time / output_interval, round(c.stop_time / output_interval); atol=1e-10) ||
        throw(ArgumentError("stop_time must be an integer multiple of output_interval"))

    mkpath(output_dir)
    grid = RectilinearGrid(topology=(Periodic, Periodic, Bounded),
                           size=(Nx, Ny, Nz),
                           x=(0.0, Lx), y=(0.0, Ly), z=(-H, 0.0))

    # Use exactly the same linear EOS coefficients as column_state.jl.
    buoyancy = SeawaterBuoyancy(
        gravitational_acceleration=GRAVITY,
        equation_of_state=LinearEquationOfState(α=ALPHA, β=BETA))

    # Top fluxes are positive upward. Positive Qloss therefore cools.
    FT = c.Qloss / (RHO_REF * CP)
    FS = c.salt_flux
    Fu = -c.tau_x / RHO_REF
    Fv = -c.tau_y / RHO_REF

    bcs = (
        T = FieldBoundaryConditions(top=FluxBoundaryCondition(FT)),
        S = FieldBoundaryConditions(top=FluxBoundaryCondition(FS)),
        u = FieldBoundaryConditions(top=FluxBoundaryCondition(Fu)),
        v = FieldBoundaryConditions(top=FluxBoundaryCondition(Fv))
    )

    coriolis = iszero(c.f) ? nothing : FPlane(f=c.f)

    model = NonhydrostaticModel(; grid,
        closure=AnisotropicMinimumDissipation(),
        buoyancy,
        coriolis,
        tracers=(:T, :S),
        boundary_conditions=bcs)

    # z = -mixed_depth is the initial mixed-layer base.
    # Below it, gradients are stable for the default signs.
    # Small deterministic 3-D perturbation triggers turbulence reproducibly.
    # seed changes phase, not the horizontally averaged background profile.
    rng = MersenneTwister(c.seed)
    phase_x = 2π * rand(rng)
    phase_y = 2π * rand(rng)
    phase_z = 2π * rand(rng)
    perturb(x, y, z) = 1e-3 * sin(2π*x/Lx + phase_x) *
                                  sin(2π*y/Ly + phase_y) *
                                  sin(2π*z/H + phase_z)
    T0(x, y, z) = c.T_surface + c.dTdz_below * min(z + c.mixed_depth, 0.0) + perturb(x, y, z)
    S0(x, y, z) = c.S_surface + c.dSdz_below * min(z + c.mixed_depth, 0.0)
    set!(model, T=T0, S=S0, u=0.0, v=0.0)

    sim = Simulation(model; Δt=initial_dt, stop_time=c.stop_time)
    conjure_time_step_wizard!(sim, IterationInterval(10); cfl=0.5)

    # Instantaneous horizontal averages; NO temporal averaging.
    # They are 1 x 1 x Nz fields and can be read as vertical profiles.
    mean_fields = (
        T = Field(Average(model.tracers.T, dims=(1, 2))),
        S = Field(Average(model.tracers.S, dims=(1, 2))),
        u = Field(Average(model.velocities.u, dims=(1, 2))),
        v = Field(Average(model.velocities.v, dims=(1, 2)))
    )

    mean_path = joinpath(output_dir, c.name * "_means.jld2")
    sim.output_writers[:means] = JLD2Writer(model, mean_fields;
        filename=mean_path,
        schedule=TimeInterval(output_interval),
        overwrite_existing=true)

    if save_full_fields
        full_path = joinpath(output_dir, c.name * "_full.jld2")
        sim.output_writers[:full] = JLD2Writer(model,
            (; T=model.tracers.T, S=model.tracers.S,
               u=model.velocities.u, v=model.velocities.v, w=model.velocities.w);
            filename=full_path,
            schedule=TimeInterval(5output_interval),
            overwrite_existing=true)
    end

    @info "Starting LES" case=c.name Qloss=c.Qloss tau_x=c.tau_x salt_flux=FS f=c.f
    run!(sim)

    # Separate metadata file, including the surface fluxes used by the 1D model.
    meta_path = joinpath(output_dir, c.name * "_meta.jld2")
    JLD2.jldsave(meta_path;
        case=c, N=Nz, dz=H/Nz, output_dt=output_interval,
        wT_top=FT, wS_top=FS, wu_top=Fu, wv_top=Fv,
        H=H, Lx=Lx, Ly=Ly,
        rho_ref=RHO_REF, alpha=ALPHA, beta=BETA, gravity=GRAVITY)

    return (means=mean_path, metadata=meta_path)
end

# Minimal set for pipeline debugging. Expand the regime matrix after verifying physics.
function initial_cases(; duration=6hours)
    return [
        LESCase(name="control", Qloss=0, tau_x=0, stop_time=duration),
        LESCase(name="conv_weak", Qloss=50, tau_x=0, stop_time=duration),
        LESCase(name="conv_strong", Qloss=200, tau_x=0, stop_time=duration),
        LESCase(name="shear_weak", Qloss=0, tau_x=0.02, stop_time=duration),
        LESCase(name="shear_strong", Qloss=0, tau_x=0.10, stop_time=duration),
        LESCase(name="mixed", Qloss=100, tau_x=0.05, stop_time=duration),
        LESCase(name="mixed_strong", Qloss=200, tau_x=0.10, stop_time=duration),
        LESCase(name="heated_shear", Qloss=-50, tau_x=0.05, stop_time=duration)
    ]
end

# Examples:
# one = run_les_case(LESCase(name="debug", stop_time=10minutes);
#                    Nx=32, Ny=32, Nz=64, initial_dt=0.01)
# for c in initial_cases()
#     run_les_case(c)
# end
# To vary stratification, use LESCase(name="...", mixed_depth=3.0,
#     dTdz_below=0.05, dSdz_below=-0.04, Qloss=100, tau_x=0.05)
AnisotropicMinimumDissipation(