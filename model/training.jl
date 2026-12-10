using Enzyme
using Optimisers
using ComponentArrays
using LinearAlgebra

# ============================================================================
# Data layout
# ============================================================================
# Each LES case is a NamedTuple:
#   (les = les_case, forcing = forcing_case)
#
# les.T, les.S, les.u, les.v : N × (nsteps + 1) matrices
# forcing.wT_top, forcing.wS_top, forcing.wu_top, forcing.wv_top : vectors
# of length nsteps.
#
# One case represents one independent LES simulation after horizontal averaging.
# The training dataset contains multiple independent LES simulations.

"""
    validate_training_data(les, forcing, N)

Validate dimensions and finite values for one horizontally averaged LES case.
Returns the number of time steps.
"""
function validate_training_data(les, forcing, N)
    for name in (:T, :S, :u, :v)
        hasproperty(les, name) || throw(ArgumentError("les is missing field `$(name)`."))
        A = getproperty(les, name)
        ndims(A) == 2 || throw(ArgumentError("les.$(name) must be a 2-D matrix."))
    end

    size(les.T, 1) == N ||
        throw(DimensionMismatch("les.T has $(size(les.T, 1)) vertical levels; expected N = $N."))
    size(les.S) == size(les.T) ||
        throw(DimensionMismatch("les.S and les.T must have the same size."))
    size(les.u) == size(les.T) ||
        throw(DimensionMismatch("les.u and les.T must have the same size."))
    size(les.v) == size(les.T) ||
        throw(DimensionMismatch("les.v and les.T must have the same size."))

    nsteps = size(les.T, 2) - 1
    nsteps > 0 ||
        throw(ArgumentError("Each LES case must contain an initial state and at least one later time sample."))

    for name in (:wT_top, :wS_top, :wu_top, :wv_top)
        hasproperty(forcing, name) || throw(ArgumentError("forcing is missing field `$(name)`."))
        values = getproperty(forcing, name)
        length(values) == nsteps ||
            throw(DimensionMismatch("forcing.$(name) has length $(length(values)); expected $nsteps."))
        all(isfinite, values) || throw(ArgumentError("forcing.$(name) contains NaN or Inf."))
    end

    for name in (:T, :S, :u, :v)
        all(isfinite, getproperty(les, name)) ||
            throw(ArgumentError("les.$(name) contains NaN or Inf."))
    end

    return nsteps
end

"""
    validate_training_dataset(dataset, N)

Validate a non-empty collection of `(les = ..., forcing = ...)` cases.
Cases may contain different numbers of saved time samples. The caller must
ensure that adjacent saved states are separated by the `dt` passed to `train!`
(or otherwise adapt the integration so that the LES and model times coincide).
"""
function validate_training_dataset(dataset, N)
    isempty(dataset) && throw(ArgumentError("The dataset is empty."))

    for (i, case) in enumerate(dataset)
        hasproperty(case, :les) || throw(ArgumentError("Dataset case $i is missing `les`."))
        hasproperty(case, :forcing) || throw(ArgumentError("Dataset case $i is missing `forcing`."))
        validate_training_data(case.les, case.forcing, N)
    end

    return length(dataset)
end

# Compute a pooled sample standard deviation over all cases, levels, and saved
# times. Values are accumulated without concatenating the arrays.
function pooled_std(dataset, field::Symbol)
    count = 0
    μ = 0.0
    M2 = 0.0

    for case in dataset
        A = getproperty(case.les, field)
        for x in A
            isfinite(x) || throw(ArgumentError("Non-finite value encountered while computing scale for $field."))
            count += 1
            value = Float64(x)
            δ = value - μ
            μ += δ / count
            M2 += δ * (value - μ)
        end
    end

    count > 1 || return 0.0
    return sqrt(M2 / (count - 1))
end

function resolve_scale(dataset, field::Symbol, requested_scale)
    if requested_scale !== nothing
        requested_scale isa Real && isfinite(requested_scale) && requested_scale > 0 ||
            throw(ArgumentError("$(field)_scale must be a finite positive number."))
        return Float64(requested_scale)
    end

    σ = pooled_std(dataset, field)
    if σ > sqrt(eps(Float64))
        return σ
    end

    # A constant LES field can still provide a useful constraint: the model
    # should preserve that field rather than generate spurious vertical changes.
    # A scale of 1.0 gives the residual its native units (K or practical salinity).
    @warn "The LES data for $field are constant or nearly constant; using scale = 1.0. This can penalize spurious model changes, but does not teach behavior across variable $field profiles."
    return 1.0
end

# ============================================================================
# Loss for one LES trajectory
# ============================================================================

"""
    daily_loss(ps, les, forcing, ...)

Integrate the 1-D model along one horizontally averaged LES trajectory.
The model starts from the first LES profile. At every later saved time, compare
its T and S profiles with the corresponding LES profiles.

Returns the pair `(loss_T, loss_S)`, where each component is the mean squared
normalized profile error over all evolved time/vertical-level samples.
The initial profile is excluded because it is copied exactly from LES.

`ps` contains both parameter sets: `ps.wT` and `ps.wS`.
"""
function daily_loss(
    ps, les, forcing,
    NNs, sts, scaling, bp,
    N, dz, dt, f,
    T_scale, S_scale;
    use_nn = true
)
    nsteps = size(les.T, 2) - 1
    nsteps > 0 || throw(ArgumentError("daily_loss requires at least one time step."))

    # Initial state from this LES case. step! mutates these arrays in-place.
    T = copy(les.T[:, 1])
    S = copy(les.S[:, 1])
    u = copy(les.u[:, 1])
    v = copy(les.v[:, 1])

    # Work arrays are local to this trajectory.
    ws = Workspace(N)
    nw = NNWork(N)
    fw = FluxWork(N)

    loss_T = zero(eltype(T))
    loss_S = zero(eltype(S))

    for j in 1:nsteps
        compute_fluxes!(
            fw, ws, nw,
            T, S, u, v,
            forcing.wT_top[j],
            forcing.wS_top[j],
            forcing.wu_top[j],
            forcing.wv_top[j],
            bp,
            ps,
            NNs,
            sts,
            scaling,
            N,
            dz,
            use_nn
        )

        # One model step must correspond to one interval between LES samples.
        step!(T, S, u, v, fw, dt, f, N, dz)

        # LES column 1 is the initial condition; j+1 is the state after step j.
        @inbounds for k in 1:N
            eT = (T[k] - les.T[k, j + 1]) / T_scale
            eS = (S[k] - les.S[k, j + 1]) / S_scale
            loss_T += eT * eT
            loss_S += eS * eS
        end
    end

    normalization = N * nsteps
    return loss_T / normalization, loss_S / normalization
end

# ============================================================================
# One COMMON scalar loss for both neural networks
# ============================================================================

"""
    total_loss(pT, pS, les, forcing, ..., weight_T, weight_S)

Common objective for both networks:

    L_total = weight_T * L_T + weight_S * L_S

The T and S profile losses remain separately measurable, but both parameter
sets are differentiated through this same scalar objective. Consequently,
∂L_S/∂pT and ∂L_T/∂pS are included whenever the coupled model dynamics make
them nonzero.
"""
function total_loss(
    pT, pS,
    les, forcing,
    NNs, sts, scaling, bp,
    N, dz, dt, f,
    T_scale, S_scale,
    weight_T, weight_S
)
    ps_local = (wT = pT, wS = pS)

    LT, LS = daily_loss(
        ps_local, les, forcing,
        NNs, sts, scaling, bp,
        N, dz, dt, f,
        T_scale, S_scale
    )

    return weight_T * LT + weight_S * LS
end

# ============================================================================
# Joint gradients for one LES trajectory
# ============================================================================

"""
    gradient_total(pT, pS, les, forcing, ...; weight_T=1, weight_S=1)

Calculate gradients of the SAME total loss with respect to BOTH neural-network
parameter sets in one Enzyme reverse-mode pass. Returns `(gT, gS)`.
"""
function gradient_total(
    pT, pS,
    les, forcing,
    NNs, sts, scaling, bp,
    N, dz, dt, f,
    T_scale, S_scale;
    weight_T = 1.0,
    weight_S = 1.0
)
    gT = similar(pT)
    gS = similar(pS)
    fill!(gT, zero(eltype(gT)))
    fill!(gS, zero(eltype(gS)))

    Enzyme.autodiff(
        Enzyme.Reverse,
        total_loss,
        Enzyme.Active,
        Enzyme.Duplicated(pT, gT),
        Enzyme.Duplicated(pS, gS),
        Enzyme.Const(les),
        Enzyme.Const(forcing),
        Enzyme.Const(NNs),
        Enzyme.Const(sts),
        Enzyme.Const(scaling),
        Enzyme.Const(bp),
        Enzyme.Const(N),
        Enzyme.Const(dz),
        Enzyme.Const(dt),
        Enzyme.Const(f),
        Enzyme.Const(T_scale),
        Enzyme.Const(S_scale),
        Enzyme.Const(weight_T),
        Enzyme.Const(weight_S)
    )

    return gT, gS
end

# ============================================================================
# Gradient clipping and full-batch gradients over LES simulations
# ============================================================================

"""
    clip_gradient!(g, max_norm)

Clip `g` in-place if its norm exceeds `max_norm`. Returns the norm before
clipping. Clipping is applied to the already-averaged full-batch gradient.
"""
function clip_gradient!(g, max_norm)
    max_norm > 0 || throw(ArgumentError("max_norm must be positive."))
    g_norm = norm(g)
    isfinite(g_norm) || throw(ArgumentError("Gradient norm is not finite."))

    if g_norm > max_norm
        g .*= (max_norm / g_norm)
    end

    return g_norm
end

"""
    full_batch_gradients(ps, dataset, ...; weight_T, weight_S)

Compute joint `(gT, gS)` for each LES case at the SAME current parameter values,
accumulate and average the gradients, and return them. No optimizer update occurs
inside this function.

Because each case differentiates the common scalar loss, cross-effects between
T- and S-networks are retained.
"""
function full_batch_gradients(
    ps, dataset,
    NNs, sts, scaling, bp,
    N, dz, dt, f,
    T_scale, S_scale;
    weight_T = 1.0,
    weight_S = 1.0,
    check_stability = true
)
    ncases = length(dataset)
    ncases > 0 || throw(ArgumentError("Cannot calculate gradients on an empty dataset."))

    gT_total = similar(ps.wT)
    gS_total = similar(ps.wS)
    fill!(gT_total, zero(eltype(gT_total)))
    fill!(gS_total, zero(eltype(gS_total)))

    for (i, case) in enumerate(dataset)
        les = case.les
        forcing = case.forcing

        if check_stability
            # Defined by the user's model/stability code.
            check_daily_stability(
                ps, les, forcing,
                NNs, sts, scaling, bp,
                N, dz, dt, f
            )
        end

        # Crucial: ps is not updated inside this loop. Every LES case sees the
        # same pT and pS, and both gradients come from this case's common loss.
        gT_case, gS_case = gradient_total(
            ps.wT, ps.wS,
            les, forcing,
            NNs, sts, scaling, bp,
            N, dz, dt, f,
            T_scale, S_scale;
            weight_T = weight_T,
            weight_S = weight_S
        )

        gT_total .+= gT_case
        gS_total .+= gS_case
    end

    # Equal weight for each independent LES scenario.
    gT_total ./= ncases
    gS_total ./= ncases

    all(isfinite, gT_total) || throw(ArgumentError("Full-batch temperature-network gradient contains NaN or Inf."))
    all(isfinite, gS_total) || throw(ArgumentError("Full-batch salinity-network gradient contains NaN or Inf."))

    return gT_total, gS_total
end

# ============================================================================
# Evaluation without gradients or parameter updates
# ============================================================================

"""
    evaluate_dataset(ps, dataset, ...; weight_T=1, weight_S=1)

Return the mean per-case T loss, S loss, and common total loss.
Each independent LES case has equal weight, even if its time series has a
different number of samples.
"""
function evaluate_dataset(
    ps, dataset,
    NNs, sts, scaling, bp,
    N, dz, dt, f,
    T_scale, S_scale;
    weight_T = 1.0,
    weight_S = 1.0
)
    isempty(dataset) && throw(ArgumentError("Cannot evaluate an empty dataset."))

    total_T = 0.0
    total_S = 0.0

    for case in dataset
        LT, LS = daily_loss(
            ps, case.les, case.forcing,
            NNs, sts, scaling, bp,
            N, dz, dt, f,
            T_scale, S_scale
        )
        total_T += Float64(LT)
        total_S += Float64(LS)
    end

    mean_T = total_T / length(dataset)
    mean_S = total_S / length(dataset)
    mean_total = weight_T * mean_T + weight_S * mean_S

    return (loss_T = mean_T, loss_S = mean_S, loss_total = mean_total)
end

# ============================================================================
# Full-batch training
# ============================================================================

"""
    train!(ps, train_dataset, NNs, sts, scaling, bp, N, dz, dt, f; kwargs...)

Full-batch training of two separate neural networks with ONE common objective:

    L_total = weight_T * L_T + weight_S * L_S

Each dataset element must be `(les = les_case, forcing = forcing_case)`.
For each epoch:
1. Calculate both network gradients for every LES case, without changing weights.
2. Average the T and S gradients across LES cases.
3. Clip the two averaged gradients separately.
4. Update both networks once, using gradients calculated at the same old weights.
5. Evaluate post-update losses on training and (optionally) validation datasets.

Returns:
    ps, optT, optS, history, scales

`check_daily_stability` must be defined by the model code when
`check_stability = true` (the default).
"""
function train!(
    ps,
    train_dataset,
    NNs,
    sts,
    scaling,
    bp,
    N,
    dz,
    dt,
    f;
    validation_dataset = nothing,
    epochs = 100,
    lr = 1e-4,
    T_scale = nothing,
    S_scale = nothing,
    weight_T = 1.0,
    weight_S = 1.0,
    max_grad_norm = 1.0,
    check_stability = true
)
    epochs > 0 || throw(ArgumentError("epochs must be positive."))
    lr > 0 || throw(ArgumentError("lr must be positive."))
    max_grad_norm > 0 || throw(ArgumentError("max_grad_norm must be positive."))
    weight_T >= 0 || throw(ArgumentError("weight_T must be non-negative."))
    weight_S >= 0 || throw(ArgumentError("weight_S must be non-negative."))
    weight_T + weight_S > 0 || throw(ArgumentError("At least one loss weight must be positive."))

    validate_training_dataset(train_dataset, N)
    if validation_dataset !== nothing
        validate_training_dataset(validation_dataset, N)
    end

    # Scales are computed from TRAINING data only (no validation/test leakage).
    T_scale = resolve_scale(train_dataset, :T, T_scale)
    S_scale = resolve_scale(train_dataset, :S, S_scale)

    # Each network has its own Adam state, but both optimize the same scalar loss.
    optT = Optimisers.setup(Optimisers.Adam(lr), ps.wT)
    optS = Optimisers.setup(Optimisers.Adam(lr), ps.wS)

    history = (
        train_T = Float64[],
        train_S = Float64[],
        train_total = Float64[],
        validation_T = Float64[],
        validation_S = Float64[],
        validation_total = Float64[],
        grad_norm_T = Float64[],
        grad_norm_S = Float64[]
    )

    for epoch in 1:epochs
        # A. Accumulate the joint gradients over all LES cases at fixed weights.
        gT, gS = full_batch_gradients(
            ps, train_dataset,
            NNs, sts, scaling, bp,
            N, dz, dt, f,
            T_scale, S_scale;
            weight_T = weight_T,
            weight_S = weight_S,
            check_stability = check_stability
        )

        # B. Clip after averaging across the LES scenarios.
        normT = clip_gradient!(gT, max_grad_norm)
        normS = clip_gradient!(gS, max_grad_norm)

        # C. Update both parameter sets after BOTH gradients have been computed.
        # Optimisers.update! returns (new_optimizer_state, updated_parameters).
        optT, wT_new = Optimisers.update!(optT, ps.wT, gT)
        optS, wS_new = Optimisers.update!(optS, ps.wS, gS)

        ps = ComponentArray(; wT = wT_new, wS = wS_new)

        # D. Evaluate the updated weights. These forward passes do not update
        # parameters or optimizer states and are only for monitoring.
        train_metrics = evaluate_dataset(
            ps, train_dataset,
            NNs, sts, scaling, bp,
            N, dz, dt, f,
            T_scale, S_scale;
            weight_T = weight_T,
            weight_S = weight_S
        )

        push!(history.train_T, train_metrics.loss_T)
        push!(history.train_S, train_metrics.loss_S)
        push!(history.train_total, train_metrics.loss_total)
        push!(history.grad_norm_T, normT)
        push!(history.grad_norm_S, normS)

        if validation_dataset !== nothing
            val_metrics = evaluate_dataset(
                ps, validation_dataset,
                NNs, sts, scaling, bp,
                N, dz, dt, f,
                T_scale, S_scale;
                weight_T = weight_T,
                weight_S = weight_S
            )

            push!(history.validation_T, val_metrics.loss_T)
            push!(history.validation_S, val_metrics.loss_S)
            push!(history.validation_total, val_metrics.loss_total)

            @info "Full-batch training" epoch train_total=train_metrics.loss_total train_T=train_metrics.loss_T train_S=train_metrics.loss_S validation_total=val_metrics.loss_total validation_T=val_metrics.loss_T validation_S=val_metrics.loss_S grad_T=normT grad_S=normS
        else
            @info "Full-batch training" epoch train_total=train_metrics.loss_total train_T=train_metrics.loss_T train_S=train_metrics.loss_S grad_T=normT grad_S=normS
        end
    end

    scales = (T_scale = T_scale, S_scale = S_scale)
    loss_weights = (weight_T = weight_T, weight_S = weight_S)
    return ps, optT, optS, history, scales, loss_weights
end

# ============================================================================
# Example of use (adapt names to the data-loading code)
# ============================================================================
#
# NNs, ps, sts = build_networks(20)
#
# train_dataset = [
#     (les = les_case_1, forcing = forcing_case_1),
#     (les = les_case_2, forcing = forcing_case_2),
#     (les = les_case_3, forcing = forcing_case_3),
# ]
#
# validation_dataset = [
#     (les = les_validation_1, forcing = forcing_validation_1),
# ]
#
# ps, optT, optS, history, scales, loss_weights = train!(
#     ps, train_dataset,
#     NNs, sts, scaling, bp,
#     N, dz, dt, f;
#     validation_dataset = validation_dataset,
#     epochs = 100,
#     lr = 1e-4,
#     weight_T = 1.0,
#     weight_S = 1.0,
#     max_grad_norm = 1.0
# )
#
# Notes:
# - If S is constant in the LES data, S_scale defaults to 1.0. The S loss can
#   still penalize spurious changes in salinity, but variable-salinity regimes
#   are required to teach the network salinity entrainment across stratifications.
# - This file assumes that `Workspace`, `NNWork`, `FluxWork`, `compute_fluxes!`,
#   `step!`, `build_networks`, and `check_daily_stability` are defined elsewhere.
# - The time between adjacent LES columns must match `dt` used by step!.
# - This objective contains T and S profile errors. A density-profile term is
#   deliberately not included yet; add it only after matching the equation of
#   state and density diagnostics between the LES and 1-D model.
