########################################################################
# Блок A: ПРЯМАЯ МОДЕЛЬ = базовая физика + сеть.  НЕ ЗАПУСКАЛОСЬ.
#
# Цепочка внутри compute_fluxes!:
#   1. prepare_column!      (column_state.jl)  Ri, градиенты, Qρ ...
#   2. базовые потоки       ваши total_viscosity / total_diffusivity
#   3. потоки сети          (networks.jl)      compute_nn_fluxes!
#   4. СУММА                F = F_base + F_NN                <-- "физика + сеть"
#   5. граничные потоки     дно = 0, поверхность = воздействие (задаёт НЕ сеть)
# Затем step! превращает потоки в новое состояние.
#
# Знак: все потоки направлены ВВЕРХ (как w'T').  Тенденция = -(F[k+1]-F[k])/dz.
# Выход сети тоже в этой конвенции: он учится как (поток LES) - (поток базы).
########################################################################
include("networks.jl")        # внутри уже подключается column_state.jl
include("closure.jl")         # ВАШИ функции Ri_Nu, Ri_k, entrainment_*, total_*
                              # (с исправленной веткой "Устойчивость")

########################################################################
# Параметры вашего базового замыкания (значения - заглушки до калибровки)
########################################################################
Base.@kwdef struct BaseParams
    ν_B = 1e-5;  ν_0 = 0.05;  ν_conv = 0.5
    k_B = 1e-6;  k_0 = 0.05;  k_conv = 0.5
    a = 5.0;  n = 2.0;  Ri_c = 0.25;  γ = 2.0
    C_en_ν = 0.2;  C_en_k = 0.2;  x_0 = 1e-3;  Δx = 1e-3
end

########################################################################
# Выходные массивы: потоки на гранях (N+1 штук)
########################################################################
struct FluxWork
    FT      :: Vector{Float64}    # итоговый поток T   (база + сеть + границы)
    FS      :: Vector{Float64}
    Fu      :: Vector{Float64}
    Fv      :: Vector{Float64}
    ν       :: Vector{Float64}    # вязкость на гранях (диагностика)
    κ       :: Vector{Float64}    # диффузия на гранях
    FT_base :: Vector{Float64}    # только база (для сравнения "с сетью / без")
    FS_base :: Vector{Float64}
end
FluxWork(N) = FluxWork(zeros(N+1), zeros(N+1), zeros(N+1), zeros(N+1),
                       zeros(N+1), zeros(N+1), zeros(N+1), zeros(N+1))

########################################################################
# Главная функция блока A
########################################################################
function compute_fluxes!(fw::FluxWork, ws::Workspace, nw::NNWork,
                         T, S, u, v, wT_top, wS_top, wu_top, wv_top,
                         bp::BaseParams, ps, NNs, sts, scaling, N, dz, use_nn::Bool)
    # 1. производные величины
    prepare_column!(ws, T, S, u, v, wT_top, wS_top, N, dz)

    # 2. базовые потоки на внутренних гранях
    for k in 2:N
        ν = total_viscosity(ws.Ri[k], ws.Ri_above[k], ws.dρdz[k], ws.surf[2],
                            bp.ν_B, bp.ν_0, bp.ν_conv, bp.a, bp.n, bp.Ri_c, bp.γ,
                            bp.C_en_ν, bp.x_0, bp.Δx)
        κ = total_diffusivity(ws.Ri[k], ws.Ri_above[k], ws.dρdz[k], ws.surf[2],
                              bp.k_B, bp.k_0, bp.k_conv, bp.a, bp.n, bp.Ri_c, bp.γ,
                              bp.C_en_k, bp.x_0, bp.Δx)
        fw.ν[k] = ν
        fw.κ[k] = κ
        fw.FT_base[k] = -κ * ws.dTdz[k]
        fw.FS_base[k] = -κ * ws.dSdz[k]
        fw.Fu[k]      = -ν * ws.dudz[k]
        fw.Fv[k]      = -ν * ws.dvdz[k]
    end

    # 3. потоки сети (или нули, если сеть выключена)
    if use_nn
        compute_nn_fluxes!(nw, ws, ps, NNs, sts, scaling, N, bp.Ri_c)
    else
        fill!(nw.wT, 0.0)
        fill!(nw.wS, 0.0)
    end

    # 4. СУММА: физика + сеть
    for k in 2:N
        fw.FT[k] = fw.FT_base[k] + nw.wT[k]
        fw.FS[k] = fw.FS_base[k] + nw.wS[k]
    end

    # 5. границы задаёт ФИЗИКА (воздействие), сеть сюда не пишет
    fw.FT[1] = 0.0;  fw.FT[N+1] = wT_top
    fw.FS[1] = 0.0;  fw.FS[N+1] = wS_top
    fw.Fu[1] = 0.0;  fw.Fu[N+1] = wu_top
    fw.Fv[1] = 0.0;  fw.Fv[N+1] = wv_top
    return nothing
end

########################################################################
# Шаг по времени (явный Эйлер) и короткий прогон
# Явная схема устойчива при  max(ν)·dt/dz² < 0.5.
########################################################################
function step!(T, S, u, v, fw::FluxWork, dt, f, N, dz)
    for k in 1:N
        uk = u[k]
        vk = v[k]
        T[k] -= dt * (fw.FT[k+1] - fw.FT[k]) / dz
        S[k] -= dt * (fw.FS[k+1] - fw.FS[k]) / dz
        u[k] = uk + dt * (-(fw.Fu[k+1] - fw.Fu[k]) / dz + f * vk)
        v[k] = vk + dt * (-(fw.Fv[k+1] - fw.Fv[k]) / dz - f * uk)
    end
    return nothing
end

# Прогон на nsteps шагов; изменяет T, S, u, v на месте
function simulate!(T, S, u, v, nsteps, dt, f, wT_top, wS_top, wu_top, wv_top,
                   bp::BaseParams, ps, NNs, sts, scaling, N, dz, use_nn::Bool)
    ws = Workspace(N)
    nw = NNWork(N)
    fw = FluxWork(N)
    for _ in 1:nsteps
        compute_fluxes!(fw, ws, nw, T, S, u, v, wT_top, wS_top, wu_top, wv_top,
                        bp, ps, NNs, sts, scaling, N, dz, use_nn)
        step!(T, S, u, v, fw, dt, f, N, dz)
    end
    return nothing
end

