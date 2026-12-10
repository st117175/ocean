########################################################################
# Блок "подготовка колонки": состояние -> производные величины.
# Без сетей и без базового замыкания. НЕ ЗАПУСКАЛОСЬ (Julia в моей среде нет).
#
# Раскладка: ячейки k = 1..N (центры), грани k = 1..N+1,
# грань k = НИЗ ячейки k, грань N+1 = поверхность. z направлена вверх.
# Внутренние грани k = 2..N. Для них считаем градиенты; крайние грани
# (1 и N+1) просто повторяют соседнюю внутреннюю, чтобы не было NaN
# (их потоки всё равно потом задаются граничными условиями).
#
# Для Enzyme: все массивы выделяются один раз (Workspace), внутри
# prepare_column! только запись в них, никаких новых массивов в цикле.
########################################################################
using Enzyme

# ---------------- константы (все const, все Float64) -------------------
const g       = 9.81
const ρ₀      = 1026.0
const α_T     = 2e-4          # тепловое расширение
const β_S     = 7.5e-4        # соляное сжатие
const T_ref   = 20.0
const S_ref   = 35.0
const ε_shear = 1e-10         # регуляризация Ri при нулевом сдвиге, 1/с²

# Уравнение состояния. Чтобы перейти на TEOS-10, меняется только эта функция
# (плюс α_T, β_S ниже, которые нужны для потока плавучести).
@inline eos_ρ(T, S) = ρ₀ * (1 - α_T * (T - T_ref) + β_S * (S - S_ref))

# ---------------- рабочие массивы -------------------------------------
struct Workspace
    ρ        :: Vector{Float64}   # N      плотность в центрах
    dTdz     :: Vector{Float64}   # N+1    дальше всё на гранях
    dSdz     :: Vector{Float64}
    dρdz     :: Vector{Float64}
    dudz     :: Vector{Float64}
    dvdz     :: Vector{Float64}
    N2       :: Vector{Float64}   # N² = -(g/ρ₀) ∂ρ/∂z
    S2       :: Vector{Float64}   # (∂u/∂z)² + (∂v/∂z)²
    Ri       :: Vector{Float64}
    atanRi   :: Vector{Float64}   # вход для сети
    Ri_above :: Vector{Float64}   # Ri на грани выше (для вовлечения)
    surf     :: Vector{Float64}   # [wb, Qρ]  (2 числа)
end

Workspace(N) = Workspace(zeros(N),
                         zeros(N+1), zeros(N+1), zeros(N+1), zeros(N+1), zeros(N+1),
                         zeros(N+1), zeros(N+1), zeros(N+1), zeros(N+1), zeros(N+1),
                         zeros(2))

@inline function replicate_edges!(a, N)
    a[1]   = a[2]
    a[N+1] = a[N]
    return nothing
end

# ---------------- главная функция блока -------------------------------
"""
    prepare_column!(ws, T, S, u, v, wT_top, wS_top, N, dz)

T, S, u, v - массивы длины N (центры ячеек).
wT_top, wS_top - кинематические потоки T и S на поверхности, направленные ВВЕРХ
(охлаждение: wT_top > 0).  Результат записывается в ws.
"""
function prepare_column!(ws::Workspace, T, S, u, v, wT_top, wS_top, N, dz)
    # 1. плотность в центрах
    for k in 1:N
        ws.ρ[k] = eos_ρ(T[k], S[k])
    end

    # 2. градиенты и всё остальное на внутренних гранях k = 2..N
    for k in 2:N
        ws.dTdz[k] = (T[k] - T[k-1]) / dz
        ws.dSdz[k] = (S[k] - S[k-1]) / dz
        ws.dudz[k] = (u[k] - u[k-1]) / dz
        ws.dvdz[k] = (v[k] - v[k-1]) / dz
        ws.dρdz[k] = (ws.ρ[k] - ws.ρ[k-1]) / dz

        ws.N2[k] = -(g / ρ₀) * ws.dρdz[k]
        ws.S2[k] = ws.dudz[k]^2 + ws.dvdz[k]^2
        ws.Ri[k] = ws.N2[k] / (ws.S2[k] + ε_shear)
    end

    # 3. крайние грани повторяют соседнюю внутреннюю
    replicate_edges!(ws.dTdz, N);  replicate_edges!(ws.dSdz, N)
    replicate_edges!(ws.dρdz, N);  replicate_edges!(ws.dudz, N)
    replicate_edges!(ws.dvdz, N);  replicate_edges!(ws.N2, N)
    replicate_edges!(ws.S2, N);    replicate_edges!(ws.Ri, N)

    # 4. arctan(Ri) и Ri на грани выше (у верхней грани "выше" нет - берём её саму)
    for k in 1:N+1
        ws.atanRi[k]   = atan(ws.Ri[k])
        ws.Ri_above[k] = ws.Ri[min(k + 1, N + 1)]
    end

    # 5. поверхностный поток плавучести: b = g(αT - βS)  =>  w'b' = g(α w'T' - β w'S')
    #    wb > 0 - потеря плавучести (конвекция).  Qρ = -ρ₀ wb / g  <  0 при конвекции
    wb = g * (α_T * wT_top - β_S * wS_top)
    ws.surf[1] = wb
    ws.surf[2] = -ρ₀ * wb / g
    return nothing
end

########################################################################
# Проверки. Запускать до любых сетей:  selftest()
########################################################################
function selftest()
    N, dz = 32, 4.0
    H = N * dz
    zc = [-H + dz * (k - 0.5) for k in 1:N]
    zeros_N = zeros(N)

    # A. постоянный профиль: все градиенты и N² = 0
    ws = Workspace(N)
    prepare_column!(ws, fill(15.0, N), fill(35.0, N), zeros_N, zeros_N, 0.0, 0.0, N, dz)
    @assert all(abs.(ws.dTdz) .< 1e-12) && all(abs.(ws.N2) .< 1e-12)
    println("A ok: постоянный профиль -> нулевые градиенты")

    # B. линейный T (теплее наверху = устойчиво): N² = g·α·dT/dz
    dTdz₀ = 0.02
    T = 15.0 .+ dTdz₀ .* zc
    prepare_column!(ws, T, fill(35.0, N), zeros_N, zeros_N, 0.0, 0.0, N, dz)
    @assert all(isapprox.(ws.dTdz[2:N], dTdz₀; rtol = 1e-9))
    @assert all(isapprox.(ws.N2[2:N], g * α_T * dTdz₀; rtol = 1e-9))
    @assert all(ws.Ri .> 0)
    println("B ok: N² = ", ws.N2[5], "  (ожидалось ", g * α_T * dTdz₀, "), Ri > 0")

    # C. неустойчивый профиль: N² < 0, Ri < 0, нет NaN при нулевом сдвиге
    T_unst = 15.0 .- dTdz₀ .* zc
    prepare_column!(ws, T_unst, fill(35.0, N), zeros_N, zeros_N, 0.0, 0.0, N, dz)
    @assert all(ws.N2[2:N] .< 0) && all(ws.Ri[2:N] .< 0)
    @assert all(isfinite, ws.Ri) && all(isfinite, ws.atanRi)
    println("C ok: неустойчиво -> Ri < 0, atan(Ri) = ", ws.atanRi[5], " (≈ -π/2)")

    # D. поверхностный поток: охлаждение даёт wb > 0 и Qρ < 0
    prepare_column!(ws, T, fill(35.0, N), zeros_N, zeros_N, 5e-5, 0.0, N, dz)
    @assert ws.surf[1] ≈ g * α_T * 5e-5 && ws.surf[1] > 0 && ws.surf[2] < 0
    println("D ok: wb = ", ws.surf[1], ",  Qρ = ", ws.surf[2])

    # E. градиент Enzyme против конечных разностей
    # профили с кривизной, чтобы Ri менялось от грани к грани
    T_e = 15.0 .+ dTdz₀ .* zc .+ 0.3 .* sin.(zc ./ 10)
    S = 35.0 .+ 0.001 .* zc
    u = 1e-3 .* zc .+ 0.01 .* cos.(zc ./ 7)
    v = zeros_N
    T = T_e
    dT = zero(T)
    Enzyme.autodiff(Enzyme.Reverse, probe, Enzyme.Active,
                    Enzyme.Duplicated(T, dT), Enzyme.Const(S), Enzyme.Const(u), Enzyme.Const(v),
                    Enzyme.Const(5e-5), Enzyme.Const(1e-6), Enzyme.Const(N), Enzyme.Const(dz))
    h = 1e-6
    for k in (3, 10, 20)
        Tp = copy(T); Tp[k] += h
        Tm = copy(T); Tm[k] -= h
        fd = (probe(Tp, S, u, v, 5e-5, 1e-6, N, dz) - probe(Tm, S, u, v, 5e-5, 1e-6, N, dz)) / (2h)
        println("E k=$k: Enzyme = ", dT[k], "   конечные разности = ", fd)
        @assert isapprox(dT[k], fd; rtol = 1e-4, atol = 1e-7)
    end
    println("E ok: Enzyme дифференцирует блок")
end

# Скаляр, который зависит от всех выходов блока (нужен только для проверки градиента).
# Workspace создаётся ВНУТРИ - так Enzyme сам заводит для него "теневую" копию.
function probe(T, S, u, v, wT_top, wS_top, N, dz)
    ws = Workspace(N)
    prepare_column!(ws, T, S, u, v, wT_top, wS_top, N, dz)
    # Веса зависят от k, иначе вклады соседних граней сокращаются и градиент в
    # середине колонки получается нулевым (тест сравнивал бы шум с шумом).
    acc = 1e6 * ws.surf[1]
    for k in 1:N+1
        acc += (1.0 + 0.1 * k) * ws.atanRi[k] +
               1e4 * (0.5 + 0.01 * k) * ws.N2[k] +
               1e-3 * (1.0 + 0.05 * k) * ws.Ri_above[k]
    end
    return acc
end