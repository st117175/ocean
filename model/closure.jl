function Ri_Nu(Ri, nu_B, nu_0, nu_conv, a, n, Ri_c, gamma_conv)
    if Ri < 0
        # Конвекция
        nu_start = nu_B + nu_0
        return nu_conv + (nu_start - nu_conv) * exp(gamma_conv * Ri)
    elseif Ri <= Ri_c
        # Сдвиг
        return nu_B + nu_0 / (1 + a * Ri)^n
    else
        # Устойчивость
        beta = (n * a) / (1 + a * Ri_c)
        nu_at_Ric = nu_0 / (1 + a * Ri_c)^n
        return nu_B + nu_at_Ric * exp(-beta * (Ri - Ri_c))
    end
end

function Ri_k(Ri, k_B, k_0, k_conv, a, n, Ri_c, gamma_conv)
    if Ri < 0
        # 1. Конвекция (Ri < 0)
        k_start = k_B + k_0  # Значение в нуле
        return k_conv + (k_start - k_conv) * exp(gamma_conv * Ri)
        
    elseif Ri <= Ri_c
        # 2. Сдвиг (0 <= Ri <= Ri_c)
        return k_B + k_0 / (1 + a * Ri)^n
        
    else
        # 3. Устойчивость (Ri > Ri_c)
        beta = (n * a) / (1 + a * Ri_c)
        k_at_Ric = k_0 / (1 + a * Ri_c)^n
        return k_B + k_at_Ric * exp(-beta * (Ri - Ri_c))
    end
end

function entrainment_ν(Ri, Ri_above, ∂ρ∂z, Qρ, nu_conv, C_en_ν, x_0, Δx, ϵ=1e-11)
    # 1. Проверяем условия: здесь устойчиво, сверху конвекция, поверхность остывает
    entrainment_condition = (Ri > 0) && (Ri_above < 0) && (Qρ < 0)
    
    if !entrainment_condition
        return zero(Ri) # Если условий нет, добавка равна нулю
    end
    
    # 2. Считаем параметр силы удара плюма
    x = Qρ / (∂ρ∂z + ϵ)
    
    # 3. Плавное включение через tanh (от 0 до 1)
    smooth_switch = 0.5 * (tanh((x - x_0) / Δx) + 1.0)
    
    # 4. Итоговая добавка
    ν_nonlocal = C_en_ν * nu_conv * smooth_switch
    
    return ν_nonlocal
end

function entrainment_k(Ri, Ri_above, ∂ρ∂z, Qρ, k_conv, C_en_k, x_0, Δx, ϵ=1e-11)
    # 1. Проверяем условия
    entrainment_condition = (Ri > 0) && (Ri_above < 0) && (Qρ < 0)
    
    if !entrainment_condition
        return zero(Ri)
    end
    
    # 2. Считаем параметр силы удара плюма
    x = Qρ / (∂ρ∂z + ϵ)
    
    # 3. Плавное включение
    smooth_switch = 0.5 * (tanh((x - x_0) / Δx) + 1.0)
    
    # 4. Итоговая добавка
    k_nonlocal = C_en_k * k_conv * smooth_switch
    
    return k_nonlocal
end

function total_viscosity(Ri, Ri_above, ∂ρ∂z, Qρ, 
                         nu_B, nu_0, nu_conv, a, n, Ri_c, gamma_conv, 
                         C_en_ν, x_0, Δx, ϵ=1e-11)
    
    # 1. Локальная часть
    nu_local = Ri_Nu(Ri, nu_B, nu_0, nu_conv, a, n, Ri_c, gamma_conv)
    
    # 2. Нелокальная часть (вовлечение)
    nu_nonlocal = entrainment_ν(Ri, Ri_above, ∂ρ∂z, Qρ, nu_conv, C_en_ν, x_0, Δx, ϵ)
    
    # 3. Сумма
    return nu_local + nu_nonlocal
end

function total_diffusivity(Ri, Ri_above, ∂ρ∂z, Qρ, 
                           k_B, k_0, k_conv, a, n, Ri_c, gamma_conv, 
                           C_en_k, x_0, Δx, ϵ=1e-11)
    
    # 1. Локальная часть
    k_local = Ri_k(Ri, k_B, k_0, k_conv, a, n, Ri_c, gamma_conv)
    
    # 2. Нелокальная часть (вовлечение)
    k_nonlocal = entrainment_k(Ri, Ri_above, ∂ρ∂z, Qρ, k_conv, C_en_k, x_0, Δx, ϵ)
    
    # 3. Сумма
    return k_local + k_nonlocal
end