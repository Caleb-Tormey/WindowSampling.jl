module WindowSampling

using StaticArrays
using LinearAlgebra
using Random
using Plots
using DataFrames
using CSV
using Printf
using Statistics  # Added to fix 'mean' not defined

# ======================================================================
# 1. Core Abstract Interfaces & Types
# ======================================================================

abstract type AbstractMolecule{T<:AbstractFloat} end

struct RigidDimer{T} <: AbstractMolecule{T}
    com::SVector{3, T}
    dir::SVector{3, T}
end

struct SystemParameters{T<:AbstractFloat}
    T_K::T           
    ϵ::T             
    σ::T             
    l::T             
    β::T             
    
    function SystemParameters(T_K::T, ϵ::T, σ::T, l::T) where T
        k_B = T(0.0019872041) 
        β = 1.0 / (k_B * T_K)
        new{T}(T_K, ϵ, σ, l, β)
    end
end

# ======================================================================
# 2. Physics Generators
# ======================================================================

function random_direction(rng::AbstractRNG, ::Type{T}) where T<:AbstractFloat
    z = rand(rng, T) * 2 - 1
    θ = rand(rng, T) * 2 * π
    r = sqrt(1 - z^2)
    return SVector{3, T}(r * cos(θ), r * sin(θ), z)
end

function site_positions(dimer::RigidDimer{T}, l::T) where T
    half_l = l / 2
    siteA = dimer.com + dimer.dir * half_l
    siteB = dimer.com - dimer.dir * half_l
    return siteA, siteB
end

function intermolecular_energy(d1::RigidDimer{T}, d2::RigidDimer{T}, sys::SystemParameters{T}) where T
    A1, B1 = site_positions(d1, sys.l)
    A2, B2 = site_positions(d2, sys.l)
    
    E = zero(T)
    σ2 = sys.σ^2
    for p1 in (A1, B1)
        for p2 in (A2, B2)
            r2 = sum(abs2, p1 .- p2)
            if r2 > 0.1 
                r6 = (σ2 / r2)^3
                E += 4 * sys.ϵ * (r6^2 - r6)
            end
        end
    end
    return E
end

# ======================================================================
# 3. Direct Sampling
# ======================================================================

function run_direct_sampling(sys::SystemParameters{T}, n_steps::Int, r_cut::T, r_sphere::T, dr::T) where T
    n_bins = ceil(Int, r_sphere / dr)
    hist_AA = zeros(T, n_bins)
    
    rng = Xoshiro(42) 
    d1 = RigidDimer(SVector{3,T}(0,0,0), SVector{3,T}(0,0,1))
    
    for _ in 1:n_steps
        dir2 = random_direction(rng, T)
        r_com = cbrt(rand(rng, T)) * r_sphere 
        com2 = dir2 * r_com
        
        d1 = RigidDimer(d1.com, random_direction(rng, T))
        d2 = RigidDimer(com2, random_direction(rng, T))
        
        E = intermolecular_energy(d1, d2, sys)
        weight = exp(-sys.β * E)
        
        A1, _ = site_positions(d1, sys.l)
        A2, _ = site_positions(d2, sys.l)
        
        r_AA = norm(A1 .- A2)
        idx = ceil(Int, r_AA / dr)
        if 1 <= idx <= n_bins
            hist_AA[idx] += weight
        end
    end
    
    for i in 1:n_bins
        r = (i - 0.5) * dr
        vol = 4 * π * r^2 * dr
        hist_AA[i] /= (vol * n_steps)
    end
    
    # Normalize securely in a known flat region (e.g., 14 to 17 Å)
    idx_14 = floor(Int, 14.0 / dr)
    idx_17 = floor(Int, 17.0 / dr)
    scale = mean(hist_AA[idx_14:idx_17])
    hist_AA .*= (scale > 0 ? 1.0 / scale : 1.0)
    
    return hist_AA
end

# ======================================================================
# 4. Umbrella / Window Sampling
# ======================================================================

function run_window(sys::SystemParameters{T}, r_min::T, r_mid::T, r_max::T, dr::T, n_steps::Int, rng) where T
    n_bins = ceil(Int, (r_max + sys.l + 2.0) / dr) 
    hist_L = zeros(T, n_bins)
    hist_R = zeros(T, n_bins)
    
    # Burn-in to find reasonable energy
    r_com_curr = r_mid
    d1 = RigidDimer(SVector{3,T}(0,0,0), random_direction(rng, T))
    d2 = RigidDimer(SVector{3,T}(r_com_curr, 0, 0), random_direction(rng, T))
    E_curr = intermolecular_energy(d1, d2, sys)
    
    M_total = 0
    for step in 1:n_steps
        shift = (rand(rng, SVector{3,T}) .- 0.5) .* 1.0
        new_com2 = d2.com + shift
        new_r_com = norm(new_com2)
        
        if r_min <= new_r_com <= r_max
            d1_prop = RigidDimer(d1.com, random_direction(rng, T))
            d2_prop = RigidDimer(new_com2, random_direction(rng, T))
            E_prop = intermolecular_energy(d1_prop, d2_prop, sys)
            
            ΔE = E_prop - E_curr
            if ΔE < 0 || rand(rng, T) < exp(-sys.β * ΔE)
                d1 = d1_prop
                d2 = d2_prop
                E_curr = E_prop
                r_com_curr = new_r_com
            end
        end
        
        # Burn-in phase completed
        if step > 5000 && step % 10 == 0
            M_total += 1
            A1, _ = site_positions(d1, sys.l)
            A2, _ = site_positions(d2, sys.l)
            r_AA = norm(A1 .- A2)
            idx = ceil(Int, r_AA / dr)
            
            if 1 <= idx <= n_bins
                if r_com_curr < r_mid
                    hist_L[idx] += 1.0
                else
                    hist_R[idx] += 1.0
                end
            end
        end
    end
    
    # Volume normalization
    for i in 1:n_bins
        r = (i - 0.5) * dr
        if r > 0
            vol = 4 * π * r^2 * dr
            hist_L[i] /= (M_total * vol)
            hist_R[i] /= (M_total * vol)
        end
    end
    
    return hist_L, hist_R
end

function run_window_sampling(sys::SystemParameters{T}, r_cut::T, dr::T; win_width::T=3.0, overlap::T=1.5, n_steps::Int=500_000) where T
    rng = Xoshiro(123)
    starts = range(2.0, step=win_width - overlap, stop=r_cut - win_width)
    n_total_bins = ceil(Int, (r_cut + 5.0) / dr)
    master_hist = zeros(T, n_total_bins)
    
    # Run Window 1 
    println("Running Window 1: [$(starts[1]), $(starts[1] + win_width)] Å")
    L_1, R_1 = run_window(sys, starts[1], starts[1] + overlap, starts[1] + win_width, dr, n_steps, rng)
    
    # The total integrated probability is the SUM of the disjoint pieces of COM
    master_hist[1:length(L_1)] .+= L_1
    current_R = zeros(T, n_total_bins)
    current_R[1:length(R_1)] .= R_1
    
    for (i, r_min) in enumerate(starts[2:end])
        r_max = r_min + win_width
        r_mid = r_min + overlap
        println("Running Window $(i+1): [$r_min, $r_max] Å")
        
        L_i_raw, R_i_raw = run_window(sys, r_min, r_mid, r_max, dr, n_steps, rng)
        L_i = zeros(T, n_total_bins)
        R_i = zeros(T, n_total_bins)
        L_i[1:length(L_i_raw)] .= L_i_raw
        R_i[1:length(R_i_raw)] .= R_i_raw
        
        # Equation 4.49: Least squares fit
        num, den = zero(T), zero(T)
        for j in 1:n_total_bins
            num += current_R[j] * L_i[j]
            den += L_i[j] * L_i[j]
        end
        alpha = den > 0 ? num / den : 1.0
        
        L_i_scaled = L_i .* alpha
        R_i_scaled = R_i .* alpha
        
        # Equation 4.50: Blend overlapping region
        C_i = zeros(T, n_total_bins)
        for j in 1:n_total_bins
            v1 = current_R[j]      # Window(i-1, Right)
            v2 = L_i_scaled[j]     # Window(i, Left)
            
            # Robust mathematical blending avoiding division by zero
            if v1 == 0 && v2 > 0
                C_i[j] = v2
            elseif v2 == 0 && v1 > 0
                C_i[j] = v1
            elseif v1 > 0 && v2 > 0
                denom = v1 + alpha^2 * (L_i[j]) # Use raw L_i here based on thesis definition
                beta = (alpha^2 * L_i[j]) / denom
                C_i[j] = beta * v1 + (1 - beta) * v2
            end
        end
        
        master_hist .+= C_i
        current_R .= R_i_scaled
    end
    master_hist .+= current_R
    
    # Normalize securely based on safe flat region
    idx_14 = floor(Int, 14.0 / dr)
    idx_17 = floor(Int, 17.0 / dr)
    scale = mean(master_hist[idx_14:idx_17])
    master_hist .*= (scale > 0 ? 1.0 / scale : 1.0)
    
    return master_hist
end

# ======================================================================
# 5. Output & Padding (Eq 4.51 limit)
# ======================================================================

function generate_final_results()
    T_type = Float64
    sys = SystemParameters(T_type(65.0), T_type(0.07398), T_type(3.314), T_type(1.1))
    
    dr = 0.1
    r_cut = 20.0
    r_sphere = 25.0
    ngrid = 2048
    
    println("--- Starting Direct Sampling Validation ---")
    direct_AA = run_direct_sampling(sys, 4_000_000, r_cut, r_sphere, dr)
    
    println("--- Starting Window Sampling ---")
    window_AA = run_window_sampling(sys, r_cut, dr; win_width=3.0, overlap=1.5, n_steps=500_000)
    
    # Pad to target ngrid (204.8 Å) with exactly 1.0 
    r_grid = collect(1:ngrid) .* dr
    
    final_direct_AA = ones(T_type, ngrid)
    final_window_AA = ones(T_type, ngrid)
    
    # Apply calculated results up to r_cut (20.0 Angstroms)
    len_cut = floor(Int, r_cut / dr)
    final_direct_AA[1:len_cut] .= direct_AA[1:len_cut]
    final_window_AA[1:len_cut] .= window_AA[1:len_cut]
    
    df = DataFrame(r_Angstrom=r_grid, g_AA_Direct=final_direct_AA, g_AA_Window=final_window_AA)
    CSV.write("dimer_rdf_results.csv", df)
    println("Results saved to dimer_rdf_results.csv")
    
    # FIX for WSL Headless Display
    ENV["GKSwstype"] = "100" 
    
    # Plot out to 25 Å to verify it pins exactly to 1.0 cleanly
    plot_len = floor(Int, 25.0 / dr)
    p = plot(r_grid[20:plot_len], final_direct_AA[20:plot_len], label="Direct Sampling (g_AA)", 
             lw=2, alpha=0.6, xlabel="r (Å)", ylabel="g(r)", title="N2 Dimer RDF Validation")
    plot!(p, r_grid[20:plot_len], final_window_AA[20:plot_len], label="Window Sampling (g_AA)", 
          lw=2, linestyle=:dash)
          
    savefig(p, "sampling_comparison.png")
    println("Plot saved to sampling_comparison.png")
end

end # module WindowSampling

WindowSampling.generate_final_results()
