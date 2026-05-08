module WindowSampling

using StaticArrays
using LinearAlgebra
using Random
using Plots
using DataFrames
using CSV
using Printf
using Statistics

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
    repulsive_only::Bool # NEW FLAG
    
    function SystemParameters(T_K::T, ϵ::T, σ::T, l::T; repulsive_only::Bool=false) where T
        k_B = T(0.0019872041) 
        β = 1.0 / (k_B * T_K)
        new{T}(T_K, ϵ, σ, l, β, repulsive_only)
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
    
    # The WCA cutoff distance squared: (2^(1/6) * σ)^2 = 2^(1/3) * σ^2
    cut2 = (T(2)^(T(1)/T(3))) * σ2 

    for p1 in (A1, B1)
        for p2 in (A2, B2)
            r2 = sum(abs2, p1 .- p2)
            if r2 > 0.1 
                if sys.repulsive_only
                    # WCA fully repulsive LJ
                    if r2 < cut2
                        r6 = (σ2 / r2)^3
                        E += 4 * sys.ϵ * (r6^2 - r6) + sys.ϵ
                    end
                else
                    # Standard full LJ
                    r6 = (σ2 / r2)^3
                    E += 4 * sys.ϵ * (r6^2 - r6)
                end
            end
        end
    end
    return E
end

# ======================================================================
# 3. Direct Sampling (Multithreaded)
# ======================================================================

function run_direct_sampling(sys::SystemParameters{T}, n_steps::Int, r_cut::T, dr::T) where T
    n_bins = ceil(Int, r_cut / dr)
    nt = Threads.nthreads()
    steps_per_thread = ceil(Int, n_steps / nt)
    
    # Thread-local storage to prevent memory race conditions
    hist_val_AA_threads =[zeros(T, n_bins) for _ in 1:nt]
    hist_norm_AA_threads = [zeros(T, n_bins) for _ in 1:nt]
    
    println("   -> Running Direct Sampling on $nt threads...")
    
    Threads.@threads for t in 1:nt
        rng = Xoshiro(42 + t) # Independent RNG for each thread
        
        # Grab the local array for this thread
        local_val = hist_val_AA_threads[t]
        local_norm = hist_norm_AA_threads[t]
        
        for _ in 1:steps_per_thread
            for n in 1:n_bins
                r_com = n * dr
                
                dir1 = random_direction(rng, T)
                d1 = RigidDimer(SVector{3,T}(0,0,0), dir1)
                
                dir2 = random_direction(rng, T)
                com2 = random_direction(rng, T) * r_com
                d2 = RigidDimer(com2, dir2)
                
                E = intermolecular_energy(d1, d2, sys)
                
                w_ideal = r_com^2
                w_real  = exp(-sys.β * E) * w_ideal
                
                A1, _ = site_positions(d1, sys.l)
                A2, _ = site_positions(d2, sys.l)
                
                r_AA = norm(A1 .- A2)
                idx_AA = ceil(Int, r_AA / dr)
                
                if 1 <= idx_AA <= n_bins
                    local_val[idx_AA]  += w_real
                    local_norm[idx_AA] += w_ideal
                end
            end
        end
    end
    
    # Reduce (sum) all thread-local histograms
    hist_val_AA = sum(hist_val_AA_threads)
    hist_norm_AA = sum(hist_norm_AA_threads)
    
    g_AA = zeros(T, n_bins)
    for i in 1:n_bins
        if hist_norm_AA[i] > 0
            g_AA[i] = hist_val_AA[i] / hist_norm_AA[i]
        end
    end
    
    return g_AA
end

# ======================================================================
# 4. Umbrella / Window Sampling
# ======================================================================

function run_window(sys::SystemParameters{T}, r_min::T, r_mid::T, r_max::T, dr::T, n_steps::Int, rng) where T
    n_bins = ceil(Int, (r_max + sys.l + 2.0) / dr) 
    hist_L = zeros(T, n_bins)
    hist_R = zeros(T, n_bins)
    
    r_com_curr = r_mid
    d1 = RigidDimer(SVector{3,T}(0,0,0), random_direction(rng, T))
    d2 = RigidDimer(SVector{3,T}(r_com_curr, 0, 0), random_direction(rng, T))
    E_curr = intermolecular_energy(d1, d2, sys)
    
    M_total = 0
    in_bounds_attempts = 0
    accepted_moves = 0
    oob_rejections = 0
    
    for step in 1:n_steps
        shift = (rand(rng, SVector{3,T}) .- 0.5) .* 1.0
        new_com2 = d2.com + shift
        new_r_com = norm(new_com2)
        
        if r_min <= new_r_com <= r_max
            in_bounds_attempts += 1
            d1_prop = RigidDimer(d1.com, random_direction(rng, T))
            d2_prop = RigidDimer(new_com2, random_direction(rng, T))
            E_prop = intermolecular_energy(d1_prop, d2_prop, sys)
            
            ΔE = E_prop - E_curr
            if ΔE < 0 || rand(rng, T) < exp(-sys.β * ΔE)
                d1 = d1_prop
                d2 = d2_prop
                E_curr = E_prop
                r_com_curr = new_r_com
                accepted_moves += 1
            end
        else
            oob_rejections += 1
        end
        
        if step > 10_000 && step % 50 == 0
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
    
    # Print statistics for sanity check
    acc_rate = in_bounds_attempts > 0 ? (accepted_moves / in_bounds_attempts) * 100 : 0.0
    @printf("   -> Acc: %.1f%% | OOB Rejects: %.1f%%\n", acc_rate, (oob_rejections / n_steps) * 100)
    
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

function run_window_sampling(sys::SystemParameters{T}, sim_r_cut::T, dr::T; win_width::T=3.0, overlap::T=1.5, n_steps::Int=500_000) where T
    starts = range(2.0, step=win_width - overlap, stop=sim_r_cut - win_width)
    num_windows = length(starts)
    n_total_bins = ceil(Int, (sim_r_cut + 5.0) / dr)
    
    # Storage for parallel results
    L_hists = Vector{Vector{T}}(undef, num_windows)
    R_hists = Vector{Vector{T}}(undef, num_windows)
    
    println("   -> Simulating $num_windows windows in parallel across $(Threads.nthreads()) threads...")
    
    # 1. PARALLEL SAMPLING PHASE
    Threads.@threads for i in 1:num_windows
        rng = Xoshiro(123 + i) # Independent RNG
        
        r_min = starts[i]
        r_max = r_min + win_width
        r_mid = r_min + overlap
        
        L_raw, R_raw = run_window(sys, r_min, r_mid, r_max, dr, n_steps, rng)
        
        # Pad to total bins locally
        L_padded = zeros(T, n_total_bins)
        R_padded = zeros(T, n_total_bins)
        L_padded[1:length(L_raw)] .= L_raw
        R_padded[1:length(R_raw)] .= R_raw
        
        L_hists[i] = L_padded
        R_hists[i] = R_padded
    end
    
    println("   -> Stitching windows sequentially...")
    
    # 2. SEQUENTIAL STITCHING PHASE
    master_hist = zeros(T, n_total_bins)
    master_hist .+= L_hists[1]
    current_R = R_hists[1]
    
    for i in 2:num_windows
        L_i = L_hists[i]
        R_i = R_hists[i]
        
        num, den = zero(T), zero(T)
        for j in 1:n_total_bins
            num += current_R[j] * L_i[j]
            den += L_i[j] * L_i[j]
        end
        alpha = den > 0 ? num / den : 1.0
        
        L_i_scaled = L_i .* alpha
        R_i_scaled = R_i .* alpha
        
        C_i = zeros(T, n_total_bins)
        for j in 1:n_total_bins
            v1 = current_R[j]      
            v2 = L_i_scaled[j]     
            
            if v1 == 0 && v2 > 0
                C_i[j] = v2
            elseif v2 == 0 && v1 > 0
                C_i[j] = v1
            elseif v1 > 0 && v2 > 0
                denom = v1 + alpha^2 * L_i[j] 
                beta = (alpha^2 * L_i[j]) / denom
                C_i[j] = beta * v1 + (1 - beta) * v2
            end
        end
        
        master_hist .+= C_i
        current_R .= R_i_scaled
    end
    master_hist .+= current_R
    
    return master_hist
end

# ======================================================================
# 5. Output & Padding
# ======================================================================

function generate_final_results()
    T_type = Float64
    #sys = SystemParameters(T_type(65.0), T_type(0.07398), T_type(3.314), T_type(1.1)) # Full LJ
    sys = SystemParameters(T_type(65.0), T_type(0.07398), T_type(3.314), T_type(1.1); repulsive_only=true) # WCA repulsive-only
    
    dr = 0.1
    # We want valid data strictly up to 20.0
    r_target = 20.0 
    
    # We over-simulate Direct and Window out to 25.0 to eliminate boundary clipping
    sim_r_cut = 25.0 
    
    ngrid = 2048
    
    println("--- Starting Direct Sampling Validation ---")
    direct_AA = run_direct_sampling(sys, 20_000, sim_r_cut, dr) # 20,000 steps * 250 bins = 5M configs
    
    println("--- Starting Window Sampling ---")
    window_AA = run_window_sampling(sys, sim_r_cut, dr; win_width=3.0, overlap=1.5, n_steps=50_000_000)
    
    # As per thesis, Window sampling loses absolute partition function scaling.
    # We pin it to 1.0 using the over-simulated flat tail before truncation.
    idx_18 = floor(Int, 18.0 / dr)
    idx_20 = floor(Int, 20.0 / dr)
    scale = mean(window_AA[idx_18:idx_20])
    window_AA .*= (scale > 0 ? 1.0 / scale : 1.0)
    
    # Pad both out to ngrid (204.8 Å) with exactly 1.0
    r_grid = collect(1:ngrid) .* dr
    final_direct_AA = ones(T_type, ngrid)
    final_window_AA = ones(T_type, ngrid)
    
    # Truncate at exactly 20.0 so we drop the messy right-edge boundary of the 25.0 simulation
    len_target = floor(Int, r_target / dr)
    final_direct_AA[1:len_target] .= direct_AA[1:len_target]
    final_window_AA[1:len_target] .= window_AA[1:len_target]
    
    df = DataFrame(r_Angstrom=r_grid, g_AA_Direct=final_direct_AA, g_AA_Window=final_window_AA)
    CSV.write("dimer_rdf_results.csv", df)
    println("Results saved to dimer_rdf_results.csv")
    
    ENV["GKSwstype"] = "100" 
    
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
