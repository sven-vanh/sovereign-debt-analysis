# Scenario analysis via custom shocks for France (with Fiscal Indicators)
import BeforeIT as Bit
using Plots, StatsPlots, JLD2, DataFrames, CSV, Statistics

# --- Configuration ---
data_path = "data/020_calibration_output/FR/2023Q4_parameters_initial_conditions.jld2"
output_dir = "shock_output"
mkpath(output_dir)

# Toggle shocks here
ENABLE_RETIREMENT_SHOCK = false
ENABLE_GROWTH_SHOCK = false
ENABLE_TAX_SHOCK = true

n_sims = 32
T = round(Int, 2060-2024) * 4

if !isfile(data_path)
    error("France 2023Q4 data not found. Please run calibration first.")
end

println("Loading France 2023Q4 data...")
calibration_data = load(data_path)
parameters = calibration_data["parameters"]
initial_conditions = calibration_data["initial_conditions"]
r_G = parameters["r_G"]

# --- Shock Definitions ---

struct RetirementAgeShock
    shift_fraction::Float64
end
function (s::RetirementAgeShock)(model::Bit.Model)
    if model.agg.t == 1
        delta = round(Int, model.prop.H_inact * s.shift_fraction)
        model.prop.H_act += delta
        model.prop.H_inact -= delta
    end
end

struct GrowthShock
    multiplier::Float64
end
function (s::GrowthShock)(model::Bit.Model)
    if model.agg.t == 1
        model.firms.alpha_bar_i .= model.firms.alpha_bar_i .* s.multiplier
    end
end

struct TaxShock
    multiplier::Float64
end
function (s::TaxShock)(model::Bit.Model)
    if model.agg.t == 1
        model.prop.tau_INC *= s.multiplier
        model.prop.tau_VAT *= s.multiplier
        model.prop.tau_SIW *= s.multiplier
        model.prop.tau_SIF *= s.multiplier
        model.prop.tau_FIRM *= s.multiplier
    end
end

struct CombinedShock
    active_shocks::Vector{Any}
end
function (cs::CombinedShock)(model::Bit.Model)
    for s in cs.active_shocks
        s(model)
    end
end

# --- Custom Simulation Loop to track Debt ---
function run_sim_with_debt(params, init, T, n_sims; shock! = nothing)
    models = [Bit.Model(params, init) for _ in 1:n_sims]
    debt_matrix = zeros(T + 1, n_sims)
    
    for i in 1:n_sims
        debt_matrix[1, i] = models[i].gov.L_G
    end
    
    for t in 1:T
        # Run models (using available threads via BeforeIT internal parallelism)
        for i in 1:n_sims
            if shock! !== nothing
                shock!(models[i])
            end
            Bit.step!(models[i]; parallel = true)
            Bit.collect_data!(models[i])
            debt_matrix[t + 1, i] = models[i].gov.L_G
        end
    end
    return Bit.DataVector(models), debt_matrix
end

# --- Setup Shock Objects ---
active_list = []
if ENABLE_RETIREMENT_SHOCK
    push!(active_list, RetirementAgeShock(0.0825)) 
end
if ENABLE_GROWTH_SHOCK
    push!(active_list, GrowthShock(1.05)) 
end
if ENABLE_TAX_SHOCK
    push!(active_list, TaxShock(1.10)) 
end
shock_fn = CombinedShock(active_list)

# --- Run Simulations ---
println("Running Baseline Simulation ($n_sims runs)...")
dv_base, debt_base = run_sim_with_debt(parameters, initial_conditions, T, n_sims)

println("Running Shocked Simulation ($n_sims runs)...")
dv_shock, debt_shock = run_sim_with_debt(parameters, initial_conditions, T, n_sims; shock! = shock_fn)

# --- Fiscal Calculations ---
# Debt-to-GDP (Annualized)
nominal_gdp_base = dv_base.nominal_gdp
nominal_gdp_shock = dv_shock.nominal_gdp

d2gdp_base = debt_base ./ (4 .* nominal_gdp_base)
d2gdp_shock = debt_shock ./ (4 .* nominal_gdp_shock)

# Primary Balance: PB = (1+r)*D_{t-1} - D_t
pb_base = zeros(T+1, n_sims)
pb_shock = zeros(T+1, n_sims)
for t in 2:(T+1)
    pb_base[t, :] = debt_base[t-1, :] .* (1 + r_G) .- debt_base[t, :]
    pb_shock[t, :] = debt_shock[t-1, :] .* (1 + r_G) .- debt_shock[t, :]
end

# --- Analysis & Plotting ---
println("Analyzing results...")

# Determine the dynamic title based on enabled shocks
active_shocks_desc = String[]
ENABLE_RETIREMENT_SHOCK && push!(active_shocks_desc, "Retirement Age")
ENABLE_GROWTH_SHOCK && push!(active_shocks_desc, "Productivity")
ENABLE_TAX_SHOCK && push!(active_shocks_desc, "Taxation")
shock_title = isempty(active_shocks_desc) ? "Baseline" : join(active_shocks_desc, " & ") * " Shock"
ROLLING_WINDOW = 4
years = 2024 .+ (0:T) ./ 4
years_smoothed = years[ROLLING_WINDOW:end]
years_pb = years[2:end]
years_pb_smoothed = years_pb[ROLLING_WINDOW:end]

function get_stats_from_matrix(mat, n_sims)
    m = mean(mat, dims=2)[:]
    se = std(mat, dims=2)[:] / sqrt(n_sims)
    return m, se
end

function get_stats_from_dv(dv, field, n_sims)
    raw = getproperty(dv, field)
    return get_stats_from_matrix(raw, n_sims)
end

function rolling_average_vec(v, window::Int)
    n = length(v)
    out = zeros(n - window + 1)
    for i in window:n
        out[i - window + 1] = mean(v[i-window+1:i])
    end
    return out
end

function rolling_average_matrix(mat, window::Int)
    n, m = size(mat)
    out = zeros(n - window + 1, m)
    for i in window:n
        out[i - window + 1, :] = mean(mat[i-window+1:i, :], dims=1)
    end
    return out
end

function get_inflation_matrix(dv)
    # Prefer model-provided GDP deflator inflation if available,
    # otherwise compute it from nominal/real GDP deflator growth.
    try
        return getproperty(dv, :gdp_deflator_growth_ea)
    catch
        deflator = dv.nominal_gdp ./ dv.real_gdp
        inflation = zeros(size(deflator))
        inflation[2:end, :] = deflator[2:end, :] ./ deflator[1:end-1, :] .- 1
        inflation[1, :] .= inflation[2, :]
        return inflation
    end
end

# 1. Publication-Ready Debt-to-GDP Plot
println("Generating publication-ready Debt-to-GDP plot...")
d2gdp_base_smooth = rolling_average_matrix(d2gdp_base, ROLLING_WINDOW)
d2gdp_shock_smooth = rolling_average_matrix(d2gdp_shock, ROLLING_WINDOW)
m_d_base, se_d_base = get_stats_from_matrix(d2gdp_base_smooth, n_sims)
m_d_shock, se_d_shock = get_stats_from_matrix(d2gdp_shock_smooth, n_sims)

# Formatting for publication
pub_plot = plot(
    title = "Impact of $shock_title on Debt-to-GDP",
    xlabel = "Year",
    ylabel = "Debt-to-GDP Ratio",
    grid = :true,
    gridalpha = 0.2,
    framestyle = :box,
    legend = :topright,
    titlefont = font(12, "Arial"),
    guidefont = font(10, "Arial"),
    tickfont = font(9, "Arial"),
    size = (800, 500),
    dpi = 300,
    left_margin = 5Plots.mm,
    bottom_margin = 5Plots.mm,
    ylims = (0.8, 3)
)

# Plot Baseline with 95% Confidence Interval (approx 1.96 * SE)
plot!(pub_plot, years_smoothed, m_d_base, ribbon = 1.96 .* se_d_base, 
      label = "Baseline", color = :black, lw = 2, fillalpha = 0.1)

# Plot Shocked with 95% Confidence Interval
plot!(pub_plot, years_smoothed, m_d_shock, ribbon = 1.96 .* se_d_shock, 
      label = shock_title, color = :crimson, lw = 2, fillalpha = 0.2)

savefig(pub_plot, joinpath(output_dir, "publication_debt_gdp.png"))

# 2. Economic Comparison (Ratios)
indicators = [:real_gdp, :real_household_consumption, :wages]
eco_plots = []
for ind in indicators
    raw_base = getproperty(dv_base, ind)
    raw_shock = getproperty(dv_shock, ind)
    ratio_mat = raw_shock ./ raw_base
    ratio_mat_smooth = rolling_average_matrix(ratio_mat, ROLLING_WINDOW)
    m_ratio, se_ratio = get_stats_from_matrix(ratio_mat_smooth, n_sims)
    p = plot(years_smoothed, m_ratio, ribbon=1.96 .* se_ratio, title=string(ind), ylabel="Ratio to Base", xlabel="Year", legend=false, fillalpha=0.3)
    hline!(p, [1.0], color=:black, linestyle=:dash)
    push!(eco_plots, p)
end

# Inflation Comparison (Levels)
infl_base = get_inflation_matrix(dv_base)
infl_shock = get_inflation_matrix(dv_shock)
infl_base_smooth = rolling_average_matrix(infl_base, ROLLING_WINDOW)
infl_shock_smooth = rolling_average_matrix(infl_shock, ROLLING_WINDOW)
m_infl_base, se_infl_base = get_stats_from_matrix(infl_base_smooth, n_sims)
m_infl_shock, se_infl_shock = get_stats_from_matrix(infl_shock_smooth, n_sims)
p_infl = plot(years_smoothed, m_infl_base, ribbon=1.96 .* se_infl_base, label="Baseline", title="Inflation", ylabel="Rate", xlabel="Year")
plot!(p_infl, years_smoothed, m_infl_shock, ribbon=1.96 .* se_infl_shock, label="Shocked")
push!(eco_plots, p_infl)

# 3. Fiscal Comparison (Differences or Ratios)
fiscal_plots = []

# Debt-to-GDP Ratio Comparison (95% CI)
p_debt = plot(years_smoothed, m_d_base, ribbon=1.96 .* se_d_base, label="Baseline", title="Debt-to-GDP", ylabel="Ratio", xlabel="Year")
plot!(p_debt, years_smoothed, m_d_shock, ribbon=1.96 .* se_d_shock, label="Shocked")
push!(fiscal_plots, p_debt)

# Primary Balance Comparison (95% CI)
pb_base_smooth = rolling_average_matrix(pb_base[2:end, :], ROLLING_WINDOW)
pb_shock_smooth = rolling_average_matrix(pb_shock[2:end, :], ROLLING_WINDOW)
m_pb_base, se_pb_base = get_stats_from_matrix(pb_base_smooth, n_sims)
m_pb_shock, se_pb_shock = get_stats_from_matrix(pb_shock_smooth, n_sims)
p_pb = plot(years_pb_smoothed, m_pb_base, ribbon=1.96 .* se_pb_base, label="Baseline", title="Primary Balance", ylabel="Level", xlabel="Year")
plot!(p_pb, years_pb_smoothed, m_pb_shock, ribbon=1.96 .* se_pb_shock, label="Shocked")
push!(fiscal_plots, p_pb)

# Save Plots
final_plot = plot(eco_plots..., fiscal_plots..., layout=(3, 2), size=(1000, 1000))
savefig(final_plot, joinpath(output_dir, "shock_analysis_fiscal.png"))

# Export Comparison to CSV
Z95 = 1.96

real_gdp_base_smooth = rolling_average_matrix(getproperty(dv_base, :real_gdp), ROLLING_WINDOW)
real_gdp_shock_smooth = rolling_average_matrix(getproperty(dv_shock, :real_gdp), ROLLING_WINDOW)
m_real_gdp_base, se_real_gdp_base = get_stats_from_matrix(real_gdp_base_smooth, n_sims)
m_real_gdp_shock, se_real_gdp_shock = get_stats_from_matrix(real_gdp_shock_smooth, n_sims)

# Align to the primary-balance timeline (which excludes t=0 before smoothing)
csv_year = years_pb_smoothed
csv_base_real_gdp = m_real_gdp_base[2:end]
csv_shock_real_gdp = m_real_gdp_shock[2:end]
csv_base_real_gdp_ci95_lower = (m_real_gdp_base .- Z95 .* se_real_gdp_base)[2:end]
csv_base_real_gdp_ci95_upper = (m_real_gdp_base .+ Z95 .* se_real_gdp_base)[2:end]
csv_shock_real_gdp_ci95_lower = (m_real_gdp_shock .- Z95 .* se_real_gdp_shock)[2:end]
csv_shock_real_gdp_ci95_upper = (m_real_gdp_shock .+ Z95 .* se_real_gdp_shock)[2:end]

csv_base_inflation = m_infl_base[2:end]
csv_shock_inflation = m_infl_shock[2:end]
csv_base_inflation_ci95_lower = (m_infl_base .- Z95 .* se_infl_base)[2:end]
csv_base_inflation_ci95_upper = (m_infl_base .+ Z95 .* se_infl_base)[2:end]
csv_shock_inflation_ci95_lower = (m_infl_shock .- Z95 .* se_infl_shock)[2:end]
csv_shock_inflation_ci95_upper = (m_infl_shock .+ Z95 .* se_infl_shock)[2:end]

csv_base_debt_to_gdp = m_d_base[2:end]
csv_shock_debt_to_gdp = m_d_shock[2:end]
csv_base_debt_to_gdp_ci95_lower = (m_d_base .- Z95 .* se_d_base)[2:end]
csv_base_debt_to_gdp_ci95_upper = (m_d_base .+ Z95 .* se_d_base)[2:end]
csv_shock_debt_to_gdp_ci95_lower = (m_d_shock .- Z95 .* se_d_shock)[2:end]
csv_shock_debt_to_gdp_ci95_upper = (m_d_shock .+ Z95 .* se_d_shock)[2:end]

csv_base_primary_balance_ci95_lower = m_pb_base .- Z95 .* se_pb_base
csv_base_primary_balance_ci95_upper = m_pb_base .+ Z95 .* se_pb_base
csv_shock_primary_balance_ci95_lower = m_pb_shock .- Z95 .* se_pb_shock
csv_shock_primary_balance_ci95_upper = m_pb_shock .+ Z95 .* se_pb_shock

comparison_df = DataFrame(
    year = csv_year,
    base_real_gdp = csv_base_real_gdp,
    base_real_gdp_ci95_lower = csv_base_real_gdp_ci95_lower,
    base_real_gdp_ci95_upper = csv_base_real_gdp_ci95_upper,
    shock_real_gdp = csv_shock_real_gdp,
    shock_real_gdp_ci95_lower = csv_shock_real_gdp_ci95_lower,
    shock_real_gdp_ci95_upper = csv_shock_real_gdp_ci95_upper,
    base_inflation = csv_base_inflation,
    base_inflation_ci95_lower = csv_base_inflation_ci95_lower,
    base_inflation_ci95_upper = csv_base_inflation_ci95_upper,
    shock_inflation = csv_shock_inflation,
    shock_inflation_ci95_lower = csv_shock_inflation_ci95_lower,
    shock_inflation_ci95_upper = csv_shock_inflation_ci95_upper,
    base_debt_to_gdp = csv_base_debt_to_gdp,
    base_debt_to_gdp_ci95_lower = csv_base_debt_to_gdp_ci95_lower,
    base_debt_to_gdp_ci95_upper = csv_base_debt_to_gdp_ci95_upper,
    shock_debt_to_gdp = csv_shock_debt_to_gdp,
    shock_debt_to_gdp_ci95_lower = csv_shock_debt_to_gdp_ci95_lower,
    shock_debt_to_gdp_ci95_upper = csv_shock_debt_to_gdp_ci95_upper,
    base_primary_balance = m_pb_base,
    base_primary_balance_ci95_lower = csv_base_primary_balance_ci95_lower,
    base_primary_balance_ci95_upper = csv_base_primary_balance_ci95_upper,
    shock_primary_balance = m_pb_shock,
    shock_primary_balance_ci95_lower = csv_shock_primary_balance_ci95_lower,
    shock_primary_balance_ci95_upper = csv_shock_primary_balance_ci95_upper
)
CSV.write(joinpath(output_dir, "shock_summary.csv"), comparison_df)

println("Done! Results saved in '$output_dir'.")
