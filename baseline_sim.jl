# Baseline simulation for France until 2060
import BeforeIT as Bit
using Plots, StatsPlots, JLD2, DataFrames, CSV, Statistics

# Settings
data_path = "data/020_calibration_output/FR/2023Q4_parameters_initial_conditions.jld2"
output_dir = "output/"
mkpath(output_dir)
n_sims = 20
# From 2023Q4 to 2060: (2060 - 2023) * 4 = 148 steps
T = 148 

if !isfile(data_path)
    error("France 2023Q4 data not found at $data_path. Please ensure calibration is complete.")
end

println("Loading France 2023Q4 data...")
calibration_data = load(data_path)
parameters = calibration_data["parameters"]
initial_conditions = calibration_data["initial_conditions"]

# Helper function for fiscal indicators calculation
function calculate_fiscal_indicators(model_data, L_G_history, initial_Y, initial_L_G, r_G, T)
    nominal_gdp = model_data.nominal_gdp
    real_gdp = model_data.real_gdp
    debt = L_G_history
    
    df = DataFrame(
        step = 0:T,
        nominal_gdp = nominal_gdp,
        real_gdp = real_gdp,
        debt = debt
    )
    
    # 1. Growth Rates
    g_quart = zeros(T+1)
    g_real_quart = zeros(T+1)
    for t in 2:(T+1)
        g_quart[t] = (nominal_gdp[t] - nominal_gdp[t-1]) / nominal_gdp[t-1]
        g_real_quart[t] = (real_gdp[t] - real_gdp[t-1]) / real_gdp[t-1]
    end
    df.nominal_growth_quart = g_quart
    df.nominal_growth_ann = [(1 + g)^4 - 1 for g in g_quart]
    df.real_growth_quart = g_real_quart
    df.real_growth_ann = [(1 + g)^4 - 1 for g in g_real_quart]
    
    # 2. Debt-to-GDP (Annualized)
    df.debt_to_gdp_ann = debt ./ (4 .* nominal_gdp)
    
    # 3. Debt Dynamics Decomposition
    d_quart = debt ./ nominal_gdp
    snowball = zeros(T+1)
    primary = zeros(T+1)
    
    for t in 2:(T+1)
        prev_d = d_quart[t-1]
        gt = g_quart[t]
        snowball[t] = ((r_G - gt) / (1 + gt)) * prev_d
        delta_d = d_quart[t] - prev_d
        primary[t] = delta_d - snowball[t]
    end
    
    df.snowball_effect_ann_contrib = snowball ./ 4
    df.primary_balance_ann_contrib = primary ./ 4
    df.delta_debt_to_gdp_ann = (d_quart .- [d_quart[1]; d_quart[1:end-1]]) ./ 4
    
    return df
end

# Storage for results
all_runs_full_data = []
all_runs_fiscal_data = []

println("Starting $n_sims Monte Carlo runs...")
for run_id in 1:n_sims
    println("  Run $run_id/$n_sims...")
    model = Bit.Model(parameters, initial_conditions)
    
    # Custom tracking for L_G
    L_G_history = [initial_conditions["L_G"]]
    
    for t in 1:T
        Bit.step!(model; parallel = true)
        Bit.collect_data!(model)
        push!(L_G_history, model.gov.L_G)
    end
    
    # 1. Full indicators export
    full_df = DataFrame()
    len = length(model.data.nominal_gdp)
    full_df[!, :step] = 0:(len-1)
    for f in fieldnames(typeof(model.data))
        val = getfield(model.data, f)
        if val isa Vector{<:Number}
            full_df[!, f] = val
        elseif val isa Vector{Vector{Float64}} && !isempty(val)
            for i in 1:length(val[1])
                full_df[!, Symbol("$(f)_$i")] = [v[i] for v in val]
            end
        end
    end
    CSV.write(joinpath(output_dir, "run_$(run_id)_full_indicators.csv"), full_df)
    
    # 2. Fiscal indicators export
    fiscal_df = calculate_fiscal_indicators(
        model.data, L_G_history, 
        initial_conditions["Y"], initial_conditions["L_G"], 
        parameters["r_G"], T
    )
    fiscal_df[!, :run] .= run_id
    CSV.write(joinpath(output_dir, "run_$(run_id)_fiscal_indicators.csv"), fiscal_df)
    
    push!(all_runs_fiscal_data, fiscal_df)
end

# Aggregating for plotting
println("Aggregating results for plotting...")
combined_fiscal = vcat(all_runs_fiscal_data...)

# Function to plot with uncertainty (all runs + mean)
function plot_indicator(df, col, title, ylabel)
    p = plot(title=title, ylabel=ylabel, legend=false)
    # Plot individual runs
    for run_id in 1:n_sims
        run_data = filter(row -> row.run == run_id, df)
        plot!(p, run_data.step, getproperty(run_data, col), color=:gray, alpha=0.3)
    end
    # Plot mean
    mean_data = combine(groupby(df, :step), col => mean => :mean_val)
    plot!(p, mean_data.step, mean_data.mean_val, color=:blue, linewidth=2, label="Mean")
    return p
end

p_gdp = plot_indicator(combined_fiscal, :real_gdp, "Real GDP Evolution", "Index / Level")
p_growth = plot_indicator(combined_fiscal, :real_growth_ann, "Annual Real GDP Growth", "Rate")
p_debt = plot_indicator(combined_fiscal, :debt_to_gdp_ann, "Debt-to-GDP Ratio", "Ratio")
p_snowball = plot_indicator(combined_fiscal, :snowball_effect_ann_contrib, "Snowball Effect Contribution", "Δ Ratio")

final_plot = plot(p_gdp, p_growth, p_debt, p_snowball, layout=(2,2), size=(1000, 800))
savefig(final_plot, joinpath(output_dir, "baseline_fiscal_analysis.png"))

println("Simulation complete. All results saved in '$output_dir'.")
