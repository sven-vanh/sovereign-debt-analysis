# Basic example, adapted from the official GitHub repo
import BeforeIT as Bit
using Plots, StatsPlots, JLD2, DataFrames, CSV

# Define file paths
data_path = "data/020_calibration_output/FR/2010Q1_parameters_initial_conditions.jld2"
output_dir = "output"
mkpath(output_dir)

# Load the calibration data
if isfile(data_path)
    println("Loading France 2010Q1 data...")
    data = load(data_path)
    parameters = data["parameters"]
    initial_conditions = data["initial_conditions"]
else
    @warn "France data not found at $data_path. Using default AUSTRIA2010Q1 data."
    parameters = Bit.AUSTRIA2010Q1.parameters
    initial_conditions = Bit.AUSTRIA2010Q1.initial_conditions
end

# Initialise the model
model = Bit.Model(parameters, initial_conditions);

# We need to track the government debt (L_G) explicitly as it is not in model.data
# Start with the initial value at t=0
L_G_history = [initial_conditions["L_G"]]

# Run the model for a number of epochs
T = 16
println("Running model for $T steps...")
for t in 1:T
    Bit.step!(model; parallel = true)
    Bit.collect_data!(model)
    push!(L_G_history, model.gov.L_G)
end

# --- Export all indicators ---
println("Exporting all indicators to $output_dir/simulation_results.csv...")
function export_to_csv(data_tracker, filename)
    df = DataFrame()
    # Length of indicators (T+1)
    len = length(data_tracker.nominal_gdp)
    df[!, :step] = 0:(len-1)
    
    for f in fieldnames(typeof(data_tracker))
        val = getfield(data_tracker, f)
        if val isa Vector{<:Number}
            df[!, f] = val
        elseif val isa Vector{Vector{Float64}}
            if !isempty(val)
                num_elements = length(val[1])
                for i in 1:num_elements
                    col_name = Symbol("$(f)_$i")
                    df[!, col_name] = [v[i] for v in val]
                end
            end
        end
    end
    CSV.write(filename, df)
    return df
end
export_to_csv(model.data, joinpath(output_dir, "simulation_results.csv"))

# --- Create Fiscal Indicators Dataframe ---
println("Calculating fiscal indicators and debt-to-GDP decomposition...")

# Parameters for decomposition
# For France 2010Q1, r_G is from parameters
i_rate = parameters["r_G"] 

# Data from simulation (length T+1)
nominal_gdp = model.data.nominal_gdp
real_gdp = model.data.real_gdp
debt = L_G_history # length T+1

# Initialize vectors for results (length T+1)
fiscal_df = DataFrame(
    step = 0:T,
    nominal_gdp = nominal_gdp,
    real_gdp = real_gdp,
    debt = debt
)

# 1. Growth Rates
# Index 1 is step 0, index 2 is step 1, etc.
g_quart = zeros(T+1)
g_real_quart = zeros(T+1)
for t in 2:(T+1)
    g_quart[t] = (nominal_gdp[t] - nominal_gdp[t-1]) / nominal_gdp[t-1]
    g_real_quart[t] = (real_gdp[t] - real_gdp[t-1]) / real_gdp[t-1]
end
fiscal_df.nominal_growth_quart = g_quart
fiscal_df.nominal_growth_ann = [(1 + g)^4 - 1 for g in g_quart]
fiscal_df.real_growth_quart = g_real_quart
fiscal_df.real_growth_ann = [(1 + g)^4 - 1 for g in g_real_quart]

# 2. Debt-to-GDP ratio (Annualized: Debt / (4 * Quarterly GDP))
fiscal_df.debt_to_gdp_ann = debt ./ (4 .* nominal_gdp)

# 3. Debt Dynamics Decomposition (Quarterly)
# d_quart = Debt / Quarterly GDP
d_quart = debt ./ nominal_gdp

snowball_quart = zeros(T+1)
primary_balance_contrib_quart = zeros(T+1)
delta_d_quart = zeros(T+1)

for t in 2:(T+1)
    prev_d = d_quart[t-1]
    gt = g_quart[t]
    it = i_rate
    
    # Snowball effect: (i - g) / (1 + g) * d_{t-1}
    # This is the change in debt ratio attributable to interest and growth
    snowball_quart[t] = ((it - gt) / (1 + gt)) * prev_d
    
    # Total change in debt-to-GDP ratio
    delta_d_quart[t] = d_quart[t] - prev_d
    
    # Primary balance contribution (residual)
    # Δd = snowball + P  => P = Δd - snowball
    primary_balance_contrib_quart[t] = delta_d_quart[t] - snowball_quart[t]
end

# Scale decomposition to annualized debt-to-GDP units (divide by 4)
fiscal_df.snowball_effect_ann_contrib = snowball_quart ./ 4
fiscal_df.primary_balance_ann_contrib = primary_balance_contrib_quart ./ 4
fiscal_df.delta_debt_to_gdp_ann = delta_d_quart ./ 4

# Save Fiscal Indicators
CSV.write(joinpath(output_dir, "fiscal_indicators.csv"), fiscal_df)
println("Fiscal indicators saved to $output_dir/fiscal_indicators.csv")

# --- Create plots ---
println("Saving plots...")
p1 = plot(model.data.real_gdp, title = "Real GDP", titlefont = 10)
savefig(p1, joinpath(output_dir, "gdp_plot.png"))

ps = Bit.plot_data(model, quantities = [:real_gdp, :real_household_consumption, :real_government_consumption, :real_capitalformation, :real_exports, :real_imports, :wages, :euribor, :gdp_deflator])
p2 = plot(ps..., layout = (3, 3))
savefig(p2, joinpath(output_dir, "multi_series_plot.png"))

# Monte-Carlo
println("Running Monte-Carlo repetitions...")
n_sims = 2
# Note: we recreate the models for MC
models = (Bit.Model(parameters, initial_conditions) for _ in 1:n_sims)
models = Bit.ensemblerun!(models, T)
ps_mc = Bit.plot_data_vector(models)
p3 = plot(ps_mc..., layout = (3, 3))
savefig(p3, joinpath(output_dir, "monte_carlo_plot.png"))

println("Done! Results saved to the '$output_dir' directory.")
