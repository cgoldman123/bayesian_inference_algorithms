using Random, Distributions, Plots, Statistics

# This script runs performs conjugate Gaussian inference as if it were a variational inference
# problem with gradient descent. We examine how free energy varies with number of iterations and
# different values of the variance parameter


mu_bar = 0 # prior mean over parameter we are estimating
num_variance_tests = 1 # number of likelihood variances we are testing
sigma_1 = 1:num_variance_tests # range of likelihood variances to test
sigma_2 = 5 # value of prior variance if we keep it fixed
vary_sigma_2 = true
sigma_2_values = 1:10 # range of prior variances to test if we are testing them
active_sigma_2_values = vary_sigma_2 ? sigma_2_values : [sigma_2]
observations = 0:10 # range of observation values we test
total_observations = 11 # number of observations we test
total_time = 50 # max number of iterations to run
alpha = .1 # learning rate on free energy update
plot_time_range = 0:20 # range to plot
num_parameter_combinations = length(sigma_1) * length(active_sigma_2_values)
accuracies = [Matrix{Float64}(undef, num_parameter_combinations, total_time) for _ =1:total_observations]
complexities= [Matrix{Float64}(undef, num_parameter_combinations, total_time) for _ =1:total_observations]
Fs = [Matrix{Float64}(undef, num_parameter_combinations, total_time) for _ =1:total_observations]
dF_dus = [Matrix{Float64}(undef, num_parameter_combinations, total_time) for _ =1:total_observations]

q_mus = [Matrix{Float64}(undef, num_parameter_combinations, total_time + 1) for _ =1:total_observations]
series_labels = String[]

obs_series=0
for obs in observations
    obs_series+=1
    series = 0
    for prior_variance in active_sigma_2_values
        for (y, likelihood_variance) in enumerate(sigma_1)
            series += 1
            q_mus[obs_series][series, :] .= 0
            accuracies[obs_series][series, :] .= 0
            complexities[obs_series][series, :] .= 0
            Fs[obs_series][series, :] .= 0
            dF_dus[obs_series][series, :] .= 0
            push!(series_labels, vary_sigma_2 ? "sigma_1=$likelihood_variance, sigma_2=$prior_variance" : string(likelihood_variance))

            for t=1:total_time
                accuracies[obs_series][series, t] = -.5((1 / likelihood_variance)*(obs - q_mus[obs_series][series, t])^2 + log(2*pi*likelihood_variance))
                complexities[obs_series][series, t] = -.5((1 / prior_variance)*(q_mus[obs_series][series, t]-mu_bar)^2 +log(2*pi*prior_variance))
                Fs[obs_series][series, t] = accuracies[obs_series][series, t] + complexities[obs_series][series, t]
                dF_dus[obs_series][series, t] = (1 / likelihood_variance)*(obs - q_mus[obs_series][series, t]) - (1 / prior_variance)*(q_mus[obs_series][series, t]-mu_bar)
                q_mus[obs_series][series, t+1] = q_mus[obs_series][series, t] + (alpha*dF_dus[obs_series][series, t])
            end
        end
    end
end
obs = 1
exact_q_mu = [((1 / likelihood_variance)*obs + (1 / prior_variance)*mu_bar)/((1 / likelihood_variance) + (1 / prior_variance)) for prior_variance in active_sigma_2_values for likelihood_variance in sigma_1]

##############################
# Plot free energy, accuracy, complexity, and approx posterior as iterations increases for first observation
##############################
legend_title = vary_sigma_2 ? "sigma_1, sigma_2" : "sigma_1"
free_energy_plot = plot(xlabel="Time", ylabel="Negative Free energy", title="Negative Free Energy Over Time", legend_title=legend_title, legend=:outerright)
accuracy_plot = plot(xlabel="Time", ylabel="Accuracy", title="Accuracy Over Time", legend_title=legend_title, legend=:outerright)
complexity_plot = plot(xlabel="Time", ylabel="Inverse Complexity", title="Inverse Complexity Over Time", legend_title=legend_title, legend=:outerright)

posterior_plot = plot(xlabel="Time", ylabel="Approximate posterior mean", title="Approximate Posterior Over Time", legend_title=legend_title, legend=:outerright)

observation_to_plot = 5
for series in 1:num_parameter_combinations
    plot!(free_energy_plot, 0:total_time-1, Fs[observation_to_plot][ series, :], label=series_labels[series])
    plot!(posterior_plot, 0:total_time, q_mus[observation_to_plot][ series, :], label=series_labels[series])
    plot!(accuracy_plot, 0:total_time-1, accuracies[observation_to_plot][series, :], label=series_labels[series])
    plot!(complexity_plot, 0:total_time-1, complexities[observation_to_plot][series, :], label=series_labels[series])
end

xlims!(free_energy_plot, extrema(plot_time_range))
xlims!(accuracy_plot, extrema(plot_time_range))
xlims!(posterior_plot, extrema(plot_time_range))
xlims!(complexity_plot, extrema(plot_time_range))

display(free_energy_plot)
display(accuracy_plot)
display(complexity_plot)
display(posterior_plot)

##############################
# Plot Free Energy for different models across different observations for 3 iterations
##############################
num_iterations=2
free_energy_across_obs_plot = plot(xlabel="Obsevation", ylabel="Negative Free energy", title=String("Negative Free Energy Across Observations with $(num_iterations) iterations"), legend_title=legend_title, legend=:outerright)
for series in 1:num_parameter_combinations
    plot!(free_energy_across_obs_plot, 1:total_observations, [Fs[i][series, num_iterations] for i in 1:total_observations], label=series_labels[series])
end
display(free_energy_across_obs_plot)
