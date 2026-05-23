function ml_noisyspeech(s, x, Pw, c)
% ML-powered noise reduction using Bayesian Optimization of LMS parameters
%
% Uses Bayesian Optimization (bayesopt) to find the optimal step size (mu)
% and filter length (L) for the LMS adaptive filter, then runs the
% optimized filter on the full signal.
%
% Inputs:
%   s    : [Nx1] vector of the clean speech signal (or recorded audio)
%   x    : [Nx1] vector of the noise signal
%   Pw   : [Lx1] impulse response of the primary path
%   c    : [struct] containing configuration parameters
%
% Output:
%   Saves ai_cleaned_lms.mat to data/ folder
%   Generates optimization plots

% validate inputs
assert(nargin == 4, 'Invalid number of input arguments. The function requires 4 input arguments.')
assert(isvector(s), 's must be a vector.')
assert(isvector(x), 'x must be a vector.')
assert(length(s) == length(x), 's and x must have the same length.')
assert(isvector(Pw), 'Pw must be a vector.')
assert(isstruct(c), 'config must be a struct.')

% ensure column vectors
s  = s(:);
x  = x(:);
Pw = Pw(:);

% initialize parameters
fs = 8000;
fx = filter(Pw, 1, x);
d  = s + fx;



fprintf('[ML] Starting Bayesian Optimization of LMS parameters...\n');
fprintf('[ML] Signal: %d samples (%.2f seconds)\n', length(d), length(d)/fs);

% use first 1 second for fast optimization
snippet_len = min(8000, length(d));
x_snippet = x(1:snippet_len);
d_snippet = d(1:snippet_len);

% define optimizable variables
mu_var = optimizableVariable('mu', [0.001, 0.1], 'Transform', 'log');
L_var  = optimizableVariable('L',  [16, 128],    'Type', 'integer');

% objective function
objectiveFcn = @(params) ml_lms_objective(params, x_snippet, d_snippet);

% run bayesian optimization
results = bayesopt(objectiveFcn, [mu_var, L_var], ...
    'MaxObjectiveEvaluations', 30, ...
    'IsObjectiveDeterministic', false, ...
    'AcquisitionFunctionName', 'expected-improvement-plus', ...
    'PlotFcn', [], ...
    'Verbose', 1);

% extract optimal parameters
best = bestPoint(results);
opt_mu = best.mu;
opt_L  = best.L;

fprintf('[ML] Optimal: mu* = %.6f, L* = %d\n', opt_mu, opt_L);

% run optimized LMS on full signal
[yhat_lms, ~, ~, ~] = lms(x, d, opt_L, opt_mu);
e_lms = d - yhat_lms;

% compute SNR
snr_input = 10 * log10(var(s) / var(fx));
snr_lms = 10 * log10(var(fx) / var(e_lms - s));

fprintf('[ML] Input SNR: %+.2f dB → Output SNR: %+.2f dB (Improvement: %+.1f dB)\n', ...
    snr_input, snr_lms, snr_lms - snr_input);

% save cleaned audio
ai_cleaned_lms = e_lms;
save(fullfile(c.data_path, 'ai_cleaned_lms.mat'), 'ai_cleaned_lms');
fprintf('[ML] Saved to data/ai_cleaned_lms.mat\n');

% save noisy signal for comparison
original_noisy = d;
save(fullfile(c.data_path, 'original_noisy.mat'), 'original_noisy');

% plot comparison
t = (0:length(d)-1) / fs;
fig = figure('Name', 'ML Bayesian-Optimized LMS', 'NumberTitle', 'off', ...
    'Position', [100, 100, 1000, 500], 'Color', 'w');

subplot(2,1,1);
plot(t, d, 'Color', [0.85 0.33 0.10], 'LineWidth', 0.5); hold on;
plot(t, s, 'Color', [0.5 0.5 0.5 0.4], 'LineWidth', 0.5); hold off;
title('Original Noisy Signal', 'FontSize', 13, 'FontWeight', 'bold');
xlabel('Time (s)'); ylabel('Amplitude');
legend('Noisy d(n)', 'Clean s(n)'); grid on;

subplot(2,1,2);
plot(t, e_lms, 'Color', [0.00 0.45 0.74], 'LineWidth', 0.5); hold on;
plot(t, s, 'Color', [0.5 0.5 0.5 0.4], 'LineWidth', 0.5); hold off;
title(sprintf('ML-Optimized LMS (\\mu^*=%.4f, L^*=%d) | SNR: %+.1f dB', ...
    opt_mu, opt_L, snr_lms), 'FontSize', 13, 'FontWeight', 'bold');
xlabel('Time (s)'); ylabel('Amplitude');
legend('LMS e(n)', 'Clean s(n)'); grid on;

sgtitle('ML: Bayesian-Optimized LMS Denoising', 'FontSize', 15, 'FontWeight', 'bold');
saveas(fig, fullfile(c.plot_path, 'ML_BayesOpt_LMS.png'));
fprintf('[ML] Plot saved to %s\n', fullfile(c.plot_path, 'ML_BayesOpt_LMS.png'));
fprintf('[ML] ML noise reduction complete.\n');

end

%% Local function: LMS objective for Bayesian Optimization
function mse_val = ml_lms_objective(params, x_in, d_in)
    mu_val = params.mu;
    L_val  = params.L;
    [~, se, ~, ~] = lms(x_in, d_in, L_val, mu_val);
    tail_start = round(0.9 * length(se));
    mse_val = mean(se(tail_start:end));
end
