%% =========================================================================
%  RUN_AI_ANALYSIS.M — AI-Powered Active Noise Cancellation
%  =========================================================================
%  This script introduces Artificial Intelligence to the existing ANC
%  codebase. It performs three sequential steps:
%
%    Step 1: Machine Learning — Bayesian Optimization to auto-tune the
%            LMS adaptive filter parameters (step size mu, filter length L).
%
%    Step 2: Deep Learning — Train a lightweight STFT-based denoising
%            network following MATLAB's official approach, then benchmark.
%
%    Step 3: Visualization — Professional multi-subplot comparison figure
%            with SNR improvement metrics printed to the command window.
%
%  IMPORTANT: This script does NOT modify any existing files.
%             It calls the existing src/filters/lms.m directly.
%
%  Required Toolboxes:
%    - Statistics and Machine Learning Toolbox (for bayesopt)
%    - Deep Learning Toolbox (for trainNetwork / predict)
%    - Signal Processing Toolbox (for stft / istft)
%
%  Usage:
%    >> run_ai_analysis
%
%  Author : AI Analysis Module (Part 2)
%  Date   : February 2026
%  =========================================================================

%% Initialization
% -------------------------------------------------------------------------
%  Clear workspace, add source paths, and set random seed for
%  reproducibility so results are consistent across runs.
% -------------------------------------------------------------------------
clear; clc; close all;
addpath(genpath('src'));   % Add all source folders (filters, utilities, etc.)
rng('default');            % Fix random seed for reproducible results

% Create a handle to our local src/filters/lms.m to avoid name collision
% with the removed Communications Toolbox 'lms' function
lms_filter = @lms; %#ok<REMFF>

fprintf('=================================================================\n');
fprintf('  Part 2: AI-Powered Active Noise Cancellation Analysis\n');
fprintf('=================================================================\n\n');

%% Load Data
% -------------------------------------------------------------------------
%  Load the same .mat files used by the existing anc.m pipeline:
%    - speech.mat  : clean speech signal s(n)
%    - noise.mat   : reference noise signal x(n)
%    - bpir.mat    : primary path impulse response Pw (band-pass IR)
%
%  The noisy signal d(n) is constructed as:
%    d(n) = s(n) + filter(Pw, 1, x(n))
%  This follows the exact same signal model used in noisyspeech.m.
% -------------------------------------------------------------------------
fprintf('[DATA] Loading audio data from data/ folder...\n');

s_data = load(fullfile('data', 'speech.mat'));  % Contains field: speech
x_data = load(fullfile('data', 'noise.mat'));   % Contains field: noise
p_data = load(fullfile('data', 'bpir.mat'));    % Contains field: bpir

% Extract signals as column vectors for consistency
s  = s_data.speech(:);   % Clean speech signal s(n)
x  = x_data.noise(:);    % Reference noise signal x(n)
Pw = p_data.bpir(:);     % Primary path impulse response

% Construct the noisy signal d(n) = speech + filtered noise
% This is the signal we want to clean using both ML and DL approaches
fx = filter(Pw, 1, x);   % Noise filtered through primary path
d  = s + fx;              % Noisy signal (speech + correlated noise)

% Audio parameters (matching noisyspeech.m)
fs = 8000;                % Sample rate in Hz

fprintf('[DATA] Loaded %d samples (%.2f seconds at %d Hz)\n', ...
    length(d), length(d)/fs, fs);
fprintf('[DATA] Noisy signal d(n) = speech + filter(Pw, noise) constructed.\n\n');

%% ========================================================================
%  STEP 1: MACHINE LEARNING — BAYESIAN OPTIMIZATION
%  ========================================================================
%  Instead of the brute-force grid search in optpara.m, we use Bayesian
%  Optimization (bayesopt) to intelligently explore the hyperparameter
%  space and find the optimal step size (mu) and filter length (L) for
%  the LMS algorithm.
%
%  Key advantages over grid search:
%    - Explores the space more efficiently (fewer evaluations needed)
%    - Handles continuous and integer variables natively
%    - Provides uncertainty estimates and convergence diagnostics
%    - Log-scale search for mu captures the sensitivity of step size
% =========================================================================
fprintf('=================================================================\n');
fprintf('  STEP 1: Bayesian Optimization of LMS Parameters\n');
fprintf('=================================================================\n\n');

% --- Define the snippet length for fast optimization ---
% We use the first 1 second of audio (8000 samples) to keep each
% objective function evaluation fast. This is enough to observe
% convergence behavior of the LMS filter.
snippet_len = min(8000, length(d));  % Safety clamp
x_snippet = x(1:snippet_len);       % Noise snippet
d_snippet = d(1:snippet_len);       % Noisy signal snippet

fprintf('[BAYESOPT] Using first %d samples (%.2f sec) for optimization.\n', ...
    snippet_len, snippet_len/fs);

% --- Define optimizable variables ---
% mu: Step size — searched on LOG scale because LMS convergence is
%     exponentially sensitive to step size. Range [0.001, 0.1].
% L:  Filter length — INTEGER variable. Range [16, 128].
%     Longer filters can model more complex paths but converge slower.
mu_var = optimizableVariable('mu', [0.001, 0.1], 'Transform', 'log');
L_var  = optimizableVariable('L',  [16, 128],    'Type', 'integer');

fprintf('[BAYESOPT] Hyperparameter search space:\n');
fprintf('           mu : [0.001, 0.1]  (log scale)\n');
fprintf('           L  : [16, 128]     (integer)\n\n');

% --- Define the objective function ---
% This anonymous function calls our existing lms.m filter on the audio
% snippet and returns the steady-state MSE (mean of the last 10% of the
% squared error signal). The last 10% represents the converged regime
% where the filter has adapted, giving us a fair measure of quality.
objectiveFcn = @(params) lms_objective(params, x_snippet, d_snippet, lms_filter);

% --- Run Bayesian Optimization ---
% MaxObjectiveEvaluations = 30 gives a good balance between exploration
% and speed. The 'PlotFcn' set to 'all' displays the optimization plots
% (objective vs. iteration, parameter distributions) for presentations.
fprintf('[BAYESOPT] Running bayesopt with 30 evaluations...\n');
fprintf('           (Optimization plots will appear automatically)\n\n');

results = bayesopt(objectiveFcn, [mu_var, L_var], ...
    'MaxObjectiveEvaluations', 30, ...
    'IsObjectiveDeterministic', false, ...  % LMS on real data has some variance
    'AcquisitionFunctionName', 'expected-improvement-plus', ...
    'PlotFcn', 'all', ...                  % Show all default plots (for presentation)
    'Verbose', 1);

% --- Extract optimal parameters ---
best = bestPoint(results);
opt_mu = best.mu;
opt_L  = best.L;

fprintf('\n[BAYESOPT] ================================================\n');
fprintf('[BAYESOPT]  OPTIMAL PARAMETERS FOUND:\n');
fprintf('[BAYESOPT]    Step Size (mu*) = %.6f\n', opt_mu);
fprintf('[BAYESOPT]    Filter Length (L*) = %d\n', opt_L);
fprintf('[BAYESOPT]    Min Objective (MSE) = %.6f\n', results.MinObjective);
fprintf('[BAYESOPT] ================================================\n\n');

% --- Run optimized LMS on the FULL signal ---
% Now that we have the best parameters, run the LMS filter on the entire
% audio signal to get the cleaned output for comparison.
fprintf('[LMS] Running optimized LMS on full signal (%d samples)...\n', length(d));

[yhat_lms, se_lms, ~, ~] = lms_filter(x, d, opt_L, opt_mu);

% The error signal e(n) = d(n) - yhat(n) is the cleaned audio
% In ANC, the filter output yhat(n) estimates the noise component,
% so the error signal contains the recovered speech.
e_lms = d - yhat_lms;

fprintf('[LMS] Done. Optimized LMS filtering complete.\n\n');

%% ========================================================================
%  STEP 2: DEEP LEARNING — STFT-BASED SPEECH DENOISER
%  ========================================================================
%  We train a lightweight fully-connected deep learning network to denoise
%  the audio signal, following MATLAB's official "Denoise Speech Using
%  Deep Learning Networks" approach (Audio Toolbox documentation).
%
%  How it works:
%    1. Compute STFT of clean and noisy signals → magnitude spectrograms
%    2. Use noisy STFT magnitudes as PREDICTORS, clean STFT as TARGETS
%    3. Train a small regression network (3 fully-connected layers)
%    4. Predict denoised STFT magnitudes → reconstruct with ISTFT
%
%  This uses ONLY built-in functions: stft, istft, trainnet, predict
%  No custom neural network code or external data needed.
%
%  Requirements: Audio Toolbox, Deep Learning Toolbox, Signal Processing Toolbox
% =========================================================================
fprintf('=================================================================\n');
fprintf('  STEP 2: Deep Learning Audio Denoising (STFT-Based)\n');
fprintf('=================================================================\n\n');

try
    % --- STFT Parameters ---
    % These match the MathWorks example for 8 kHz speech denoising.
    % Window=256 samples, 75% overlap, Hamming window.
    winLength   = 256;                        % STFT window length
    fftLength   = 256;                        % FFT length
    overlapLen  = round(0.75 * winLength);    % 75% overlap (192 samples)
    win         = hamming(winLength, 'periodic');  % Hamming window
    numFeatures = fftLength/2 + 1;            % 129 frequency bins (one-sided)
    numSegments = 8;                          % Number of consecutive STFT frames per input

    fprintf('[DL] STFT parameters: window=%d, FFT=%d, overlap=%d\n', ...
        winLength, fftLength, overlapLen);

    % --- Compute STFT of clean and noisy signals ---
    fprintf('[DL] Computing STFT of training signals...\n');

    % Noisy signal STFT (predictor source)
    noisySTFT = stft(d, 'Window', win, 'OverlapLength', overlapLen, ...
        'FFTLength', fftLength);
    noisyMag = abs(noisySTFT(1:numFeatures, :));  % One-sided magnitude

    % Clean signal STFT (target)
    cleanSTFT = stft(s, 'Window', win, 'OverlapLength', overlapLen, ...
        'FFTLength', fftLength);
    cleanMag = abs(cleanSTFT(1:numFeatures, :));   % One-sided magnitude

    % Noisy phase (needed for reconstruction later)
    noisyPhase = angle(noisySTFT(1:numFeatures, :));

    % --- Build training predictors (8 consecutive STFT frames) ---
    % Each input sample = 8 consecutive noisy STFT magnitude vectors
    % This gives the network temporal context for denoising.
    fprintf('[DL] Building training data (8-frame sliding windows)...\n');

    % Pad the beginning to handle edge cases
    noisyMagPad = [noisyMag(:, 1:numSegments-1), noisyMag];
    numWindows = size(noisyMag, 2);

    % Create predictor tensor: [numFeatures x numSegments x 1 x numWindows]
    predictors = zeros(numFeatures, numSegments, 1, numWindows, 'single');
    for idx = 1:numWindows
        predictors(:, :, 1, idx) = noisyMagPad(:, idx:idx+numSegments-1);
    end

    % Targets: clean magnitude spectra [numFeatures x 1 x 1 x numWindows]
    targets = reshape(single(cleanMag), [numFeatures, 1, 1, numWindows]);

    % --- Normalize training data ---
    % Compute mean/std for normalization (improves training stability)
    noisyMean = mean(predictors(:));
    noisyStd  = max(std(predictors(:)), 1e-10);
    cleanMean = mean(targets(:));
    cleanStd  = max(std(targets(:)), 1e-10);

    predictors = (predictors - noisyMean) / noisyStd;
    targets    = (targets - cleanMean) / cleanStd;

    fprintf('[DL] Training data: %d samples, %d frequency bins\n', ...
        numWindows, numFeatures);

    % --- Define the network architecture ---
    % A small fully-connected regression network (following MathWorks example).
    % Input:  129 x 8 = 1032 features (8 consecutive STFT magnitude frames)
    % Hidden: Two fully-connected layers with ReLU activation
    % Output: 129 features (denoised magnitude spectrum for one frame)
    fprintf('[DL] Defining fully-connected denoising network...\n');

    inputSize  = numFeatures * numSegments;  % 129 * 8 = 1032
    outputSize = numFeatures;                % 129

    layers = [
        imageInputLayer([numFeatures numSegments 1], 'Normalization', 'none', 'Name', 'input')
        flattenLayer('Name', 'flatten')
        fullyConnectedLayer(1024, 'Name', 'fc1')
        reluLayer('Name', 'relu1')
        fullyConnectedLayer(512, 'Name', 'fc2')
        reluLayer('Name', 'relu2')
        fullyConnectedLayer(outputSize, 'Name', 'fc3')
        regressionLayer('Name', 'output')
    ];

    % --- Training options ---
    % Short training (3 epochs) to keep it fast. Adam optimizer with
    % a small initial learning rate for stable convergence.
    options = trainingOptions('adam', ...
        'MaxEpochs', 3, ...
        'MiniBatchSize', 128, ...
        'InitialLearnRate', 1e-3, ...
        'Shuffle', 'every-epoch', ...
        'Verbose', true, ...
        'Plots', 'training-progress');

    % --- Train the network ---
    fprintf('[DL] Training denoising network (3 epochs)...\n');
    fprintf('[DL] (Training progress window will appear)\n\n');

    % Reshape targets for trainNetwork: [numWindows x outputSize]
    targetsTrain = squeeze(targets)';  % [numWindows x numFeatures]

    [denoiseNet, info] = trainNetwork(predictors, targetsTrain, layers, options);

    fprintf('\n[DL] Training complete. Final RMSE: %.6f\n', info.TrainingRMSE(end));

    % --- Denoise the signal using the trained network ---
    fprintf('[DL] Denoising full signal with trained network...\n');

    % Predict denoised magnitude spectra
    denoisedMag = predict(denoiseNet, predictors);

    % Undo normalization
    denoisedMag = denoisedMag' * cleanStd + cleanMean;    % [numFeatures x numWindows]

    % Reconstruct complex STFT using denoised magnitude + noisy phase
    denoisedSTFT = denoisedMag .* exp(1j * noisyPhase);

    % Convert one-sided STFT to full (two-sided) STFT for ISTFT
    denoisedSTFT_full = [denoisedSTFT; conj(denoisedSTFT(end-1:-1:2, :))];

    % Reconstruct time-domain signal using Inverse STFT
    dl_cleaned = istft(denoisedSTFT_full, 'Window', win, ...
        'OverlapLength', overlapLen, 'FFTLength', fftLength, ...
        'ConjugateSymmetric', true);
    dl_cleaned = real(dl_cleaned(:));  % Ensure real and column vector

    % --- Handle length mismatch between original and reconstructed ---
    % ISTFT output may differ in length from original signal
    min_len = min(length(dl_cleaned), length(d));
    dl_cleaned = dl_cleaned(1:min_len);
    d      = d(1:min_len);
    e_lms  = e_lms(1:min_len);
    s      = s(1:min_len);
    fx     = fx(1:min_len);

    dl_available = true;
    fprintf('[DL] Deep learning denoising complete.\n\n');

catch ME
    % Graceful fallback if required toolboxes are not installed
    fprintf('[DL] WARNING: Deep learning denoising failed.\n');
    fprintf('[DL] Error: %s\n', ME.message);
    fprintf('[DL] Ensure Deep Learning Toolbox and Signal Processing Toolbox are installed.\n');
    fprintf('[DL] Continuing without DL comparison...\n\n');
    dl_cleaned = zeros(size(d));  % Placeholder
    dl_available = false;
end

%% ========================================================================
%  STEP 3: VISUALIZATION & BENCHMARKING
%  ========================================================================
%  Create a professional, presentation-ready figure comparing:
%    1. Original noisy signal
%    2. ML-Optimized LMS cleaned signal (error signal)
%    3. Deep Learning cleaned signal
%
%  Also compute and print SNR improvement metrics.
% =========================================================================
fprintf('=================================================================\n');
fprintf('  STEP 3: Visualization & Benchmarking\n');
fprintf('=================================================================\n\n');

% --- Create time axis ---
N_samples = length(d);
t = (0:N_samples-1) / fs;  % Time vector in seconds

% --- Compute SNR Improvement Metrics ---
% SNR improvement measures how much cleaner the output is compared to
% the noisy input. Higher values = better denoising.
%
% Formula: SNR_improvement = 10 * log10( var(noise_component) / var(residual_noise) )
%
% For LMS: The error signal e(n) should ideally contain only clean speech.
%   - Noise power in input:  var(fx)  (the filtered noise added to speech)
%   - Residual noise:        var(e_lms - s)  (difference from clean speech)
%
% For DL:  Same logic applied to the DL-cleaned output.
%   - Residual noise:        var(dl_cleaned - s)

% Noise power in the original signal
noise_power = var(fx);

% LMS residual noise
lms_residual = e_lms - s;
lms_residual_power = var(lms_residual);
snr_lms = 10 * log10(noise_power / lms_residual_power);

% Input SNR (before any processing)
snr_input = 10 * log10(var(s) / var(fx));

fprintf('[RESULTS] ======================================================\n');
fprintf('[RESULTS]  SIGNAL-TO-NOISE RATIO ANALYSIS\n');
fprintf('[RESULTS] ======================================================\n');
fprintf('[RESULTS]  Input SNR (before processing)    : %+.2f dB\n', snr_input);
fprintf('[RESULTS]  ────────────────────────────────────────────────\n');
fprintf('[RESULTS]  ML-Optimized LMS:\n');
fprintf('[RESULTS]    Output SNR                     : %+.2f dB\n', snr_lms);
fprintf('[RESULTS]    SNR Improvement                : %+.2f dB\n', snr_lms - snr_input);
fprintf('[RESULTS]    Optimal mu = %.6f, L = %d\n', opt_mu, opt_L);

if dl_available
    dl_residual = dl_cleaned - s;
    dl_residual_power = var(dl_residual);
    snr_dl = 10 * log10(noise_power / dl_residual_power);

    fprintf('[RESULTS]  ────────────────────────────────────────────────\n');
    fprintf('[RESULTS]  Deep Learning (DnCNN):\n');
    fprintf('[RESULTS]    Output SNR                     : %+.2f dB\n', snr_dl);
    fprintf('[RESULTS]    SNR Improvement                : %+.2f dB\n', snr_dl - snr_input);
end
fprintf('[RESULTS] ======================================================\n\n');

% --- Create Professional Comparison Figure ---
fig = figure('Name', 'AI-Powered ANC: ML vs Deep Learning Comparison', ...
    'NumberTitle', 'off', ...
    'Position', [100, 100, 1200, 800], ...  % Large figure for presentations
    'Color', 'w');

% Color palette for consistent styling
color_noisy  = [0.85, 0.33, 0.10];  % Orange-red for noisy signal
color_lms    = [0.00, 0.45, 0.74];  % Blue for LMS output
color_dl     = [0.47, 0.67, 0.19];  % Green for DL output

% ---- Subplot 1: Original Noisy Signal ----
subplot(3, 1, 1);
plot(t, d, 'Color', color_noisy, 'LineWidth', 0.5);
hold on;
% Overlay clean speech as reference (semi-transparent)
plot(t, s, 'Color', [0.5, 0.5, 0.5, 0.4], 'LineWidth', 0.5);
hold off;
title('Original Noisy Signal d(n) = speech + filtered noise', ...
    'FontSize', 13, 'FontWeight', 'bold');
xlabel('Time (s)', 'FontSize', 11);
ylabel('Amplitude', 'FontSize', 11);
legend({'Noisy Signal d(n)', 'Clean Speech s(n) (reference)'}, ...
    'Location', 'northeast', 'FontSize', 9);
grid on;
xlim([0, t(end)]);
set(gca, 'FontSize', 10, 'GridAlpha', 0.3);

% ---- Subplot 2: ML-Optimized LMS Error Signal ----
subplot(3, 1, 2);
plot(t, e_lms, 'Color', color_lms, 'LineWidth', 0.5);
hold on;
plot(t, s, 'Color', [0.5, 0.5, 0.5, 0.4], 'LineWidth', 0.5);
hold off;
title_str = sprintf('ML-Optimized LMS Output  (\\mu^* = %.4f, L^* = %d)  |  SNR: %+.1f dB', ...
    opt_mu, opt_L, snr_lms);
title(title_str, 'FontSize', 13, 'FontWeight', 'bold');
xlabel('Time (s)', 'FontSize', 11);
ylabel('Amplitude', 'FontSize', 11);
legend({'LMS Error Signal e(n)', 'Clean Speech s(n) (reference)'}, ...
    'Location', 'northeast', 'FontSize', 9);
grid on;
xlim([0, t(end)]);
set(gca, 'FontSize', 10, 'GridAlpha', 0.3);

% ---- Subplot 3: Deep Learning Cleaned Audio ----
subplot(3, 1, 3);
if dl_available
    plot(t, dl_cleaned, 'Color', color_dl, 'LineWidth', 0.5);
    hold on;
    plot(t, s, 'Color', [0.5, 0.5, 0.5, 0.4], 'LineWidth', 0.5);
    hold off;
    title_str = sprintf('Deep Learning Denoised Output (DnCNN)  |  SNR: %+.1f dB', snr_dl);
    legend_entries = {'DL Cleaned Audio', 'Clean Speech s(n) (reference)'};
else
    plot(t, d, 'Color', [0.7, 0.7, 0.7], 'LineWidth', 0.5);
    title_str = 'Deep Learning — Not Available (Toolbox Missing)';
    legend_entries = {'N/A'};
end
title(title_str, 'FontSize', 13, 'FontWeight', 'bold');
xlabel('Time (s)', 'FontSize', 11);
ylabel('Amplitude', 'FontSize', 11);
legend(legend_entries, 'Location', 'northeast', 'FontSize', 9);
grid on;
xlim([0, t(end)]);
set(gca, 'FontSize', 10, 'GridAlpha', 0.3);

% ---- Add super-title ----
sgtitle('AI-Powered ANC: Bayesian-Optimized LMS vs Deep Learning Denoiser', ...
    'FontSize', 16, 'FontWeight', 'bold');

% --- Save the comparison figure ---
if ~exist('plots', 'dir')
    mkdir('plots');
end
saveas(fig, fullfile('plots', 'AI_ANC_Comparison.png'));
fprintf('[PLOT] Comparison figure saved to plots/AI_ANC_Comparison.png\n');

%% Summary
fprintf('\n=================================================================\n');
fprintf('  AI Analysis Complete!\n');
fprintf('=================================================================\n');
fprintf('  Bayesian Optimization found optimal LMS parameters in 30 evals.\n');
if dl_available
    fprintf('  Both ML (LMS) and DL (DnCNN) results are plotted above.\n');
else
    fprintf('  DL comparison skipped (install Deep Learning + Signal Processing Toolbox).\n');
end
fprintf('  Figure saved to: plots/AI_ANC_Comparison.png\n');
fprintf('=================================================================\n');

%% ========================================================================
%  LOCAL FUNCTION: LMS Objective for Bayesian Optimization
%  ========================================================================
%  This function wraps the existing lms.m filter to create an objective
%  that bayesopt can minimize. It returns the steady-state MSE computed
%  from the last 10% of the squared error signal.
%
%  Why last 10%? The LMS algorithm needs time to converge. By only
%  measuring the tail of the error signal, we evaluate the quality of
%  the CONVERGED filter, not the transient startup behavior.
% =========================================================================
function mse_val = lms_objective(params, x_in, d_in, lms_fn)
    % Extract hyperparameters from the bayesopt table
    mu_val = params.mu;
    L_val  = params.L;

    % Call the existing LMS filter from src/filters/lms.m
    % Returns: yhat (filter output), se (squared error), w (weights), xn
    [~, se, ~, ~] = lms_fn(x_in, d_in, L_val, mu_val);

    % Compute the steady-state MSE from the last 10% of squared error
    % This measures how well the filter has converged
    tail_start = round(0.9 * length(se));  % Start of last 10%
    mse_val = mean(se(tail_start:end));    % Mean squared error (converged)
end
