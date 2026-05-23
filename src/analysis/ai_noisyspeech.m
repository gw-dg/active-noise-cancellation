function ai_noisyspeech(s, x, Pw, c)
% AI-powered noise reduction on noisy speech using Bayesian Optimization + Deep Learning
%
% This function performs two AI-based denoising approaches on the noisy speech:
%   1. Machine Learning: Bayesian Optimization to find optimal LMS parameters
%   2. Deep Learning: STFT-based fully-connected denoising network
%
% Inputs:
%   s    : [Nx1] vector of the clean speech signal (or recorded audio)
%   x    : [Nx1] vector of the noise signal
%   Pw   : [Lx1] impulse response of the primary path
%   c    : [struct] containing configuration parameters
%
% Outputs:
%   Saves ai_cleaned_lms.mat and ai_cleaned_dl.mat to data/ folder
%   Generates comparison plots saved to plots/ folder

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
fs = 8000;                     % sample rate
fx = filter(Pw, 1, x);        % noise filtered through primary path
d  = s + fx;                   % noisy signal d(n) = speech + filtered noise

% create function handle to local lms.m (avoids name collision with
% removed Communications Toolbox 'lms' function)
lms_fn = @lms; %#ok<REMFF>

fprintf('[AI] Starting AI-powered noise reduction...\n');
fprintf('[AI] Signal length: %d samples (%.2f seconds)\n', length(d), length(d)/fs);

%% ====================================================================
%  STEP 1: BAYESIAN OPTIMIZATION OF LMS PARAMETERS
% =====================================================================
fprintf('[AI] Step 1: Bayesian Optimization of LMS parameters...\n');

% use first 1 second for fast optimization
snippet_len = min(8000, length(d));
x_snippet = x(1:snippet_len);
d_snippet = d(1:snippet_len);

% define optimizable variables
mu_var = optimizableVariable('mu', [0.001, 0.1], 'Transform', 'log');
L_var  = optimizableVariable('L',  [16, 128],    'Type', 'integer');

% objective function: steady-state MSE from last 10% of error
objectiveFcn = @(params) ai_lms_objective(params, x_snippet, d_snippet, lms_fn);

% run bayesian optimization
results = bayesopt(objectiveFcn, [mu_var, L_var], ...
    'MaxObjectiveEvaluations', 30, ...
    'IsObjectiveDeterministic', false, ...
    'AcquisitionFunctionName', 'expected-improvement-plus', ...
    'PlotFcn', 'all', ...
    'Verbose', 1);

% extract optimal parameters
best = bestPoint(results);
opt_mu = best.mu;
opt_L  = best.L;

fprintf('[AI] Optimal LMS: mu* = %.6f, L* = %d\n', opt_mu, opt_L);

% run optimized LMS on full signal
[yhat_lms, ~, ~, ~] = lms_fn(x, d, opt_L, opt_mu);
e_lms = d - yhat_lms;  % cleaned signal (error = speech estimate)

% save ML-cleaned audio
ai_cleaned_lms = e_lms;
save(fullfile(c.data_path, 'ai_cleaned_lms.mat'), 'ai_cleaned_lms');
fprintf('[AI] ML-cleaned audio saved to data/ai_cleaned_lms.mat\n');

%% ====================================================================
%  STEP 2: DEEP LEARNING — STFT-BASED DENOISER
% =====================================================================
fprintf('[AI] Step 2: Training STFT-based deep learning denoiser...\n');

try
    % STFT parameters
    winLength   = 256;
    fftLength   = 256;
    overlapLen  = round(0.75 * winLength);
    win         = hamming(winLength, 'periodic');
    numFeatures = fftLength/2 + 1;
    numSegments = 8;

    % compute STFT
    noisySTFT = stft(d, 'Window', win, 'OverlapLength', overlapLen, 'FFTLength', fftLength);
    noisyMag   = abs(noisySTFT(1:numFeatures, :));
    cleanSTFT = stft(s, 'Window', win, 'OverlapLength', overlapLen, 'FFTLength', fftLength);
    cleanMag   = abs(cleanSTFT(1:numFeatures, :));
    noisyPhase = angle(noisySTFT(1:numFeatures, :));

    % build training data (8-frame sliding windows)
    noisyMagPad = [noisyMag(:, 1:numSegments-1), noisyMag];
    numWindows  = size(noisyMag, 2);

    predictors = zeros(numFeatures, numSegments, 1, numWindows, 'single');
    for idx = 1:numWindows
        predictors(:, :, 1, idx) = noisyMagPad(:, idx:idx+numSegments-1);
    end
    targets = reshape(single(cleanMag), [numFeatures, 1, 1, numWindows]);

    % normalize
    noisyMean = mean(predictors(:));
    noisyStd  = max(std(predictors(:)), 1e-10);
    cleanMean = mean(targets(:));
    cleanStd  = max(std(targets(:)), 1e-10);
    predictors = (predictors - noisyMean) / noisyStd;
    targets    = (targets - cleanMean) / cleanStd;

    % define network
    layers = [
        imageInputLayer([numFeatures numSegments 1], 'Normalization', 'none', 'Name', 'input')
        flattenLayer('Name', 'flatten')
        fullyConnectedLayer(1024, 'Name', 'fc1')
        reluLayer('Name', 'relu1')
        fullyConnectedLayer(512, 'Name', 'fc2')
        reluLayer('Name', 'relu2')
        fullyConnectedLayer(numFeatures, 'Name', 'fc3')
        regressionLayer('Name', 'output')
    ];

    options = trainingOptions('adam', ...
        'MaxEpochs', 3, ...
        'MiniBatchSize', 128, ...
        'InitialLearnRate', 1e-3, ...
        'Shuffle', 'every-epoch', ...
        'Verbose', true, ...
        'Plots', 'training-progress');

    % train
    targetsTrain = squeeze(targets)';
    [denoiseNet, ~] = trainNetwork(predictors, targetsTrain, layers, options);

    % predict and reconstruct
    denoisedMag = predict(denoiseNet, predictors);
    denoisedMag = denoisedMag' * cleanStd + cleanMean;
    denoisedSTFT = denoisedMag .* exp(1j * noisyPhase);
    denoisedSTFT_full = [denoisedSTFT; conj(denoisedSTFT(end-1:-1:2, :))];
    dl_cleaned = istft(denoisedSTFT_full, 'Window', win, ...
        'OverlapLength', overlapLen, 'FFTLength', fftLength, ...
        'ConjugateSymmetric', true);
    dl_cleaned = real(dl_cleaned(:));

    % handle length mismatch
    min_len = min(length(dl_cleaned), length(d));
    dl_cleaned = dl_cleaned(1:min_len);

    dl_available = true;
    fprintf('[AI] DL denoising complete.\n');

catch ME
    fprintf('[AI] DL denoising failed: %s\n', ME.message);
    dl_cleaned = zeros(size(d));
    dl_available = false;
end

% save DL-cleaned audio
ai_cleaned_dl = dl_cleaned;
save(fullfile(c.data_path, 'ai_cleaned_dl.mat'), 'ai_cleaned_dl');
fprintf('[AI] DL-cleaned audio saved to data/ai_cleaned_dl.mat\n');

%% ====================================================================
%  STEP 3: VISUALIZATION & SNR METRICS
% =====================================================================

% compute SNR
noise_power = var(fx);
snr_input = 10 * log10(var(s) / var(fx));

lms_residual_power = var(e_lms - s);
snr_lms = 10 * log10(noise_power / lms_residual_power);

fprintf('\n[AI] ======================================================\n');
fprintf('[AI]  SIGNAL-TO-NOISE RATIO ANALYSIS\n');
fprintf('[AI] ======================================================\n');
fprintf('[AI]  Input SNR                        : %+.2f dB\n', snr_input);
fprintf('[AI]  ML-Optimized LMS (mu=%.4f, L=%d) : %+.2f dB  (+%.1f dB)\n', ...
    opt_mu, opt_L, snr_lms, snr_lms - snr_input);

if dl_available
    s_trim = s(1:min_len);
    fx_trim = fx(1:min_len);
    dl_residual_power = var(dl_cleaned - s_trim);
    noise_power_trim = var(fx_trim);
    snr_dl = 10 * log10(noise_power_trim / dl_residual_power);
    fprintf('[AI]  Deep Learning (STFT-FC)          : %+.2f dB  (+%.1f dB)\n', ...
        snr_dl, snr_dl - snr_input);
end
fprintf('[AI] ======================================================\n');

% create comparison figure
N_samples = length(d);
t = (0:N_samples-1) / fs;

fig = figure('Name', 'AI ANC Comparison', 'NumberTitle', 'off', ...
    'Position', [100, 100, 1200, 800], 'Color', 'w');

subplot(3,1,1);
plot(t, d, 'Color', [0.85 0.33 0.10], 'LineWidth', 0.5); hold on;
plot(t, s, 'Color', [0.5 0.5 0.5 0.4], 'LineWidth', 0.5); hold off;
title('Original Noisy Signal', 'FontSize', 13, 'FontWeight', 'bold');
xlabel('Time (s)'); ylabel('Amplitude');
legend('Noisy d(n)', 'Clean s(n)'); grid on;

subplot(3,1,2);
plot(t, e_lms, 'Color', [0.00 0.45 0.74], 'LineWidth', 0.5); hold on;
plot(t, s, 'Color', [0.5 0.5 0.5 0.4], 'LineWidth', 0.5); hold off;
title(sprintf('ML-Optimized LMS (\\mu^*=%.4f, L^*=%d) | SNR: %+.1f dB', ...
    opt_mu, opt_L, snr_lms), 'FontSize', 13, 'FontWeight', 'bold');
xlabel('Time (s)'); ylabel('Amplitude');
legend('LMS e(n)', 'Clean s(n)'); grid on;

subplot(3,1,3);
if dl_available
    t_dl = (0:length(dl_cleaned)-1) / fs;
    plot(t_dl, dl_cleaned, 'Color', [0.47 0.67 0.19], 'LineWidth', 0.5); hold on;
    plot(t_dl, s_trim, 'Color', [0.5 0.5 0.5 0.4], 'LineWidth', 0.5); hold off;
    title(sprintf('Deep Learning Denoised | SNR: %+.1f dB', snr_dl), ...
        'FontSize', 13, 'FontWeight', 'bold');
    legend('DL Cleaned', 'Clean s(n)');
else
    plot(t, d, 'Color', [0.7 0.7 0.7], 'LineWidth', 0.5);
    title('Deep Learning — Not Available', 'FontSize', 13, 'FontWeight', 'bold');
    legend('N/A');
end
xlabel('Time (s)'); ylabel('Amplitude'); grid on;

sgtitle('AI-Powered ANC: ML vs Deep Learning', 'FontSize', 16, 'FontWeight', 'bold');

% save figure
saveas(fig, fullfile(c.plot_path, 'AI_ANC_Comparison.png'));
fprintf('[AI] Comparison figure saved to %s\n', fullfile(c.plot_path, 'AI_ANC_Comparison.png'));
fprintf('[AI] AI noise reduction complete.\n');

end

%% ====================================================================
%  LOCAL FUNCTION: LMS Objective for Bayesian Optimization
% =====================================================================
function mse_val = ai_lms_objective(params, x_in, d_in, lms_fn)
    mu_val = params.mu;
    L_val  = params.L;
    [~, se, ~, ~] = lms_fn(x_in, d_in, L_val, mu_val);
    tail_start = round(0.9 * length(se));
    mse_val = mean(se(tail_start:end));
end
