function dl_noisyspeech(s, x, Pw, c)
% DL-powered noise reduction using STFT-based deep learning denoiser
%
% Trains a fully-connected regression network on STFT magnitude spectrograms
% to learn the mapping from noisy to clean speech, then reconstructs the
% denoised time-domain signal using ISTFT.
%
% Inputs:
%   s    : [Nx1] vector of the clean speech signal (or recorded audio)
%   x    : [Nx1] vector of the noise signal
%   Pw   : [Lx1] impulse response of the primary path
%   c    : [struct] containing configuration parameters
%
% Output:
%   Saves ai_cleaned_dl.mat to data/ folder
%   Generates training progress plot and comparison figure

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

fprintf('[DL] Starting STFT-based deep learning denoiser...\n');
fprintf('[DL] Signal: %d samples (%.2f seconds)\n', length(d), length(d)/fs);

% STFT parameters (matching MathWorks example for 8 kHz speech)
winLength   = 256;
fftLength   = 256;
overlapLen  = round(0.75 * winLength);
win         = hamming(winLength, 'periodic');
numFeatures = fftLength/2 + 1;     % 129 frequency bins
numSegments = 8;                    % 8 consecutive STFT frames per input

fprintf('[DL] STFT: window=%d, FFT=%d, overlap=%d\n', winLength, fftLength, overlapLen);

% compute STFT of noisy and clean signals
fprintf('[DL] Computing STFT...\n');
noisySTFT  = stft(d, 'Window', win, 'OverlapLength', overlapLen, 'FFTLength', fftLength);
noisyMag   = abs(noisySTFT(1:numFeatures, :));
cleanSTFT  = stft(s, 'Window', win, 'OverlapLength', overlapLen, 'FFTLength', fftLength);
cleanMag   = abs(cleanSTFT(1:numFeatures, :));
noisyPhase = angle(noisySTFT(1:numFeatures, :));

% build training data (8-frame sliding windows)
fprintf('[DL] Building training data...\n');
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

fprintf('[DL] Training data: %d samples, %d frequency bins\n', numWindows, numFeatures);

% define fully-connected regression network
fprintf('[DL] Defining network architecture...\n');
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

% training options
options = trainingOptions('adam', ...
    'MaxEpochs', 3, ...
    'MiniBatchSize', 128, ...
    'InitialLearnRate', 1e-3, ...
    'Shuffle', 'every-epoch', ...
    'Verbose', true, ...
    'Plots', 'training-progress');

% train the network
fprintf('[DL] Training network (3 epochs)...\n');
targetsTrain = squeeze(targets)';
[denoiseNet, info] = trainNetwork(predictors, targetsTrain, layers, options);
fprintf('[DL] Training complete. Final RMSE: %.6f\n', info.TrainingRMSE(end));

% predict denoised magnitudes
fprintf('[DL] Denoising with trained network...\n');
denoisedMag = predict(denoiseNet, predictors);
denoisedMag = denoisedMag' * cleanStd + cleanMean;

% reconstruct time-domain signal via ISTFT
denoisedSTFT = denoisedMag .* exp(1j * noisyPhase);
denoisedSTFT_full = [denoisedSTFT; conj(denoisedSTFT(end-1:-1:2, :))];
dl_cleaned = istft(denoisedSTFT_full, 'Window', win, ...
    'OverlapLength', overlapLen, 'FFTLength', fftLength, ...
    'ConjugateSymmetric', true);
dl_cleaned = real(dl_cleaned(:));

% handle length mismatch
min_len = min(length(dl_cleaned), length(d));
dl_cleaned = dl_cleaned(1:min_len);
s_trim  = s(1:min_len);
fx_trim = fx(1:min_len);
d_trim  = d(1:min_len);

% compute SNR
snr_input = 10 * log10(var(s) / var(fx));
snr_dl = 10 * log10(var(fx_trim) / var(dl_cleaned - s_trim));

fprintf('[DL] Input SNR: %+.2f dB → Output SNR: %+.2f dB (Improvement: %+.1f dB)\n', ...
    snr_input, snr_dl, snr_dl - snr_input);

% save cleaned audio
ai_cleaned_dl = dl_cleaned;
save(fullfile(c.data_path, 'ai_cleaned_dl.mat'), 'ai_cleaned_dl');
fprintf('[DL] Saved to data/ai_cleaned_dl.mat\n');

% save noisy signal for comparison
original_noisy = d;
save(fullfile(c.data_path, 'original_noisy.mat'), 'original_noisy');

% plot comparison
t_dl = (0:min_len-1) / fs;
fig = figure('Name', 'DL STFT-Based Denoiser', 'NumberTitle', 'off', ...
    'Position', [100, 100, 1000, 500], 'Color', 'w');

subplot(2,1,1);
plot((0:length(d)-1)/fs, d, 'Color', [0.85 0.33 0.10], 'LineWidth', 0.5); hold on;
plot((0:length(s)-1)/fs, s, 'Color', [0.5 0.5 0.5 0.4], 'LineWidth', 0.5); hold off;
title('Original Noisy Signal', 'FontSize', 13, 'FontWeight', 'bold');
xlabel('Time (s)'); ylabel('Amplitude');
legend('Noisy d(n)', 'Clean s(n)'); grid on;

subplot(2,1,2);
plot(t_dl, dl_cleaned, 'Color', [0.47 0.67 0.19], 'LineWidth', 0.5); hold on;
plot(t_dl, s_trim, 'Color', [0.5 0.5 0.5 0.4], 'LineWidth', 0.5); hold off;
title(sprintf('Deep Learning Denoised (STFT-FC Network) | SNR: %+.1f dB', snr_dl), ...
    'FontSize', 13, 'FontWeight', 'bold');
xlabel('Time (s)'); ylabel('Amplitude');
legend('DL Cleaned', 'Clean s(n)'); grid on;

sgtitle('DL: STFT-Based Deep Learning Denoiser', 'FontSize', 15, 'FontWeight', 'bold');
saveas(fig, fullfile(c.plot_path, 'DL_STFT_Denoiser.png'));
fprintf('[DL] Plot saved to %s\n', fullfile(c.plot_path, 'DL_STFT_Denoiser.png'));
fprintf('[DL] DL noise reduction complete.\n');

end
