%% DNN Material Surrogate Verification Script
% Evaluates the trained 3-block ResNet-1D-CNN constitutive surrogate against
% FE2 homogenization test data for both the macroscopic 2nd Piola-Kirchhoff
% stress tensor S and its exact analytical tangent stiffness tensor CM = dS/dC.
%
% Reference:
%   N. Feng, G. Zhang, and K. Khandelwal,
%   "Finite strain FE2 analysis with data-driven homogenization using deep
%    neural networks", Computers & Structures, 263 (2022) 106742.

clc;
clear;

%% Add repository subdirectories to MATLAB path automatically
repo_root = fileparts(mfilename('fullpath'));
addpath(fullfile(repo_root, 'testing_data'));
addpath(fullfile(repo_root, 'trained_model'));

%% Load test data, trained DNN weights, and normalization statistics
load('testing_data.mat');                   % Cmac_test (N x 3), Smac_test (N x 3), CMmac_test (N x 9)
load('final_constrained_model_weights.mat');% model_weights
load('normalization_statistics.mat');       % norm_stat

%% Evaluate across the entire test set
n_samples = size(Cmac_test, 1);
Smac_pred  = zeros(size(Smac_test));
CMmac_pred = zeros(size(CMmac_test));

for i = 1:n_samples
    [S_i, CM_i] = model_reconstruct(Cmac_test(i, :)', model_weights, norm_stat);
    Smac_pred(i, :)  = S_i';
    CMmac_pred(i, :) = CM_i';
end

% Compute overall R^2 and relative L2 error
r2_S  = 1 - sum((Smac_test(:)  - Smac_pred(:)).^2)  / sum((Smac_test(:)  - mean(Smac_test(:))).^2);
r2_CM = 1 - sum((CMmac_test(:) - CMmac_pred(:)).^2) / sum((CMmac_test(:) - mean(CMmac_test(:))).^2);
rel_S  = norm(Smac_test(:)  - Smac_pred(:))  / norm(Smac_test(:));
rel_CM = norm(CMmac_test(:) - CMmac_pred(:)) / norm(CMmac_test(:));

fprintf('Evaluated %d finite-strain test states:\n', n_samples);
fprintf('  Macroscopic Stress S      : R^2 = %.6f | Rel. L2 Error = %.4f%%\n', r2_S,  100 * rel_S);
fprintf('  Material Tangent CM=dS/dC : R^2 = %.6f | Rel. L2 Error = %.4f%%\n', r2_CM, 100 * rel_CM);

%% Plot component-wise comparison for a representative sample
idex = 1;  % Change to randi(n_samples) for a random test state
Smac_vec  = Smac_pred(idex, :)';
CMmac_vec = CMmac_pred(idex, :)';

figure('Name', 'Macroscopic 2nd Piola-Kirchhoff Stress Comparison');
plot(Smac_vec, '-bo', 'LineWidth', 1.6, 'MarkerSize', 6);
hold on;
plot(Smac_test(idex, :), '--rx', 'LineWidth', 1.6, 'MarkerSize', 8);
grid on;
xlabel('Voigt Component Index [S_{11}, S_{21}, S_{22}]');
ylabel('Macroscopic Stress \bar{S}');
title(sprintf('Sample #%d: Reconstructed DNN vs. FE^2 Target Stress', idex));
legend('Reconstructed DNN prediction', 'FE^2 homogenization target', 'Location', 'best');

figure('Name', 'Macroscopic Material Tangent Comparison');
plot(CMmac_vec, '-bo', 'LineWidth', 1.6, 'MarkerSize', 6);
hold on;
plot(CMmac_test(idex, :), '--rx', 'LineWidth', 1.6, 'MarkerSize', 8);
grid on;
xlabel('Material Tangent Component Index (9 components of d\bar{S}/d\bar{C})');
ylabel('Material Tangent \bar{C}_M');
title(sprintf('Sample #%d: Analytical DNN Backprop vs. FE^2 Target Tangent', idex));
legend('Reconstructed DNN prediction', 'FE^2 homogenization target', 'Location', 'best');
