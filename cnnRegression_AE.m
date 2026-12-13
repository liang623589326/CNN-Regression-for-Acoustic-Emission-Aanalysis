%% CNN regression for AE-rate prediction
% Refined version:
%   1. Uses all valid samples; no hard-coded sample count.
%   2. Separates training, validation, and independent test sets.
%   3. Fits normalization parameters using training data only.
%   4. Trains one model; the test set is never used for training.
%   5. Calculates RMSE, MAE, MAPE, MBE, and R^2 safely.
%   6. Saves the trained network, preprocessing parameters, and results.

clear;
close all;
clc;

%% 1. Configuration
dataFile   = 'E:\***\***\AE_rate.xlsx';  % <-- Update this path
sheetName  = 'sheet3';
targetCol  = 'last';                    % Target is the last column
trainRatio = 0.70;
valRatio   = 0.15;                      % Fraction of the complete dataset
randomSeed = 2026;

maxEpochs       = 200;
miniBatchSize   = 32;
initialLearnRate = 1e-2;

outputDir = fullfile(pwd, 'CNN_results');
if ~exist(outputDir, 'dir')
    mkdir(outputDir);
end

rng(randomSeed, 'twister');

%% 2. Load and validate data
if ~isfile(dataFile)
    error('Data file not found: %s', dataFile);
end

data = readmatrix(dataFile, 'Sheet', sheetName);

if isempty(data) || size(data, 2) < 2
    error('The worksheet must contain at least one predictor and one target column.');
end

% Remove rows containing NaN or Inf values.
validRows = all(isfinite(data), 2);
nRemoved = sum(~validRows);
data = data(validRows, :);

if nRemoved > 0
    fprintf('Removed %d row(s) containing NaN or Inf values.\n', nRemoved);
end

X = data(:, 1:end-1);
Y = data(:, end);

[nSamples, nFeatures] = size(X);

if nSamples < 10
    error('Too few valid samples (%d) for a reliable train/validation/test split.', nSamples);
end

fprintf('Valid samples: %d | Predictors: %d\n', nSamples, nFeatures);

%% 3. Split data into training, validation, and test sets
% The test set remains independent and is not used for model selection.
permutation = randperm(nSamples);

nTest = max(1, round((1 - trainRatio) * nSamples));
nTrainVal = nSamples - nTest;
nVal = max(1, round(valRatio * nSamples));
nVal = min(nVal, nTrainVal - 2);

if nVal < 1 || (nTrainVal - nVal) < 2
    error('Insufficient samples for the requested data split.');
end

idxTest  = permutation(1:nTest);
idxVal   = permutation(nTest + 1:nTest + nVal);
idxTrain = permutation(nTest + nVal + 1:end);

XTrain = X(idxTrain, :);
YTrain = Y(idxTrain, :);

XVal = X(idxVal, :);
YVal = Y(idxVal, :);

XTest = X(idxTest, :);
YTest = Y(idxTest, :);

fprintf('Training: %d | Validation: %d | Test: %d\n', ...
    numel(idxTrain), numel(idxVal), numel(idxTest));

%% 4. Normalize data (fit using training data only)
[XTrainNorm, psInput] = mapminmax(XTrain', 0, 1);
XValNorm  = mapminmax('apply', XVal', psInput);
XTestNorm = mapminmax('apply', XTest', psInput);

[YTrainNorm, psOutput] = mapminmax(YTrain', 0, 1);
YValNorm  = mapminmax('apply', YVal', psOutput);
YTestNorm = mapminmax('apply', YTest', psOutput);

% CNN input format: height x width x channels x observations.
XTrainCNN = reshape(single(XTrainNorm), nFeatures, 1, 1, []);
XValCNN   = reshape(single(XValNorm),   nFeatures, 1, 1, []);
XTestCNN  = reshape(single(XTestNorm),  nFeatures, 1, 1, []);

YTrainCNN = single(YTrainNorm(:));
YValCNN   = single(YValNorm(:));
YTestCNN  = single(YTestNorm(:));

%% 5. Define the CNN regression architecture
% Retains the original two-convolution-block design.
kernelSize = min(3, nFeatures);

layers = [
    imageInputLayer([nFeatures, 1, 1], ...
        'Normalization', 'none', 'Name', 'input')

    convolution2dLayer([kernelSize, 1], 8, ...
        'Padding', 'same', 'Name', 'conv1')
    batchNormalizationLayer('Name', 'bn1')
    reluLayer('Name', 'relu1')
    ];

% Apply pooling only when the feature dimension permits it.
if nFeatures >= 2
    layers = [
        layers
        maxPooling2dLayer([2, 1], 'Stride', [1, 1], 'Name', 'pool1')
        ];
end

layers = [
    layers
    convolution2dLayer([kernelSize, 1], 16, ...
        'Padding', 'same', 'Name', 'conv2')
    batchNormalizationLayer('Name', 'bn2')
    reluLayer('Name', 'relu2')
    dropoutLayer(0.2, 'Name', 'dropout')
    fullyConnectedLayer(1, 'Name', 'regression_output')
    regressionLayer('Name', 'regression')
    ];

%% 6. Set training options
effectiveMiniBatchSize = min(miniBatchSize, numel(idxTrain));

options = trainingOptions('sgdm', ...
    'MiniBatchSize', effectiveMiniBatchSize, ...
    'MaxEpochs', maxEpochs, ...
    'InitialLearnRate', initialLearnRate, ...
    'LearnRateSchedule', 'piecewise', ...
    'LearnRateDropFactor', 0.1, ...
    'LearnRateDropPeriod', 50, ...
    'Shuffle', 'every-epoch', ...
    'ValidationData', {XValCNN, YValCNN}, ...
    'ValidationFrequency', max(1, floor(numel(idxTrain) / effectiveMiniBatchSize)), ...
    'ValidationPatience', Inf, ...
    'Plots', 'training-progress', ...
    'Verbose', false);

%% 7. Train the CNN (training data only)
[net, trainingInfo] = trainNetwork(XTrainCNN, YTrainCNN, layers, options);

%% 8. Predict training, validation, and test sets
predTrainNorm = predict(net, XTrainCNN);
predValNorm   = predict(net, XValCNN);
predTestNorm  = predict(net, XTestCNN);

% Convert predictions back to the original target scale.
predTrain = mapminmax('reverse', double(predTrainNorm(:))', psOutput)';
predVal   = mapminmax('reverse', double(predValNorm(:))', psOutput)';
predTest  = mapminmax('reverse', double(predTestNorm(:))', psOutput)';

%% 9. Calculate regression metrics
metricsTrain = calculateMetrics(YTrain, predTrain);
metricsVal   = calculateMetrics(YVal, predVal);
metricsTest  = calculateMetrics(YTest, predTest);

metricNames = {'RMSE'; 'MAE'; 'MAPE (%)'; 'MBE'; 'R^2'};
metricTable = table(metricNames, ...
    [metricsTrain.RMSE; metricsTrain.MAE; metricsTrain.MAPE; metricsTrain.MBE; metricsTrain.R2], ...
    [metricsVal.RMSE; metricsVal.MAE; metricsVal.MAPE; metricsVal.MBE; metricsVal.R2], ...
    [metricsTest.RMSE; metricsTest.MAE; metricsTest.MAPE; metricsTest.MBE; metricsTest.R2], ...
    'VariableNames', {'Metric', 'Training', 'Validation', 'Test'});

disp('Regression performance:');
disp(metricTable);

%% 10. Plot measured versus predicted values
splitNames = {'Training', 'Validation', 'Test'};
actualSets = {YTrain, YVal, YTest};
predSets   = {predTrain, predVal, predTest};
metricSets = {metricsTrain, metricsVal, metricsTest};

for k = 1:numel(splitNames)
    figure('Color', 'w', 'Name', [splitNames{k}, ' prediction comparison']);

    plot(actualSets{k}, 'r-*', 'LineWidth', 1.1, 'MarkerSize', 5);
    hold on;
    plot(predSets{k}, 'b-o', 'LineWidth', 1.1, 'MarkerSize', 4);

    xlabel('Sample');
    ylabel('Target');
    title(sprintf('%s set (RMSE = %.4g, R^2 = %.4f)', ...
        splitNames{k}, metricSets{k}.RMSE, metricSets{k}.R2));
    legend('Measured', 'Predicted', 'Location', 'best');
    grid on;
    box on;

    exportgraphics(gcf, fullfile(outputDir, ...
        [lower(splitNames{k}), '_prediction_comparison.png']), 'Resolution', 300);
end

%% 11. Plot measured-versus-predicted scatter plots
for k = 1:numel(splitNames)
    figure('Color', 'w', 'Name', [splitNames{k}, ' regression scatter']);

    scatter(actualSets{k}, predSets{k}, 48, 'filled', ...
        'MarkerEdgeColor', [0.1 0.1 0.1]);
    hold on;

    allValues = [actualSets{k}(:); predSets{k}(:)];
    valueMin = min(allValues);
    valueMax = max(allValues);

    if valueMin == valueMax
        margin = max(abs(valueMin) * 0.05, 1);
    else
        margin = 0.05 * (valueMax - valueMin);
    end

    axisLimits = [valueMin - margin, valueMax + margin];
    plot(axisLimits, axisLimits, 'k--', 'LineWidth', 1.5);

    % Relative-error lines are meaningful when the target values are positive.
    if all(actualSets{k} > 0) && axisLimits(1) >= 0
        xLine = linspace(max(0, axisLimits(1)), axisLimits(2), 100);
        plot(xLine, 1.3 * xLine, '--', 'Color', [0 0.5 0], 'LineWidth', 1.3);
        plot(xLine, 0.7 * xLine, '--', 'Color', [0 0.5 0], 'LineWidth', 1.3);
    end

    xlim(axisLimits);
    ylim(axisLimits);
    axis square;
    grid on;
    box on;

    xlabel('Actual');
    ylabel('Predicted');
    title(sprintf('%s set: R^2 = %.4f, RMSE = %.4g', ...
        splitNames{k}, metricSets{k}.R2, metricSets{k}.RMSE));

    exportgraphics(gcf, fullfile(outputDir, ...
        [lower(splitNames{k}), '_regression_scatter.png']), 'Resolution', 300);
end

%% 12. Plot training and validation curves
if isfield(trainingInfo, 'TrainingLoss') && ~isempty(trainingInfo.TrainingLoss)
    figure('Color', 'w', 'Name', 'Training and validation loss');

    plot(trainingInfo.TrainingLoss, 'b-', 'LineWidth', 1.5);
    hold on;

    if isfield(trainingInfo, 'ValidationLoss') && ...
            ~isempty(trainingInfo.ValidationLoss)
        plot(trainingInfo.ValidationLoss, 'r-', 'LineWidth', 1.5);
        legend('Training loss', 'Validation loss', 'Location', 'best');
    else
        legend('Training loss', 'Location', 'best');
    end

    xlabel('Iteration');
    ylabel('Loss');
    title('CNN training progress');
    grid on;
    box on;

    exportgraphics(gcf, fullfile(outputDir, 'training_loss.png'), 'Resolution', 300);
end

%% 13. Save model, preprocessing parameters, predictions, and metrics
modelFile = fullfile(outputDir, 'CNN_regression_model.mat');

save(modelFile, 'net', 'trainingInfo', 'psInput', 'psOutput', ...
    'idxTrain', 'idxVal', 'idxTest', 'metricTable', ...
    'YTrain', 'YVal', 'YTest', 'predTrain', 'predVal', 'predTest', ...
    'layers', 'options');

writetable(metricTable, fullfile(outputDir, 'regression_metrics.xlsx'));

fprintf('\nModel and results saved to:\n%s\n', outputDir);

%% Local function: regression performance metrics
function metrics = calculateMetrics(actual, predicted)

    actual = double(actual(:));
    predicted = double(predicted(:));

    residual = predicted - actual;

    metrics.RMSE = sqrt(mean(residual.^2));
    metrics.MAE  = mean(abs(residual));
    metrics.MBE  = mean(residual);

    % Exclude zero (or numerically near-zero) actual values from MAPE.
    tolerance = eps(max(1, max(abs(actual))));
    nonzeroIdx = abs(actual) > tolerance;

    if any(nonzeroIdx)
        metrics.MAPE = mean(abs(residual(nonzeroIdx) ./ actual(nonzeroIdx))) * 100;
    else
        metrics.MAPE = NaN;
        warning('MAPE is undefined because all actual values are zero or near zero.');
    end

    totalSumSquares = sum((actual - mean(actual)).^2);
    if totalSumSquares > 0
        metrics.R2 = 1 - sum(residual.^2) / totalSumSquares;
    else
        metrics.R2 = NaN;
        warning('R-squared is undefined because the actual values are constant.');
    end
end
