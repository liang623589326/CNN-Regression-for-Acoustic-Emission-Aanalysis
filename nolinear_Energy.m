%% Nonlinear modelling of AE energy versus stress level
% Refined script:
%   - Reads data dynamically and validates it.
%   - Fits Dai and Ohtsu models independently for four mixtures.
%   - Calculates R^2, RMSE and MAE consistently from observed values.
%   - Uses fitted Ohtsu parameters (does not overwrite them with examples).
%   - Corrects variable/axis inconsistencies in plotting.
%   - Calculates normalized model-sensitivity curves and their cumulative
%     integrals. These are NOT probability densities unless a probabilistic
%     interpretation is independently justified.
%   - Fits and evaluates fourth-order polynomials.
%
% Required toolbox: Statistics and Machine Learning Toolbox (nlinfit).
% Update dataFile and, if needed, the worksheet column names below.

clear;
close all;
clc;

%% 1. User settings
dataFile = 'E:\***\***\AEdata.xlsx';   % <-- Update this path
sheetName = 1;

stressColumn = 'Stress';
energyColumns = {'x035Energy', 'x04Energy', 'x045Energy', 'x05Energy'};
seriesLabels = {'0.35F0S0', '0.4F0S0', '0.45F0S0', '0.5F0S0'};

outputDir = fullfile(pwd, 'Energy_Model_Results');
if ~exist(outputDir, 'dir')
    mkdir(outputDir);
end

% Figure appearance
fontName = 'Times New Roman';
fontSize = 18;
lineWidth = 2;
markerSize = 40;

colors = [0.85 0.10 0.10;
          0.10 0.55 0.20;
          0.10 0.30 0.85;
          0.70 0.10 0.65];

markers = {'o', '^', 'v', '<'};
nSeries = numel(energyColumns);

%% 2. Read and validate data
if ~isfile(dataFile)
    error('Data file does not exist. Please update dataFile:\n%s', dataFile);
end

data = readtable(dataFile, 'Sheet', sheetName, ...
    'VariableNamingRule', 'preserve');

requiredNames = [{stressColumn}, energyColumns];
missingNames = setdiff(requiredNames, data.Properties.VariableNames);

if ~isempty(missingNames)
    error('Missing required Excel column(s): %s', strjoin(missingNames, ', '));
end

stress = data.(stressColumn);
energy = zeros(height(data), nSeries);

for k = 1:nSeries
    energy(:, k) = data.(energyColumns{k});
end

% Retain only rows complete for all five variables.
validRows = isfinite(stress) & all(isfinite(energy), 2);
if any(~validRows)
    fprintf('Removed %d row(s) containing missing or non-finite values.\n', ...
        sum(~validRows));
end

stress = stress(validRows);
energy = energy(validRows, :);

% Sort all observations by increasing stress.
[stress, sortIdx] = sort(stress(:));
energy = energy(sortIdx, :);

nObs = numel(stress);
if nObs < 5
    error('At least five valid observations are required for the fourth-order polynomial fit.');
end

if numel(unique(stress)) < 2
    error('Stress values must contain at least two distinct values.');
end

if any(energy(:) < 0)
    warning('Negative AE energy values were found. Check the input data and model suitability.');
end

%% 3. Define nonlinear models
% Dai model: stress = a*energy + b*log10(1 + c*energy)
daiModel = @(p, E) p(1).*E + p(2).*log10(1 + p(3).*E);

% Ohtsu model: energy = a*stress^b*exp(c*stress)
ohtsuModel = @(p, S) p(1).*S.^p(2).*exp(p(3).*S);

% Numerical fitting options
fitOptions = statset('nlinfit');
fitOptions.MaxIter = 1000;
fitOptions.TolFun = 1e-10;
fitOptions.TolX = 1e-10;

%% 4. Fit Dai and Ohtsu models
daiParams = nan(nSeries, 3);
ohtsuParams = nan(nSeries, 3);

daiPredStress = nan(nObs, nSeries);
ohtsuPredEnergy = nan(nObs, nSeries);

daiMetrics = repmat(struct('R2', NaN, 'RMSE', NaN, 'MAE', NaN), nSeries, 1);
ohtsuMetrics = repmat(struct('R2', NaN, 'RMSE', NaN, 'MAE', NaN), nSeries, 1);

for k = 1:nSeries
    E = energy(:, k);

    %% Dai model: predict stress from energy
    % The logarithm requires 1 + p(3)*E > 0. A positive p(3) is imposed
    % through a log-parameter transformation.
    daiTransformed = @(q, x) daiModel([q(1), q(2), exp(q(3))], x);

    initialDai = [max(range(stress), eps) / max(range(E), eps), ...
                  max(range(stress), eps), log(1 / max(max(E), 1))];

    try
        qDai = nlinfit(E, stress, daiTransformed, initialDai, fitOptions);
        pDai = [qDai(1), qDai(2), exp(qDai(3))];

        daiParams(k, :) = pDai;
        daiPredStress(:, k) = daiModel(pDai, E);
        daiMetrics(k) = regressionMetrics(stress, daiPredStress(:, k));
    catch ME
        warning('Dai fit failed for %s: %s', seriesLabels{k}, ME.message);
    end

    %% Ohtsu model: predict energy from stress
    % Fit only positive stress observations because stress^b is not
    % generally defined as a real-valued function for negative stress.
    positiveStress = stress > 0;

    if sum(positiveStress) < 4
        warning('Ohtsu fit skipped for %s: fewer than four positive stress values.', ...
            seriesLabels{k});
        continue;
    end

    Sfit = stress(positiveStress);
    Efit = E(positiveStress);

    % Positive a is imposed using a logarithmic parameter transformation.
    ohtsuTransformed = @(q, x) ohtsuModel([exp(q(1)), q(2), q(3)], x);

    positiveEnergy = Efit(Efit > 0);
    if isempty(positiveEnergy)
        warning('Ohtsu fit skipped for %s: energy values are not positive.', ...
            seriesLabels{k});
        continue;
    end

    a0 = median(positiveEnergy) / max(median(Sfit)^1.5, eps);
    initialOhtsu = [log(max(a0, eps)), 1.5, 0];

    try
        qOhtsu = nlinfit(Sfit, Efit, ohtsuTransformed, ...
            initialOhtsu, fitOptions);
        pOhtsu = [exp(qOhtsu(1)), qOhtsu(2), qOhtsu(3)];

        ohtsuParams(k, :) = pOhtsu;
        ohtsuPredEnergy(:, k) = ohtsuModel(pOhtsu, stress);
        ohtsuMetrics(k) = regressionMetrics(E, ohtsuPredEnergy(:, k));
    catch ME
        warning('Ohtsu fit failed for %s: %s', seriesLabels{k}, ME.message);
    end
end

%% 5. Display parameter estimates and goodness-of-fit statistics
series = string(seriesLabels(:));

daiResults = table(series, daiParams(:,1), daiParams(:,2), daiParams(:,3), ...
    [daiMetrics.R2]', [daiMetrics.RMSE]', [daiMetrics.MAE]', ...
    'VariableNames', {'Series','a','b','c','R2','RMSE','MAE'});

ohtsuResults = table(series, ohtsuParams(:,1), ohtsuParams(:,2), ohtsuParams(:,3), ...
    [ohtsuMetrics.R2]', [ohtsuMetrics.RMSE]', [ohtsuMetrics.MAE]', ...
    'VariableNames', {'Series','a','b','c','R2','RMSE','MAE'});

disp('Dai model: stress predicted from energy');
disp(daiResults);

disp('Ohtsu model: energy predicted from stress');
disp(ohtsuResults);

writetable(daiResults, fullfile(outputDir, 'Dai_model_parameters.xlsx'));
writetable(ohtsuResults, fullfile(outputDir, 'Ohtsu_model_parameters.xlsx'));

%% 6. Plot original stress-energy data
fig = figure('Color', 'w', 'Name', 'AE energy versus stress');
ax = axes(fig);
hold(ax, 'on');

for k = 1:nSeries
    scatter(ax, stress, energy(:, k), markerSize, markers{k}, ...
        'MarkerFaceColor', colors(k, :), ...
        'MarkerEdgeColor', colors(k, :), ...
        'DisplayName', seriesLabels{k});
end

formatAxes(ax, fontName, fontSize, lineWidth);
xlabel(ax, 'Stress level', 'FontName', fontName, 'FontSize', fontSize);
ylabel(ax, 'Energy', 'FontName', fontName, 'FontSize', fontSize);
legend(ax, 'Location', 'north', 'NumColumns', 2, 'Box', 'off');
axis(ax, 'square');
saveFigure(fig, outputDir, '01_Experimental_Energy_Stress');

%% 7. Plot Dai model fits
% Dai model predicts stress from energy. Therefore, the horizontal
% coordinate of the fitted curve is predicted stress and the vertical
% coordinate is energy.
fig = figure('Color', 'w', 'Name', 'Dai model fit');
ax = axes(fig);
hold(ax, 'on');

for k = 1:nSeries
    scatter(ax, stress, energy(:, k), markerSize, markers{k}, ...
        'MarkerFaceColor', colors(k, :), ...
        'MarkerEdgeColor', colors(k, :), ...
        'DisplayName', seriesLabels{k});

    if all(isfinite(daiParams(k, :)))
        [Ecurve, idx] = sort(energy(:, k));
        Scurve = daiModel(daiParams(k, :), Ecurve);
        plot(ax, Scurve, Ecurve, '-', 'Color', colors(k, :), ...
            'LineWidth', lineWidth, 'HandleVisibility', 'off');
    end
end

formatAxes(ax, fontName, fontSize, lineWidth);
xlabel(ax, 'Stress level', 'FontName', fontName, 'FontSize', fontSize);
ylabel(ax, 'Energy', 'FontName', fontName, 'FontSize', fontSize);
legend(ax, 'Location', 'north', 'NumColumns', 2, 'Box', 'off');
axis(ax, 'square');
saveFigure(fig, outputDir, '02_Dai_Model_Fit');

%% 8. Plot Ohtsu model fits
fig = figure('Color', 'w', 'Name', 'Ohtsu model fit');
ax = axes(fig);
hold(ax, 'on');

stressGrid = linspace(min(stress), max(stress), 300)';

for k = 1:nSeries
    scatter(ax, stress, energy(:, k), markerSize, markers{k}, ...
        'MarkerFaceColor', colors(k, :), ...
        'MarkerEdgeColor', colors(k, :), ...
        'DisplayName', seriesLabels{k});

    if all(isfinite(ohtsuParams(k, :)))
        validGrid = stressGrid > 0;
        fittedCurve = ohtsuModel(ohtsuParams(k, :), stressGrid(validGrid));
        plot(ax, stressGrid(validGrid), fittedCurve, '--', ...
            'Color', colors(k, :), 'LineWidth', lineWidth, ...
            'HandleVisibility', 'off');
    end
end

formatAxes(ax, fontName, fontSize, lineWidth);
xlabel(ax, 'Stress level', 'FontName', fontName, 'FontSize', fontSize);
ylabel(ax, 'Energy', 'FontName', fontName, 'FontSize', fontSize);
legend(ax, 'Location', 'north', 'NumColumns', 2, 'Box', 'off');
axis(ax, 'square');
saveFigure(fig, outputDir, '03_Ohtsu_Model_Fit');

%% 9. Model-based normalized sensitivity curves and cumulative integrals
% Both models are converted to energy as a function of stress:
%   Dai: numerically invert stress = f(energy).
%   Ohtsu: energy = g(stress).
%
% The derivative dE/dStress describes model sensitivity. Its normalized
% integral is plotted for comparison. It should not automatically be
% interpreted as a probability density or damage probability distribution.

stressGrid = linspace(min(stress), max(stress), 500)';
sensitivity = nan(numel(stressGrid), nSeries, 2);
cumulativeSensitivity = nan(numel(stressGrid), nSeries, 2);

for k = 1:nSeries
    %% Dai inverse curve
    if all(isfinite(daiParams(k, :)))
        Edata = energy(:, k);
        SfromE = daiModel(daiParams(k, :), Edata);

        % Inversion requires a monotonic relationship over the observed range.
        [Ssorted, order] = sort(SfromE);
        Esorted = Edata(order);

        [Sunique, uniqueIdx] = unique(Ssorted, 'stable');
        Eunique = Esorted(uniqueIdx);

        if numel(Sunique) >= 2 && all(diff(Sunique) > 0)
            E_Dai_grid = interp1(Sunique, Eunique, stressGrid, 'linear', NaN);
            dE_dS_Dai = gradient(E_Dai_grid, stressGrid);

            sensitivity(:, k, 1) = normalizeSensitivity(stressGrid, dE_dS_Dai);
            cumulativeSensitivity(:, k, 1) = cumulativeFromSensitivity( ...
                stressGrid, sensitivity(:, k, 1));
        else
            warning('Dai inverse curve for %s is not sufficiently monotonic; sensitivity omitted.', ...
                seriesLabels{k});
        end
    end

    %% Ohtsu curve
    if all(isfinite(ohtsuParams(k, :))) && all(stressGrid > 0)
        E_Ohtsu_grid = ohtsuModel(ohtsuParams(k, :), stressGrid);
        dE_dS_Ohtsu = gradient(E_Ohtsu_grid, stressGrid);

        sensitivity(:, k, 2) = normalizeSensitivity(stressGrid, dE_dS_Ohtsu);
        cumulativeSensitivity(:, k, 2) = cumulativeFromSensitivity( ...
            stressGrid, sensitivity(:, k, 2));
    end
end

% Dai normalized sensitivity
fig = figure('Color', 'w', 'Name', 'Dai normalized sensitivity');
ax = axes(fig);
hold(ax, 'on');

for k = 1:nSeries
    if any(isfinite(sensitivity(:, k, 1)))
        plot(ax, stressGrid, sensitivity(:, k, 1), ...
            [markers{k}, '--'], 'Color', colors(k, :), ...
            'LineWidth', 1.6, 'MarkerIndices', 1:50:numel(stressGrid), ...
            'DisplayName', seriesLabels{k});
    end
end

formatAxes(ax, fontName, fontSize, lineWidth);
xlabel(ax, 'Stress level', 'FontName', fontName, 'FontSize', fontSize);
ylabel(ax, 'Normalized sensitivity', 'FontName', fontName, 'FontSize', fontSize);
legend(ax, 'Location', 'best', 'Box', 'off');
axis(ax, 'square');
saveFigure(fig, outputDir, '04_Dai_Normalized_Sensitivity');

% Ohtsu normalized sensitivity
fig = figure('Color', 'w', 'Name', 'Ohtsu normalized sensitivity');
ax = axes(fig);
hold(ax, 'on');

for k = 1:nSeries
    if any(isfinite(sensitivity(:, k, 2)))
        plot(ax, stressGrid, sensitivity(:, k, 2), ...
            [markers{k}, '--'], 'Color', colors(k, :), ...
            'LineWidth', 1.6, 'MarkerIndices', 1:50:numel(stressGrid), ...
            'DisplayName', seriesLabels{k});
    end
end

formatAxes(ax, fontName, fontSize, lineWidth);
xlabel(ax, 'Stress level', 'FontName', fontName, 'FontSize', fontSize);
ylabel(ax, 'Normalized sensitivity', 'FontName', fontName, 'FontSize', fontSize);
legend(ax, 'Location', 'best', 'Box', 'off');
axis(ax, 'square');
saveFigure(fig, outputDir, '05_Ohtsu_Normalized_Sensitivity');

% Cumulative normalized sensitivity: Dai and Ohtsu shown separately.
for modelIdx = 1:2
    if modelIdx == 1
        modelName = 'Dai';
        fileStem = '06_Dai_Cumulative_Sensitivity';
    else
        modelName = 'Ohtsu';
        fileStem = '07_Ohtsu_Cumulative_Sensitivity';
    end

    fig = figure('Color', 'w', 'Name', [modelName, ' cumulative sensitivity']);
    ax = axes(fig);
    hold(ax, 'on');

    for k = 1:nSeries
        curve = cumulativeSensitivity(:, k, modelIdx);
        if any(isfinite(curve))
            plot(ax, stressGrid, curve, [markers{k}, '-'], ...
                'Color', colors(k, :), 'LineWidth', 1.6, ...
                'MarkerIndices', 1:50:numel(stressGrid), ...
                'DisplayName', seriesLabels{k});
        end
    end

    formatAxes(ax, fontName, fontSize, lineWidth);
    xlabel(ax, 'Stress level', 'FontName', fontName, 'FontSize', fontSize);
    ylabel(ax, 'Cumulative normalized sensitivity', ...
        'FontName', fontName, 'FontSize', fontSize);
    legend(ax, 'Location', 'best', 'Box', 'off');
    axis(ax, 'square');
    saveFigure(fig, outputDir, fileStem);
end

%% 10. Fourth-order polynomial fitting
polynomialOrder = 4;
polynomialCoefficients = nan(nSeries, polynomialOrder + 1);
polynomialMetrics = repmat(struct('R2', NaN, 'RMSE', NaN, 'MAE', NaN), nSeries, 1);

stressFine = linspace(min(stress), max(stress), 300)';

fig = figure('Color', 'w', 'Name', 'Fourth-order polynomial fit');
ax = axes(fig);
hold(ax, 'on');

for k = 1:nSeries
    p = polyfit(stress, energy(:, k), polynomialOrder);
    polynomialCoefficients(k, :) = p;

    predicted = polyval(p, stress);
    polynomialMetrics(k) = regressionMetrics(energy(:, k), predicted);

    scatter(ax, stress, energy(:, k), markerSize, markers{k}, ...
        'MarkerFaceColor', colors(k, :), ...
        'MarkerEdgeColor', colors(k, :), ...
        'DisplayName', seriesLabels{k});

    plot(ax, stressFine, polyval(p, stressFine), '--', ...
        'Color', colors(k, :), 'LineWidth', lineWidth, ...
        'HandleVisibility', 'off');
end

formatAxes(ax, fontName, fontSize, lineWidth);
xlabel(ax, 'Stress level', 'FontName', fontName, 'FontSize', fontSize);
ylabel(ax, 'Energy', 'FontName', fontName, 'FontSize', fontSize);
legend(ax, 'Location', 'north', 'NumColumns', 2, 'Box', 'off');
axis(ax, 'square');
saveFigure(fig, outputDir, '08_Fourth_Order_Polynomial_Fit');

polynomialResults = table(series, ...
    polynomialCoefficients(:,1), polynomialCoefficients(:,2), ...
    polynomialCoefficients(:,3), polynomialCoefficients(:,4), ...
    polynomialCoefficients(:,5), ...
    [polynomialMetrics.R2]', [polynomialMetrics.RMSE]', ...
    [polynomialMetrics.MAE]', ...
    'VariableNames', {'Series','p4','p3','p2','p1','p0','R2','RMSE','MAE'});

disp('Fourth-order polynomial fit results:');
disp(polynomialResults);

writetable(polynomialResults, ...
    fullfile(outputDir, 'Polynomial_model_parameters.xlsx'));

%% 11. Save all fitted models and results
save(fullfile(outputDir, 'Energy_Model_Results.mat'), ...
    'stress', 'energy', 'daiParams', 'ohtsuParams', ...
    'daiPredStress', 'ohtsuPredEnergy', ...
    'daiResults', 'ohtsuResults', ...
    'stressGrid', 'sensitivity', 'cumulativeSensitivity', ...
    'polynomialCoefficients', 'polynomialResults');

fprintf('\nAnalysis completed. Results saved in:\n%s\n', outputDir);

%% Local functions
function metrics = regressionMetrics(observed, predicted)
    observed = double(observed(:));
    predicted = double(predicted(:));

    valid = isfinite(observed) & isfinite(predicted);
    observed = observed(valid);
    predicted = predicted(valid);

    residual = predicted - observed;

    metrics.RMSE = sqrt(mean(residual.^2));
    metrics.MAE = mean(abs(residual));

    ssTotal = sum((observed - mean(observed)).^2);
    if ssTotal > 0
        metrics.R2 = 1 - sum(residual.^2) / ssTotal;
    else
        metrics.R2 = NaN;
    end
end

function normalized = normalizeSensitivity(x, derivative)
    normalized = nan(size(derivative));

    if any(~isfinite(derivative))
        return;
    end

    % A nonnegative derivative is required for a nonnegative normalized
    % sensitivity distribution. Do not silently take abs(derivative).
    if any(derivative < 0)
        warning(['The fitted curve is not monotonically increasing over ', ...
            'the selected stress range. Normalized sensitivity was omitted.']);
        return;
    end

    area = trapz(x, derivative);
    if ~isfinite(area) || area <= eps
        warning('Sensitivity integral is zero or invalid; normalization omitted.');
        return;
    end

    normalized = derivative ./ area;
end

function cumulative = cumulativeFromSensitivity(x, normalized)
    cumulative = nan(size(normalized));

    if any(~isfinite(normalized))
        return;
    end

    cumulative = cumtrapz(x, normalized);
    finalValue = cumulative(end);

    if isfinite(finalValue) && finalValue > eps
        cumulative = cumulative ./ finalValue;
    else
        cumulative(:) = NaN;
    end
end

function formatAxes(ax, fontName, fontSize, lineWidth)
    set(ax, 'FontName', fontName, ...
        'FontSize', fontSize, ...
        'LineWidth', lineWidth, ...
        'Box', 'on', ...
        'TickDir', 'in');
    grid(ax, 'off');
end

function saveFigure(fig, outputDir, fileStem)
    exportgraphics(fig, fullfile(outputDir, [fileStem, '.emf']), ...
        'ContentType', 'vector');
    exportgraphics(fig, fullfile(outputDir, [fileStem, '.png']), ...
        'Resolution', 300);
end
