%% Лабораторна робота №5. Довготермінове прогнозування числових рядів засобами ШНМ
% Варіант 19: F(x) = 2*cos(x+3*x^2)+5, навчання [-20:0.1:0], прогноз [-20:0.1:40],
% середньоквадратична похибка навчання 0.001
clc; clear; close all;
set(0, 'DefaultFigureVisible', 'off');           % без вікон (для запуску з -batch); для ручного запуску можна прибрати
here = fileparts(mfilename('fullpath')); if isempty(here), here = pwd; end
figdir = fullfile(here, 'figures'); if ~exist(figdir, 'dir'), mkdir(figdir); end
diary(fullfile(here, 'output.txt')); diary on;
rng(19);

%% 1. Вхідні дані згідно з варіантом
F = @(x) 2*cos(x + 3*x.^2) + 5;      % досліджувана функція
range    = -20:0.1:0;                % інтервал значень аргументів
interval = -20:0.1:40;               % інтервал прогнозу
eg = 0.001;                          % цільова похибка (MSE)
Z  = 5;                              % розмір "вікна"
P = F(range);
fprintf('Функція: 2*cos(x+3*x^2)+5, точок навчання: %d, точок прогнозу: %d\n', numel(P), numel(interval));

fig = figure('Position', [100 100 1100 350]);
plot(range, P, '-o', 'MarkerSize', 3); grid on;
title('F(x) = 2cos(x+3x^2)+5 на інтервалі навчання [-20; 0]'); xlabel('x'); ylabel('F(x)');
saveas(fig, fullfile(figdir, 'fig1_function.png'));

%% 2. Формування навчальної матриці методом вікон
[in_m, target_m] = make_windows(P, Z);
disp('Фрагмент вхідної матриці (перші 5 рядків) і цілі:');
disp(array2table([in_m(1:5,:) target_m(1:5)], 'VariableNames', ...
    [arrayfun(@(k) sprintf('x_t_%d', Z-k+1), 1:Z, 'UniformOutput', false) {'target'}]));

%% 3. Створення та навчання мережі [5 10 1] (tansig - tansig - purelin)
net = make_net([10], eg);
[net, tr] = train(net, in_m', target_m');
fprintf('Навчання: епох = %d, MSE train = %.6f, val = %.6f, test = %.6f\n', ...
    tr.num_epochs, tr.best_perf, tr.best_vperf, tr.best_tperf);
disp(net);  % структура мережі (для GUI: view(net))
fig = figure; plotperform(tr); saveas(fig, fullfile(figdir, 'fig3_performance.png'));

%% 4. Прогноз на інтервалі [-20:0.1:40]
[xs, y_true, y_one]   = predict_one_step(net, F, interval, Z);
[~,  ~,      y_multi] = predict_multi_step(net, F, interval, Z, 0);
plot_prediction(xs, y_true, y_one,   'Однокроковий прогноз, мережа [5 10 1]',   fullfile(figdir, 'fig4_one_step.png'));
plot_prediction(xs, y_true, y_multi, 'Багатокроковий прогноз, мережа [5 10 1]', fullfile(figdir, 'fig5_multi_step.png'));

%% 5. Підбір найкращої структури (повторення пп. 2.2-2.5)
Zs = [3 5 10 15];
hiddens = {10, [10 10], [20 20], [30 15]};
res = [];
names = {};
nets = {};
for zi = 1:numel(Zs)
    z = Zs(zi);
    [Xz, Tz] = make_windows(P, z);
    for hi = 1:numel(hiddens)
        h = hiddens{hi};
        nz = make_net(h, eg);
        [nz, trz] = train(nz, Xz', Tz');
        [xa, ta, ya] = predict_one_step(nz, F, interval, z);
        [~, ~, yb]   = predict_multi_step(nz, F, interval, z, 0);
        fut = xa > 0;
        res(end+1, :) = [z, trz.num_epochs, trz.best_perf, trz.best_tperf, ...
            mean((ta(fut) - ya(fut)).^2), mean((ta(fut) - yb(fut)).^2)]; %#ok<SAGROW>
        names{end+1} = mat2str([z h 1]); %#ok<SAGROW>
        nets{end+1} = {nz, z}; %#ok<SAGROW>
    end
end
T = array2table(res, 'VariableNames', {'Z', 'Epochs', 'MSE_train', 'MSE_test', 'MSE_one_step_0_40', 'MSE_multi_step_0_40'}, ...
    'RowNames', names);
disp(T);
writetable(T, fullfile(here, 'structures.csv'), 'WriteRowNames', true);

[~, b1] = min(res(:, 5)); [~, b2] = min(res(:, 6));
fprintf('Найкраща структура для однокрокового прогнозу: %s\n', names{b1});
fprintf('Найкраща структура для багатокрокового прогнозу: %s\n', names{b2});

[xs, y_true, y_best] = predict_one_step(nets{b1}{1}, F, interval, nets{b1}{2});
plot_prediction(xs, y_true, y_best, ['Однокроковий прогноз, найкраща мережа ' names{b1}], fullfile(figdir, 'fig6_best_one_step.png'));
[xs2, y_true2, y_best2] = predict_multi_step(nets{b2}{1}, F, interval, nets{b2}{2}, 0);
plot_prediction(xs2, y_true2, y_best2, ['Багатокроковий прогноз, найкраща мережа ' names{b2}], fullfile(figdir, 'fig7_best_multi_step.png'));

%% 6. Таблиця результатів прогнозу (фрагмент)
err = y_true - y_best;
k0 = find(xs > 0, 1);
sel = [1:5, k0:k0+4, numel(xs)-4:numel(xs)];
Tp = table(xs(sel)', y_true(sel)', y_best(sel)', err(sel)', 'VariableNames', {'x', 'F_x', 'Prediction', 'Error'});
disp(Tp);
writetable(table(xs', y_true', y_best', err', 'VariableNames', {'x', 'F_x', 'Prediction', 'Error'}), fullfile(here, 'prediction.csv'));
diary off;

%% ---------------- Допоміжні функції ----------------
function [X, T] = make_windows(P, Z)
    % метод "вікон": Z попередніх значень -> наступне значення
    n = numel(P) - Z;
    X = zeros(n, Z);
    for i = 1:n
        X(i, :) = P(i:i+Z-1);
    end
    T = P(Z+1:end)';
end

function net = make_net(hidden, eg)
    % аналог newff(..., [Z hidden 1], {'tansig' ... 'purelin'})
    net = feedforwardnet(hidden, 'trainlm');
    for L = 1:numel(hidden)
        net.layers{L}.transferFcn = 'tansig';
    end
    net.layers{end}.transferFcn = 'purelin';
    net.trainParam.goal = eg;
    net.trainParam.epochs = 4000;
    net.trainParam.showWindow = false;
    net.trainParam.showCommandLine = false;
    net.divideParam.trainRatio = 0.70;
    net.divideParam.valRatio = 0.15;
    net.divideParam.testRatio = 0.15;
end

function [xs, y_true, y_pred] = predict_one_step(net, F, interval, Z)
    y_fun = F(interval);
    [in_p, targ_p] = make_windows(y_fun, Z);
    y_pred = net(in_p');
    y_true = targ_p';
    xs = interval(Z+1:end);
end

function [xs, y_true, y_pred] = predict_multi_step(net, F, interval, Z, x_start)
    % після x_start мережа отримує на вхід власні прогнози
    y_fun = F(interval);
    out = y_fun;
    s = find(interval > x_start + 1e-9, 1);
    for i = s:numel(interval)
        out(i) = net(out(i-Z:i-1)');
    end
    xs = interval(Z+1:end);
    y_true = y_fun(Z+1:end);
    y_pred = out(Z+1:end);
end

function plot_prediction(xs, y_true, y_pred, ttl, file)
    err = y_true - y_pred;
    fig = figure('Position', [100 100 1200 650]);
    subplot(2, 1, 1);
    plot(xs, y_true, '-o', 'MarkerSize', 3); hold on;
    plot(xs, y_pred, 'g'); xline(0, '--k');
    grid on; legend('Original value', 'Predicted value'); title(ttl);
    subplot(2, 1, 2);
    plot(xs, err, 'b'); xline(0, '--k'); grid on;
    title(sprintf('Standard error of prediction = %.6f', std(err)));
    saveas(fig, file);
end
