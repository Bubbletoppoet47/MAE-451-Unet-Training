% example_plots.m  Four of the report's charts redrawn from the CSV files, as a starting point.
% Needs MATLAB R2018b or newer (xline).  Run it from this folder, or put this folder on the path.
D = load_report_data();
blue = [0 0.447 0.698];  orange = [0.835 0.369 0];  green = [0 0.620 0.451];  grey = [0.42 0.45 0.50];

% 1. How wrong the networks are on each picture they never saw (round 1, 131,103 pictures)
h = D.fig1_error_histogram;
figure('Name', 'Error histogram');
bar(h.bin_low_percent(1:80) + 0.5, h.pictures(1:80), 1, 'FaceColor', [0.61 0.64 0.69], 'EdgeColor', 'w'); hold on
xline(15, 'Color', orange, 'LineWidth', 1.5);  xline(26, 'Color', blue, 'LineWidth', 1.5);
xlim([0 80]);  xlabel('A picture''s own error (median over its LiDAR dots, %)');  ylabel('Pictures');
title('Round 1 errors (pictures over 80 % are not drawn)');

% 2. What each maximum error keeps
c = D.fig2_good_share_vs_max_error;
figure('Name', 'Good share');
plot(c.max_error_percent, c.good_share_percent, 'k', 'LineWidth', 1.5);  hold on
plot([15 26], interp1(c.max_error_percent, c.good_share_percent, [15 26]), 'o', 'MarkerFaceColor', orange, 'Color', orange);
xlim([0 80]);  xlabel('Maximum error allowed for a picture to count as good (%)');  ylabel('Pictures that are good (%)');  grid on

% 3. The check: three networks on random pictures against three on good pictures (15 % run), scored on the test group
n = D.fig4_check_networks;
n15 = n(n.run_max_error_percent == 15, :);
rnd = n15.median_error_percent(n15.group == "random_pictures");
gd  = n15.median_error_percent(n15.group == "good_pictures");
figure('Name', 'Random against good');
plot(ones(size(rnd)), rnd, 'o', 'Color', grey, 'MarkerFaceColor', grey);  hold on
plot(2*ones(size(gd)), gd, 'o', 'Color', orange, 'MarkerFaceColor', orange);
plot([0.8 1.2], mean(rnd)*[1 1], 'Color', grey, 'LineWidth', 2);  plot([1.8 2.2], mean(gd)*[1 1], 'Color', orange, 'LineWidth', 2);
xlim([0.5 2.5]);  set(gca, 'XTick', [1 2], 'XTickLabel', {'random pictures', 'good pictures (15 %)'});
ylabel('Median error on the test group (%)');  grid on

% 4. Training curves of the networks (held-out in solid, training in dashed)
t = D.fig9_training_curves;
figure('Name', 'Training curves');
names = unique(t.trainer, 'stable');
for k = 1:numel(names)
    subplot(1, numel(names), k);
    s = t(t.trainer == names(k), :);
    plot(s.epoch, s.held_out_median_error_percent, 'Color', orange, 'LineWidth', 1.3);  hold on
    plot(s.epoch, s.training_median_error_percent, '--', 'Color', blue, 'LineWidth', 1.3);
    ylim([0 40]);  xlabel('Epoch');  title(names(k));  grid on
    if k == 1, ylabel('Median error (%)'); legend('held-out', 'training'); end
end
