DATA BEHIND THE REPORT'S CHARTS
===============================

One plain-text file (.csv) for every chart in the report, so the charts can be redrawn or changed in MATLAB, Excel, Python or anything else.
No pictures, recordings or LiDAR files are in here: these are only the numbers the charts are drawn from.

MATLAB
------
    D = load_report_data();            % reads every .csv in this folder into a struct of tables
    h = D.fig1_error_histogram;        % a table; h.pictures, h.bin_low_percent, ...
    example_plots                      % four of the charts redrawn from the tables, as a starting point
or one file:  T = readtable('fig4_check_networks.csv', 'TextType', 'string');
(MATLAB R2018b or newer for xline in the example.  The files were checked for a plain header line, equal column counts and valid column names; they have not been opened in MATLAB itself.)

Every file has ONE header line, then one row per line, comma separated.  An empty cell means "no value" (readtable gives NaN).  "Inf" means no upper limit.
Percentages are written as numbers (15.2 means 15.2 %), not fractions.  Distances are in metres.


WORDS USED
----------
picture      one camera picture with the LiDAR dots that were recorded with it (the LiDAR dots are the "truth")
error        |answer - truth| / truth for one dot.  A PICTURE'S error is the median of that over its dots (the number the Trainer calls "% off").
good         a picture whose error is at or under the MAXIMUM ERROR of the run: 15 % (the "15 % run") or 26 % (the "26 % run")
round 1      every picture graded by a network that never saw its recording (5 folds of whole recordings)
round 2      the same, with networks trained on the round-1 good pictures; the good set after round 2 is the final one
test group   12 whole recordings (24,012 pictures) that no network was trained on or filtered with; only the final check uses them
graded       the 62 recordings in the 5 folds (131,103 pictures); round 1 and round 2 grades exist for these only
December day recordings are named YYYYMMDD_HHMMSS; "december_day" is the day of December 2026 they were recorded on


FILES
-----
fig1_error_histogram.csv           (chart 1)  how many graded pictures have each round-1 error
    bin_low_percent, bin_high_percent   the error bin (1 point wide, 0 to 100; the last row is 100 and over, high = Inf)
    pictures, share_percent             pictures in the bin, and their share of the 131,103
    cumulative_share_percent            share of pictures at or under the bin's upper edge

fig2_good_share_vs_max_error.csv   (chart 2)  what each maximum error keeps, round 1
    max_error_percent, good_pictures, good_share_percent      (0 to 100 in steps of 0.5)

fig3_good_share_per_recording.csv  (chart 3)  the good share of each graded recording, final good sets
    order, recording, december_day, pictures
    good_15, good_share_15_percent     good pictures after round 2, 15 % run
    good_26, good_share_26_percent     the same, 26 % run

fig4_check_networks.csv            (chart 4, left)  the final check: one row per network, scored on the test group
    run_max_error_percent              15 or 26 (which run the row comes from)
    group                              random_pictures = trained on random pictures;  good_pictures = trained on the good pictures (same count, same recordings)
    network                            1, 2, 3 (three repeats of each group).  The random_pictures networks are the SAME in the two runs.
    median_error_percent               the median error at the LiDAR dots of the test group (this is the number the chart shows)
    within_20_percent                  share of dots within 20 % of the truth
    picture_median_error_percent, picture_mean_error_percent    median and mean of the pictures' own errors
    pictures_at_or_under_max_error_percent   share of test pictures at or under this run's maximum error
    best_epoch, training_pictures, test_pictures

fig4_check_by_distance.csv         (chart 4, right)  median error by the distance of the dots, mean over the three networks of a group
    group (random_pictures, good_pictures_15, good_pictures_26), band_low_m, band_high_m, median_error_percent

fig4_check_summary.csv             (chart 4)  the comparison in one row per run
    random_mean_median_error_percent, good_mean_median_error_percent    mean of the three networks' median errors
    improvement_points                  random minus good, in percentage points
    spread_among_random_networks_points, spread_among_good_networks_points    the largest difference between networks of the same kind (the noise to compare the improvement with)
    pairs_where_good_is_better, pairs

fig5_rounds.csv                    (chart 5)  the good set after each round
    max_error_percent, round, graded_pictures, good_pictures, good_share_percent, median_error_percent
    changed_percent                    share of the good set that is different from the round before (empty for round 1)

fig6_good_vs_not_good_medians.csv  (chart 6)  is the good set just the easy pictures?  Medians over pictures
    max_error_percent, quantity (distance of the dots, dots in the picture, sharpness of the picture), good, not_good, all_pictures
fig6_distance_band_shares.csv      share of the pictures in each distance band: group all (every graded picture) or good
    max_error_percent, group, band_low_m, band_high_m, share_percent
fig6_rank_correlations.csv         Spearman rank correlation of a picture's round-2 error with sharpness, number of dots, and distance of the dots (0 = unrelated)
    max_error_percent, quantity, rank_correlation_with_picture_error

fig7_data_per_recording.csv        (chart 7)  the 74 recordings
    order, recording, december_day, pictures (gradable pictures), role (folds or test), fold (1 to 5 for the folds, empty for the test group)

fig8_networks.csv                  (chart 8)  the four distance networks the Trainer made, one row each
    trainer, network (Speck, Tiny, Small), parameters, epochs, best_epoch, training_frames, held_out_frames
    held_out_median_error_percent, held_out_within_20_percent, held_out_bias_percent, training_frames_median_error_percent
    row_only_rule_percent               error of a rule that knows only the picture row (a baseline)
    one_constant_answer_percent         error of one constant answer (a baseline)
    scale_fix_*_percent                 error if answers could be rescaled afterwards (one factor for the whole set, per recording, per frame): how much of the error is scale
    slope_ln_answer_on_ln_truth_held_out, slope_training    1.0 = no squashing of answers toward the middle
    split                               how the held-out frames were chosen.  The Small network's split is different from the other three: compare with care.
    source_file                         the Trainer diagnostic the row was read from
fig8_error_by_distance.csv         the same networks, by the labelled distance of the held-out dots
    trainer, network, epochs, band_low_m, band_high_m, dots, share_percent, median_error_percent, bias_percent, within_20_percent

fig9_training_curves.csv           (chart 9)  held-out and training error after each epoch (the 1000-epoch Speck run lists every 30th epoch only)
    trainer, network, epochs, epoch, held_out_median_error_percent, training_median_error_percent

filter_test_run_numbers.csv        the sizes and settings of the two filter-test runs
    max_error_percent, name, value


NOT HERE (too big for the Drive folder; they are in the report_figures folder on the computer)
-----------------------------------------------------------------------------------------------
per_picture\pictures_max15.csv, pictures_max26.csv   one row for each of the 155,115 pictures: recording, picture number, role, fold, error in round 1 and round 2 (percent),
    distance_m, dots, sharpness, good (0/1), good_side (train or val for the good pictures).  Charts 1, 2, 3, 5, 6 and 7 can all be rebuilt from these.
make_figures.py                     draws the nine charts and writes every file in this folder from the filter-test results and the Trainer diagnostics.
