function D = load_report_data(folder)
%LOAD_REPORT_DATA  Read every .csv file in this folder into one struct of tables.
%   D = load_report_data()          reads the .csv files next to this script
%   D = load_report_data(folder)    reads them from another folder
%   Each field of D is a table named like the file:  D.fig1_error_histogram,  D.fig4_check_networks, ...
%   Text columns come in as strings, empty cells as NaN.  See README.txt for what every column means.
if nargin < 1 || isempty(folder)
    folder = fileparts(mfilename('fullpath'));
end
files = dir(fullfile(folder, '*.csv'));
if isempty(files)
    error('No .csv files in %s', folder);
end
D = struct();
for k = 1:numel(files)
    [~, name] = fileparts(files(k).name);
    D.(matlab.lang.makeValidName(name)) = readtable(fullfile(folder, files(k).name), 'TextType', 'string');
end
end
