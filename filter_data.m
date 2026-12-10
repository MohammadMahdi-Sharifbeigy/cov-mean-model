% Builds data_tony.mat and data_gin.mat (foraging trials of every session: spikes, task and position variables).
%
% Folder layout (relative to this file):
%   sessions/sessions.mat                                       behaviour of all 112 sessions
%   sessions/toShare/data/binned/<session>_binnedFr200_pre3post2.mat   binned firing rates
%   sessions/toShare/codingLib/                                 helper functions
% Output (next to this file): data_tony.mat, data_gin.mat, each with the variables the notebook loads.
%
% Session numbers are positions in sessionNames (sessions.mat). A check below stops the script if a number does not
% belong to the expected monkey.
clear

rootDir = fileparts(mfilename('fullpath'));
if isempty(rootDir), rootDir = pwd; end
sessionsFile = fullfile(rootDir, 'sessions', 'sessions.mat');
projPath = fullfile(rootDir, 'sessions', 'toShare');
binnedDir = fullfile(projPath, 'data', 'binned');
addpath(genpath(fullfile(projPath, 'codingLib')))

S = load(sessionsFile);

groups(1).name = 'tony';
groups(1).prefix = 'Tony_';
groups(1).session_names = [63 64 67 68 69 71 74 76 79 80 84 95 97 98 99 109 110 111 112];
groups(2).name = 'gin';
groups(2).prefix = 'Gin_';
groups(2).session_names = [20 31 32 33 34 35 36 38 39 40 41 42 45 46];

for g = 1:numel(groups)
    outFile = fullfile(rootDir, ['data_' groups(g).name '.mat']);
    fprintf('\n=== %s: %d sessions -> %s\n', groups(g).name, numel(groups(g).session_names), outFile);
    extractSessions(S, groups(g).session_names, groups(g).prefix, binnedDir, outFile);
end

%%
function extractSessions(S, session_names, prefix, binnedDir, outFile)
    num_sessions = length(session_names);
    bin_size = 200;
    pre_time = -3000;
    post_time = 2000;
    pre_dur = round(pre_time / bin_size);
    post_dur = round(post_time / bin_size);
    num_position_vars = 4;

    task_vars = cell(1, num_sessions);
    position_vars = cell(1, num_sessions);
    spikes = cell(1, num_sessions);
    events = cell(1, num_sessions);

    unit_names = cell(1, num_sessions);
    channel_names = cell(1, num_sessions);
    unit_types = cell(1, num_sessions);
    task_var_names = {'tunp'; 'tslp'; 'rew_ratio'; 'rew'; 'choice'; 'last_choice'};
    position_var_names = {'x'; 'y'; 'd'; 'motion'};
    event_names = {'b1_pushed_times'; 'b2_pushed_times'; 'b1_rew'; 'b2_rew'};

    for i = 1:num_sessions
        s = session_names(i);
        assert(startsWith(S.sessionNames{s}, prefix), ...
            'Session %d is %s, expected a name starting with %s', s, S.sessionNames{s}, prefix);

        B = load(fullfile(binnedDir, [S.sessionNames{s} '_binnedFr200_pre3post2.mat']));

        tunp_ = [(S.bPushedTimes{s}(2:end) - S.bPushedTimes{s}(1:end-1))/1000 NaN];
        tslp_ = [NaN (S.bPushedTimes{s}(2:end) - S.bPushedTimes{s}(1:end-1))/1000];

        num_valid = length(S.iForag{s});

        b1_rew = double(S.rew{s} == 1);
        b2_rew = double(S.rew{s} == 2);

        rew_ = min(S.rew{s}, 1);
        last_choice = [NaN S.choice{s}(1:end-1)];
        var_matrix = [
            tunp_(S.iForag{s});
            tslp_(S.iForag{s});
            S.rewRatio{s}(S.iForag{s});
            rew_(S.iForag{s});
            S.choice{s}(S.iForag{s});
            last_choice(S.iForag{s});
        ];

        event_matrix = {
            S.b1PushedTimes{s};
            S.b2PushedTimes{s};
            b1_rew;
            b2_rew;
        };

        task_vars{i} = var_matrix;
        events{i} = event_matrix;

        tbLocX = trialCut(S.bLocX{s}, round(S.bPushedTimes{s} / bin_size), pre_dur, post_dur);
        tbLocY = trialCut(S.bLocY{s}, round(S.bPushedTimes{s} / bin_size), pre_dur, post_dur);
        tbLocD = trialCut(S.bLocD{s}, round(S.bPushedTimes{s} / bin_size), pre_dur, post_dur);
        tbMotion = trialCut(S.bMotion{s}, round(S.bPushedTimes{s} / bin_size), pre_dur, post_dur);

        position_vars{i} = zeros(num_position_vars, num_valid, size(tbLocX, 2));
        position_vars{i}(1, :, :) = tbLocX(S.iForag{s}, :);
        position_vars{i}(2, :, :) = tbLocY(S.iForag{s}, :);
        position_vars{i}(3, :, :) = tbLocD(S.iForag{s}, :);
        position_vars{i}(4, :, :) = tbMotion(S.iForag{s}, :);

        spikes{i} = B.btFr(:, S.iForag{s}, :);
        unit_names{i} = B.units;
        channel_names{i} = B.chan;
        unit_types{i} = B.unitTypes;
        trialTime = B.trialTime;
    end

    bin_times = trialTime(1:bin_size:end)/1000;

    save(outFile, ...
        'num_sessions', 'session_names', 'spikes', 'unit_names', 'channel_names', 'unit_types', 'task_vars', 'task_var_names', 'position_vars', 'position_var_names', 'events', 'event_names', 'bin_times', 'bin_size', '-v7');

    disp(['Size of task_vars{1} (session ' num2str(session_names(1)) '): ' num2str(size(task_vars{1}))]);
    disp(['Size of position_vars{1} (session ' num2str(session_names(1)) '): ' num2str(size(position_vars{1}))]);
    disp(['Size of spikes{1} (session ' num2str(session_names(1)) '): ' num2str(size(spikes{1}))]);
end

function tThing = trialCut(thing,events,pre_dur, post_dur)
    trialTime = pre_dur:post_dur;
    for i = 1:length(events)
        ind = unique(round(events(i)+trialTime));
        ind2 = find(ind>0 & ind<length(thing));
        tThing(:,i,ind2) = thing(:,ind(ind2));
    end
    tThing = squeeze(tThing);
end
