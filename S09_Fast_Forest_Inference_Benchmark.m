%% S09_Fast_Forest_Inference_Benchmark.m
% Compute budget of one 2-s update with device-style forest inference.
%   Rebuilds the scalp and intracranial forests of one LOSO fold (S02 settings)
%   from the S02 training pool, flattens each forest into node arrays (predictor,
%   threshold, children, class probabilities), checks that flat inference
%   reproduces predict(), and times forest inference per update for each montage
%   (one predict() per channel, one batched predict(), flat arrays; single
%   thread). Feature, HMM and GRU costs are taken from S06 to give the total
%   time per update and its fraction of the 2-s budget.
% INPUT : Index files, S01 features, S02 TrainPool.mat,
%         Tables/Latency_Compute_Components.csv (S06)
% OUTPUT: Tables/Forest_Inference_Equivalence.csv, Latency_Compute_v2.csv,
%         Models_LOSO/FlatForest_BenchFold.mat (patient-trained; keep private)
% =========================================================================
clear; clc; close all;
CFG = config_study();               % local folders: config_local.m

%% ============================ CONFIGURATION ============================
C.PREP_DIR  = CFG.PREP_DIR;
C.IDX_DIR   = fullfile(C.PREP_DIR, 'Index');
C.OUT_DIR   = CFG.OUT_DIR;
C.WF_DIR    = fullfile(C.OUT_DIR, 'Window_Features');
C.MODEL_DIR = fullfile(C.OUT_DIR, 'Models_LOSO');
C.TAB_DIR   = fullfile(C.OUT_DIR, 'Tables');
% ---- identical to Script 2 ----
C.STAGE_CODES = [0 1 2 3 4];
C.BAND_NAMES  = {'SO','Delta','Theta','Alpha','Sigma','Beta','Gamma','HGamma'};
C.EPOCH_SEC = 30; C.BLOCK_SEC = 2; C.WIN_BLOCKS = 5;
C.TAU_MIN   = 60; C.CALIB_MIN = 10;
C.RF_TREES  = 100; C.RF_MIN_LEAF = 5; C.MAX_TRAIN_ROWS = 120000; C.RNG_SEED = 7;
C.SCALP_REGIONS = {'Scalp_FrontoPolar','Scalp_Central','Scalp_Temporal','Scalp_Posterior'};
C.IND_SYSTEMS   = {'MesialTemporal','TemporalNeocortex','Thalamus','WhiteMatter'};
GROUPS = {'Scalp','iEEG'};
% ---- benchmark ----
C.BENCH_SUBJECT    = '';     % '' = first subject whose first session has scalp, MTL and thalamic channels
C.BENCH_START_MIN  = 60;     % first benchmarked update, minutes from recording start (after the 10-min calibration)
C.FLAT_UPDATES     = 900;    % 30 min of 2-s updates, flat-array inference (also the equivalence-check rows)
C.BATCH_UPDATES    = 60;     % batched predict(): ~0.5-1.5 s per call, so fewer updates
C.PERCH_UPDATES    = 10;     % per-channel predict() (Script 6 method): ~0.5-1.3 s per channel
C.SINGLE_THREAD    = true;   % device-like timing
C.UPDATE_BUDGET_MS = 2000;   % one update every 2 s
C.COMP_CSV      = fullfile(C.TAB_DIR, 'Latency_Compute_Components.csv');   % Script 6
C.COMP_SCALP_CH = '';                % '' = the scalp channel benchmarked by S06
C.COMP_IEEG_CH  = '';                % '' = the intracranial channel benchmarked by S06
C.FEAT_COMPONENTS = {'filtering','block statistics','window features','ratios + running z'};
C.MONTAGES = {'Scalp',                         {'Scalp'};
              'MesialTemporal',                {'MesialTemporal'};
              'Thalamus',                      {'Thalamus'};
              'Scalp+Thalamus',                {'Scalp','Thalamus'};
              'MesialTemporal+Thalamus',       {'MesialTemporal','Thalamus'};
              'Scalp+MesialTemporal+Thalamus', {'Scalp','MesialTemporal','Thalamus'}};
USE_PARFOR = true;                   % parallel tree growing only (timing is single thread)

hasPCT = USE_PARFOR && ~isempty(ver('parallel')) && license('test', 'Distrib_Computing_Toolbox');
if hasPCT && isempty(gcp('nocreate')), parpool('local'); end
C.RF_OPTS = statset('UseParallel', hasPCT);

%% ============================ SESSIONS (same order as Script 2) ============================
idxFiles = dir(fullfile(C.IDX_DIR, 'Index_Sub*.mat'));
assert(~isempty(idxFiles), 'No Index files in %s', C.IDX_DIR);
nSes = numel(idxFiles);
SES = struct('Subject', cell(nSes, 1));
for k = 1:nSes
    I = load(fullfile(C.IDX_DIR, idxFiles(k).name), 'Session');
    SES(k).Subject = I.Session.Subject; SES(k).DateTag = I.Session.DateTag;
    SES(k).IdxFile = fullfile(C.IDX_DIR, idxFiles(k).name);
    SES(k).WFFile  = fullfile(C.WF_DIR, sprintf('WinFeat_Sub%s_%s.mat', I.Session.Subject, I.Session.DateTag));
end
subjects = unique({SES.Subject}, 'stable');
poolFile = fullfile(C.MODEL_DIR, 'TrainPool.mat');
assert(isfile(poolFile), 'Missing %s (run Script 2 first).', poolFile);
load(poolFile, 'POOL');
assert(numel(POOL) == nSes, 'TrainPool has %d sessions, Index folder %d: rerun Script 2 pool.', numel(POOL), nSes);

%% ---------------- benchmark subject / session ----------------
iB = []; kB = [];
for i = 1:numel(subjects)
    if ~isempty(C.BENCH_SUBJECT) && ~strcmp(subjects{i}, C.BENCH_SUBJECT), continue; end
    k = find(strcmp({SES.Subject}, subjects{i}), 1);
    I = load(SES(k).IdxFile, 'Channels'); CHk = I.Channels;
    isI = CHk.Modality == "iEEG";
    if any(CHk.Modality == "Scalp") && any(isI & CHk.System == "MesialTemporal") && any(isI & CHk.System == "Thalamus")
        iB = i; kB = k; break
    end
end
assert(~isempty(iB), 'No subject with scalp, mesial-temporal and thalamic channels.');
fprintf('Benchmark fold: test Sub%s, session %s\n', SES(kB).Subject, SES(kB).DateTag);

%% ============================ 1) FORESTS OF THIS FOLD (Script 2 settings) ============================
tr = find(~strcmp({SES.Subject}, subjects{iB}));
MDL = struct();
for g = 1:numel(GROUPS)
    P = [POOL(tr).(GROUPS{g})]; X = vertcat(P.X); y = vertcat(P.y);
    pick = balanced(y, C.STAGE_CODES, C.MAX_TRAIN_ROWS, C.RNG_SEED + iB);
    tM = tic; MDL.(GROUPS{g}) = train_rf(X(pick, :), y(pick), C);
    fprintf('  %-5s forest: %d rows x %d predictors (%.1f min)\n', GROUPS{g}, numel(pick), size(X, 2), toc(tM) / 60);
    clear X y P
end
clear POOL

%% ============================ 2) BENCHMARK INPUT (causal features, as Script 2) ============================
W = window_info(SES(kB), C); CH = W.Channels;
b0 = round(C.BENCH_START_MIN * 60 / C.BLOCK_SEC); nU = C.FLAT_UPDATES;
rowsU = b0:(b0 + nU - 1);
assert(rowsU(end) <= W.nBlk, 'Benchmark stretch exceeds the recording (reduce BENCH_START_MIN or FLAT_UPDATES).');
isI = CH.Modality == "iEEG";
chAll = [find(CH.Modality == "Scalp"); find(isI & CH.System == "MesialTemporal"); find(isI & CH.System == "Thalamus")];
nCh = numel(chAll); grpOf = strings(nCh, 1); modOf = strings(nCh, 1); Xch = cell(nCh, 1);
for j = 1:nCh
    c = chAll(j);
    if CH.Modality(c) == "Scalp", grpOf(j) = "Scalp"; modOf(j) = "Scalp";
    else, grpOf(j) = "iEEG"; modOf(j) = string(CH.System(c)); end
    Z = load_channel(SES(kB).WFFile, char(CH.VarName(c)), W, C);
    Xch{j} = double([Z(rowsU, :), repmat(indicators(CH(c, :), char(grpOf(j)), C), nU, 1)]);
end
nF = size(Xch{1}, 2);
fprintf('  channels: %d scalp, %d mesial temporal, %d thalamic | %d predictors per row\n', ...
    sum(modOf == "Scalp"), sum(modOf == "MesialTemporal"), sum(modOf == "Thalamus"), nF);
idxG = cell(1, numel(GROUPS)); XG = cell(1, numel(GROUPS));
for g = 1:numel(GROUPS)
    idxG{g} = find(grpOf == GROUPS{g});
    XG{g} = zeros(numel(idxG{g}), nF, nU);                    % channel x predictor x update
    for q = 1:numel(idxG{g}), XG{g}(q, :, :) = permute(Xch{idxG{g}(q)}, [3 2 1]); end
end
nM = size(C.MONTAGES, 1); selM = cell(nM, numel(GROUPS));
for m = 1:nM, for g = 1:numel(GROUPS), selM{m, g} = find(ismember(modOf(idxG{g}), string(C.MONTAGES{m, 2}))); end, end

%% ============================ 3) FLAT FORESTS + EQUIVALENCE ============================
FT = cell(1, numel(GROUPS)); EQ = cell(numel(GROUPS), 1);
for g = 1:numel(GROUPS)
    FT{g} = flatten_forest(MDL.(GROUPS{g}));
    Xg = vertcat(Xch{idxG{g}});
    [~, Pp] = predict(MDL.(GROUPS{g}), Xg);
    Pf = flat_predict(FT{g}, Xg);
    [~, ap] = max(Pp, [], 2); [~, af] = max(Pf, [], 2);
    nNodes = sum(FT{g}.nNodes); K = FT{g}.K;
    kb = nNodes * (2 + 4 + 2 * 4 + 4 * K) / 1024;            % int16 predictor, single threshold, 2 x int32 child, K x single prob
    EQ{g} = table(string(GROUPS{g}), size(Xg, 1), FT{g}.nT, nNodes, max(abs(Pp(:) - Pf(:))), mean(ap == af), kb, ...
        'VariableNames', {'Forest','nRows','nTrees','nNodes','MaxAbsDiff_FlatVsPredict','ArgmaxAgreement','Footprint_KB'});
    fprintf('  %-5s: flat vs predict max |dP| = %.2e, arg-max agreement %.4f, %d nodes (%.0f KB)\n', ...
        GROUPS{g}, EQ{g}.MaxAbsDiff_FlatVsPredict, EQ{g}.ArgmaxAgreement, nNodes, kb);
end
EQ = vertcat(EQ{:});
writetable(EQ, fullfile(C.TAB_DIR, 'Forest_Inference_Equivalence.csv'));
FLAT = FT; FLAT_GROUPS = GROUPS; FLAT_PREDICTORS = nF; %#ok<NASGU>
save(fullfile(C.MODEL_DIR, 'FlatForest_BenchFold.mat'), 'FLAT', 'FLAT_GROUPS', 'FLAT_PREDICTORS', '-v7.3');

%% ============================ 4) TIMING (single thread) ============================
if C.SINGLE_THREAD, nThr0 = maxNumCompThreads(1); end
tFlat = nan(nU, nM); nBat = min(C.BATCH_UPDATES, nU); tBat = nan(nBat, nM);
fprintf('Timing flat-array inference (%d updates x %d montages)...\n', nU, nM);
for u = 1:nU
    for m = 1:nM
        Xs = cell(1, numel(GROUPS));
        for g = 1:numel(GROUPS), Xs{g} = XG{g}(selM{m, g}, :, u); end
        t0 = tic;
        for g = 1:numel(GROUPS), if ~isempty(Xs{g}), Pf = flat_predict(FT{g}, Xs{g}); end, end %#ok<NASGU>
        tFlat(u, m) = toc(t0) * 1000;
    end
end
fprintf('Timing batched predict (%d updates x %d montages)...\n', nBat, nM);
for u = 1:nBat
    for m = 1:nM
        Xs = cell(1, numel(GROUPS));
        for g = 1:numel(GROUPS), Xs{g} = XG{g}(selM{m, g}, :, u); end
        t0 = tic;
        for g = 1:numel(GROUPS), if ~isempty(Xs{g}), [~, Pp] = predict(MDL.(GROUPS{g}), Xs{g}); end, end %#ok<ASGLU>
        tBat(u, m) = toc(t0) * 1000;
    end
end
nPer = min(C.PERCH_UPDATES, nU); tCh = nan(nPer, nCh);
fprintf('Timing per-channel predict (%d updates x %d channels)...\n', nPer, nCh);
for u = 1:nPer
    for j = 1:nCh
        xr = Xch{j}(u, :);
        t0 = tic; [~, Pp] = predict(MDL.(char(grpOf(j))), xr); tCh(u, j) = toc(t0) * 1000; %#ok<ASGLU>
    end
end
if C.SINGLE_THREAD, maxNumCompThreads(nThr0); end

%% ============================ 5) TOTAL BUDGET ============================
CMP = readtable(C.COMP_CSV, 'TextType', 'string');
chn = unique(CMP.Channel, 'stable');
cS = string(C.COMP_SCALP_CH); cI = string(C.COMP_IEEG_CH);
if ~ismember(cS, chn), cS = chn(1); if ~isempty(C.COMP_SCALP_CH), warning('Scalp benchmark channel not found; using %s.', cS); end, end
if ~ismember(cI, chn), cI = chn(min(2, numel(chn))); if ~isempty(C.COMP_IEEG_CH), warning('Intracranial benchmark channel not found; using %s.', cI); end, end
fcost = @(ch, col) sum(CMP.(col)(CMP.Channel == ch & ismember(CMP.Component, string(C.FEAT_COMPONENTS))));
featS = fcost(cS, 'Median_ms'); featI = fcost(cI, 'Median_ms'); featS95 = fcost(cS, 'P95_ms'); featI95 = fcost(cI, 'P95_ms');
hmm   = max(CMP.Median_ms(CMP.Component == "forward-HMM step")); hmm95 = max(CMP.P95_ms(CMP.Component == "forward-HMM step"));
gru   = max(CMP.Median_ms(CMP.Component == "GRU step"));          gru95 = max(CMP.P95_ms(CMP.Component == "GRU step"));
fprintf('Script 6 costs: features %.2f ms per scalp channel, %.2f ms per intracranial channel; HMM %.3f ms; GRU %.2f ms\n', featS, featI, hmm, gru);

R = {};
modes = ["PerChannelPredict","BatchedPredict","FlatArrays"];
for m = 1:nM
    inM = ismember(modOf, string(C.MONTAGES{m, 2}));
    nS = sum(inM & grpOf == "Scalp"); nI = sum(inM & grpOf == "iEEG");
    fe = nS * featS + nI * featI; fe95 = nS * featS95 + nI * featI95;
    for md = modes
        switch md
            case "PerChannelPredict", v = sum(tCh(:, inM), 2);
            case "BatchedPredict",    v = tBat(:, m);
            case "FlatArrays",        v = tFlat(:, m);
        end
        fm = median(v); f95 = prctile(v, 95);
        tot = fe + fm + hmm + gru; tot95 = fe95 + f95 + hmm95 + gru95;
        R{end+1} = table(string(C.MONTAGES{m, 1}), nS, nI, md, numel(v), fe, fm, f95, hmm, gru, tot, tot95, ...
            tot / C.UPDATE_BUDGET_MS, C.UPDATE_BUDGET_MS / tot, ...
            'VariableNames', {'Montage','nScalpCh','nIntracranialCh','ForestMode','nUpdatesTimed','Features_ms', ...
            'Forest_median_ms','Forest_p95_ms','HMM_ms','GRU_ms','Total_median_ms','Total_p95_ms', ...
            'FractionOf2sBudget','RealTimeFactor'}); %#ok<SAGROW>
    end
end
LAT = vertcat(R{:});
writetable(LAT, fullfile(C.TAB_DIR, 'Latency_Compute_v2.csv'));
fprintf('\n%-30s %-18s %10s %10s %10s %8s\n', 'Montage', 'Forest mode', 'Forest ms', 'Total ms', 'Total p95', 'x budget');
for r = 1:height(LAT)
    fprintf('%-30s %-18s %10.2f %10.2f %10.2f %8.3f\n', LAT.Montage(r), LAT.ForestMode(r), LAT.Forest_median_ms(r), ...
        LAT.Total_median_ms(r), LAT.Total_p95_ms(r), LAT.FractionOf2sBudget(r));
end
fprintf('S09 complete.\n');

%% ============================ LOCAL FUNCTIONS ============================
function out = ifelse(c, a, b)
if c, out = a; else, out = b; end
end

function F = flatten_forest(mdl)
% node arrays of every tree: predictor index (0 = leaf), threshold, children, class probabilities
nT = numel(mdl.Trained); F.nT = nT; F.K = numel(mdl.ClassNames); F.ClassNames = mdl.ClassNames;
F.w = ones(nT, 1);
try, w = mdl.TrainedWeights; if numel(w) == nT, F.w = w(:); end, catch, end
pn = mdl.PredictorNames;
F.var = cell(nT, 1); F.cut = F.var; F.kid = F.var; F.prob = F.var; F.br = F.var; F.nNodes = zeros(nT, 1);
for t = 1:nT
    tr = mdl.Trained{t};
    assert(isequal(tr.ClassNames, mdl.ClassNames), 'Class order differs in tree %d.', t);
    try
        ct = tr.CutType; assert(~any(strcmp(ct(tr.IsBranchNode), 'categorical')), 'Categorical split in tree %d.', t);
    catch ME
        if contains(ME.message, 'Categorical'), rethrow(ME); end
    end
    [~, v] = ismember(tr.CutPredictor, pn);                 % leaves have '' -> 0
    F.var{t}  = v(:);
    F.cut{t}  = tr.CutPoint(:);
    F.kid{t}  = tr.Children;
    F.prob{t} = tr.ClassProbability;
    F.br{t}   = logical(tr.IsBranchNode(:));
    F.nNodes(t) = numel(v);
end
end

function P = flat_predict(F, X)
% vectorized traversal; x < threshold -> left child (MATLAB convention); a missing
% predictor stops the row at the branch node (no surrogate splits were grown)
N = size(X, 1); P = zeros(N, F.K);
for t = 1:F.nT
    v = F.var{t}; cp = F.cut{t}; kid = F.kid{t}; br = F.br{t};
    node = ones(N, 1); act = br(node);
    while any(act)
        ia = find(act); nd = node(ia);
        x = X(ia + (v(nd) - 1) * N);
        nx = kid(nd, 1); r = x >= cp(nd); nx(r) = kid(nd(r), 2);
        miss = isnan(x); nx(miss) = nd(miss);
        node(ia) = nx; act(ia) = br(nx) & ~miss;
    end
    P = P + F.w(t) * F.prob{t}(node, :);
end
P = P / sum(F.w);
end

%% ===================== VERBATIM FROM S02 =====================
function W = window_info(Sk, C)
I = load(Sk.IdxFile, 'Session', 'Epochs', 'Channels');
E = I.Epochs; nEp = height(E);
nBlk = nEp * C.EPOCH_SEC / C.BLOCK_SEC;
tEnd = (1:nBlk)' * C.BLOCK_SEC;
e = min(floor((tEnd - 1e-9) / C.EPOCH_SEC) + 1, nEp);
bad = E.IsArtifact(e) | E.IsSeizure(e);
lab = E.Stage(e); lab(~E.Valid(e)) = NaN;
ok = (1:nBlk)' >= C.WIN_BLOCKS;
calibN = round(C.CALIB_MIN * 60 / C.BLOCK_SEC);
W = struct('nBlk', nBlk, 'TEnd', tEnd, 'Lab', lab, 'Upd', ok & ~bad, 'Ok', ok & ~bad, ...
    'Eval', ok & ~bad & isfinite(lab) & (1:nBlk)' > calibN, 'CalibN', calibN, 'Channels', I.Channels, ...
    'SessionType', string(I.Session.SessionType), 'NightEpochs', I.Session.NightEpochs);
end

function [Z, names] = load_channel(wfFile, var, W, C)
S = load(wfFile, var, 'FeatNames');
X = double(S.(var)); names = S.FeatNames;
col = cellfun(@(b) find(strcmp(names, ['SP_logBP_' b]), 1), C.BAND_NAMES);
[ia, ib] = find(triu(true(numel(col)), 1));
X = [X, X(:, col(ia)) - X(:, col(ib))];
names = [names, arrayfun(@(k) sprintf('RT_%s_over_%s', C.BAND_NAMES{ia(k)}, C.BAND_NAMES{ib(k)}), 1:numel(ia), 'UniformOutput', false)];
Z = causal_norm(X, W.Upd, W.CalibN, C);
end

function Z = causal_norm(Y, upd, calibN, C)
alpha = 1 - exp(-C.BLOCK_SEC / (C.TAU_MIN * 60));
y = Y; y(~upd, :) = NaN;
m0 = mean(y(1:calibN, :), 1, 'omitnan');  m0(~isfinite(m0)) = 0;
v0 = var(y(1:calibN, :), 0, 1, 'omitnan'); v0(~(v0 > 0)) = 1;
y = fillmissing(y, 'previous', 1);
lead = isnan(y); if any(lead(:)), M0 = repmat(m0, size(y, 1), 1); y(lead) = M0(lead); end
mu  = filter(alpha, [1 alpha-1], y,    (1-alpha) * m0, 1);
ex2 = filter(alpha, [1 alpha-1], y.^2, (1-alpha) * (v0 + m0.^2), 1);
z = (Y - mu) ./ sqrt(max(ex2 - mu.^2, 1e-12));
z = max(min(z, 8), -8); z(~isfinite(z)) = 0;
Z = single(z);
end

function X = indicators(CHs, grp, C)
if strcmp(grp, 'Scalp'), X = single(CHs.ScalpRegion == string(C.SCALP_REGIONS));
else, X = single(CHs.System == string(C.IND_SYSTEMS)); end
end

function idx = balanced(y, codes, maxRows, seed)
rs = RandStream('mt19937ar', 'Seed', seed);
cap = floor(maxRows / numel(codes)); idx = cell(numel(codes), 1);
for k = 1:numel(codes)
    ik = find(y == codes(k));
    if numel(ik) > cap, ik = ik(randperm(rs, numel(ik), cap)); end
    idx{k} = ik;
end
idx = sort(vertcat(idx{:}));
end

function mdl = train_rf(X, y, C)
t = templateTree('MinLeafSize', C.RF_MIN_LEAF, 'NumVariablesToSample', max(1, round(sqrt(size(X, 2)))), 'Reproducible', true);
mdl = compact(fitcensemble(X, y, 'Method', 'Bag', 'NumLearningCycles', C.RF_TREES, 'Learners', t, ...
    'ClassNames', C.STAGE_CODES, 'Options', C.RF_OPTS));
end
