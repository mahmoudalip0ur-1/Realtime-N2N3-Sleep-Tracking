%% S02_Causal_Channel_Models_LOSO.m
% Channel-level random forests and causal stage posteriors every 2 s,
% leave-one-subject-out (LOSO).
%   Features: S01 windows (56) + 28 band-power ratios = 84 per channel, with a
%   running z-score (exponential, tau = 60 min) initialised on the first 10 min
%   (calibration, never evaluated); artifact and seizure windows do not update
%   it. Labels: the window ending at t takes the expert stage of the epoch
%   containing t. Per fold, one scalp and one intracranial forest (100 trees,
%   min leaf 5, sqrt(p) predictors, class-balanced <= 120,000 rows) with
%   channel-type indicators (scalp region / anatomical system). Channel
%   posteriors are combined per unit by plain and confidence-weighted
%   (w = 1 - H/log 5, 'ConfW') averaging. Fold prior and 2-s transition matrix
%   come from the training subjects.
% INPUT : Index files, S01 window features
% OUTPUT: <OUT_DIR>/Models_LOSO/TrainPool.mat (training rows; keep private)
%         <OUT_DIR>/Causal_Posteriors_LOSO/CausalPost_Sub<ID>_<Tag>.mat
% =========================================================================
clear; clc; close all;
CFG = config_study();               % local folders: config_local.m

%% ============================ CONFIGURATION ============================
C.PREP_DIR  = CFG.PREP_DIR;
C.IDX_DIR   = fullfile(C.PREP_DIR, 'Index');
C.OUT_DIR   = CFG.OUT_DIR;
C.WF_DIR    = fullfile(C.OUT_DIR, 'Window_Features');
C.POST_DIR  = fullfile(C.OUT_DIR, 'Causal_Posteriors_LOSO');
C.MODEL_DIR = fullfile(C.OUT_DIR, 'Models_LOSO');
C.STAGE_CODES = [0 1 2 3 4];
C.BAND_NAMES  = {'SO','Delta','Theta','Alpha','Sigma','Beta','Gamma','HGamma'};
C.EPOCH_SEC = 30; C.BLOCK_SEC = 2; C.WIN_BLOCKS = 5;
C.TAU_MIN   = 60;                  % running z-score time constant
C.CALIB_MIN = 10;                  % calibration period (not evaluated)
C.RF_TREES  = 100; C.RF_MIN_LEAF = 5;
C.MAX_TRAIN_ROWS = 120000;         % per model, class-balanced
C.POOL_PER_CLASS = 4000;           % candidate rows per class / session / group
C.RNG_SEED  = 7; C.HMM_PSEUDO = 1;
C.SCALP_REGIONS = {'Scalp_FrontoPolar','Scalp_Central','Scalp_Temporal','Scalp_Posterior'};
C.IND_SYSTEMS   = {'MesialTemporal','TemporalNeocortex','Thalamus','WhiteMatter'};
USE_PARFOR = true; N_WORKERS = 0; GB_PER_WORKER = 1.5;
FORCE_REBUILD = false;
GROUPS = {'Scalp','iEEG'};

for d = {C.POST_DIR, C.MODEL_DIR}, if ~exist(d{1}, 'dir'), mkdir(d{1}); end, end
hasPCT = USE_PARFOR && ~isempty(ver('parallel')) && license('test', 'Distrib_Computing_Toolbox');
if hasPCT
    nW = N_WORKERS;
    if nW == 0
        nW = feature('numcores');
        if ispc, [~, sysm] = memory; nW = max(1, min(nW, floor(sysm.PhysicalMemory.Available / 2^30 / GB_PER_WORKER))); end
    end
    clus = parcluster('local'); nW = min(nW, clus.NumWorkers);          % never above the profile limit
    pl = gcp('nocreate'); if isempty(pl) || pl.NumWorkers ~= nW, delete(pl); parpool(clus, nW); end
end
C.RF_OPTS = statset('UseParallel', hasPCT);
fprintf('Mode: %s\n', ifelse(hasPCT, sprintf('parallel (%d workers)', gcp('nocreate').NumWorkers), 'serial'));
fPool = @pool_session;

%% ============================ SESSIONS ============================
idxFiles = dir(fullfile(C.IDX_DIR, 'Index_Sub*.mat'));
nSes = numel(idxFiles);
SES = struct('Subject', cell(nSes, 1));
for k = 1:nSes
    I = load(fullfile(C.IDX_DIR, idxFiles(k).name), 'Session');
    SES(k).Subject = I.Session.Subject; SES(k).DateTag = I.Session.DateTag;
    SES(k).IdxFile = fullfile(C.IDX_DIR, idxFiles(k).name);
    SES(k).WFFile  = fullfile(C.WF_DIR, sprintf('WinFeat_Sub%s_%s.mat', I.Session.Subject, I.Session.DateTag));
    SES(k).OutFile = fullfile(C.POST_DIR, sprintf('CausalPost_Sub%s_%s.mat', I.Session.Subject, I.Session.DateTag));
    assert(isfile(SES(k).WFFile) && ismember('Done', who('-file', SES(k).WFFile)), 'Incomplete window features: %s (run Script 1)', SES(k).WFFile);
end
subjects = unique({SES.Subject}, 'stable');

%% ============================ 1) TRAINING POOL (parallel over sessions, cached) ============================
poolFile = fullfile(C.MODEL_DIR, 'TrainPool.mat');
if isfile(poolFile) && ~FORCE_REBUILD
    load(poolFile, 'POOL', 'FEAT_NAMES', 'IND_NAMES'); fprintf('Training pool loaded from cache.\n');
else
    tP = tic; PO = cell(nSes, 1);
    if hasPCT
        q = parallel.pool.DataQueue; afterEach(q, @(m) fprintf('%s', m));
        parfor k = 1:nSes
            PO{k} = fPool(SES(k), C, GROUPS, k);
            send(q, sprintf('  pool: Sub%s %s done\n', SES(k).Subject, SES(k).DateTag));
        end
    else
        for k = 1:nSes, PO{k} = pool_session(SES(k), C, GROUPS, k); fprintf('  pool %d/%d (%.1f min)\n', k, nSes, toc(tP)/60); end
    end
    POOL = [PO{:}]; FEAT_NAMES = POOL(1).FeatNames; IND_NAMES = POOL(1).IndNames;
    POOL = rmfield(POOL, {'FeatNames','IndNames'});
    save(poolFile, 'POOL', 'FEAT_NAMES', 'IND_NAMES', '-v7.3', '-nocompression');
    fprintf('Training pool built (%.1f min).\n', toc(tP)/60);
end

%% ============================ 2) LOSO FOLDS ============================
tAll = tic; nDoneF = 0;
todoF = find(arrayfun(@(i) FORCE_REBUILD || ~all(arrayfun(@(k) isfile(SES(k).OutFile), find(strcmp({SES.Subject}, subjects{i})))), 1:numel(subjects)));
fprintf('%d fold(s) to run.\n', numel(todoF));
for i = todoF
    tF = tic; fprintf('=== Causal fold: test Sub%s ===\n', subjects{i});
    te = find(strcmp({SES.Subject}, subjects{i})); tr = find(~strcmp({SES.Subject}, subjects{i}));
    cnt = sum(vertcat(POOL(tr).Counts), 1); Prior = (cnt + 1) / sum(cnt + 1);
    TC = zeros(numel(C.STAGE_CODES)); for k = tr, TC = TC + POOL(k).Trans; end
    A2 = (TC + C.HMM_PSEUDO) ./ sum(TC + C.HMM_PSEUDO, 2);
    MDL = struct();
    for g = 1:numel(GROUPS)
        P = [POOL(tr).(GROUPS{g})]; X = vertcat(P.X); y = vertcat(P.y);
        if isempty(y), continue; end
        pick = balanced(y, C.STAGE_CODES, C.MAX_TRAIN_ROWS, C.RNG_SEED + i);
        tM = tic; MDL.(GROUPS{g}) = train_rf(X(pick, :), y(pick), C);
        fprintf('  %-5s RF: %d rows x %d features (%.1f min)\n', GROUPS{g}, numel(pick), size(X, 2), toc(tM)/60);
        clear X y P
    end
    todoS = te(arrayfun(@(k) FORCE_REBUILD || ~isfile(SES(k).OutFile), te));
    for r = 1:numel(todoS)                       % sessions in turn, channels in parallel (all workers busy)
        t0 = tic; predict_session(SES(todoS(r)), MDL, Prior, A2, C, GROUPS, hasPCT);
        fprintf('  predicted Sub%s %s (%.1f min)\n', SES(todoS(r)).Subject, SES(todoS(r)).DateTag, toc(t0)/60);
    end
    clear MDL
    nDoneF = nDoneF + 1;
    fprintf('  fold done (%.1f min) | folds %d/%d | ETA %.1f h\n', toc(tF)/60, nDoneF, numel(todoF), toc(tAll)/nDoneF*(numel(todoF)-nDoneF)/3600);
end
fprintf('Causal posteriors complete.\n');

%% ============================ LOCAL FUNCTIONS ============================
function out = ifelse(c, a, b)
if c, out = a; else, out = b; end
end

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
% window features of one channel -> + band ratios -> causal running z-score
S = load(wfFile, var, 'FeatNames');
X = double(S.(var)); names = S.FeatNames;
col = cellfun(@(b) find(strcmp(names, ['SP_logBP_' b]), 1), C.BAND_NAMES);
[ia, ib] = find(triu(true(numel(col)), 1));
X = [X, X(:, col(ia)) - X(:, col(ib))];
names = [names, arrayfun(@(k) sprintf('RT_%s_over_%s', C.BAND_NAMES{ia(k)}, C.BAND_NAMES{ib(k)}), 1:numel(ia), 'UniformOutput', false)];
Z = causal_norm(X, W.Upd, W.CalibN, C);
end

function Z = causal_norm(Y, upd, calibN, C)
% exponentially weighted running mean/variance; frozen during non-update windows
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

function P = pool_session(Sk, C, GROUPS, seed)
W = window_info(Sk, C); CH = W.Channels;
rs = RandStream('mt19937ar', 'Seed', C.RNG_SEED + seed);
ev = find(W.Eval);
for g = 1:numel(GROUPS)
    ch = find(CH.Modality == string(GROUPS{g}));
    Xs = {}; ys = {};
    per = ceil(C.POOL_PER_CLASS / max(1, numel(ch)));
    for c = ch'
        [Z, names] = load_channel(Sk.WFFile, char(CH.VarName(c)), W, C);
        ind = indicators(CH(c, :), GROUPS{g}, C);
        for s = C.STAGE_CODES
            bk = ev(W.Lab(ev) == s);
            if isempty(bk), continue; end
            bk = bk(randperm(rs, numel(bk), min(numel(bk), per)));
            Xs{end+1} = [Z(bk, :), repmat(ind, numel(bk), 1)]; %#ok<AGROW>
            ys{end+1} = repmat(s, numel(bk), 1);               %#ok<AGROW>
        end
    end
    P.(GROUPS{g}) = struct('X', vertcat(Xs{:}), 'y', vertcat(ys{:}));
end
P.Counts = arrayfun(@(s) sum(W.Lab(W.Eval) == s), C.STAGE_CODES);
a = W.Lab(1:end-1); b = W.Lab(2:end); ok = isfinite(a) & isfinite(b);
[~, ia] = ismember(a(ok), C.STAGE_CODES); [~, ib] = ismember(b(ok), C.STAGE_CODES);
P.Trans = accumarray([ia ib], 1, [numel(C.STAGE_CODES) numel(C.STAGE_CODES)]);
P.FeatNames = names; P.IndNames = struct('Scalp', {strcat('IND_', C.SCALP_REGIONS)}, 'iEEG', {strcat('IND_', C.IND_SYSTEMS)});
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

function p = channel_posterior(wfFile, var, CHrow, grp, mdl, W, C)
Z = load_channel(wfFile, var, W, C);
[~, p] = predict(mdl, [Z, repmat(indicators(CHrow, grp, C), W.nBlk, 1)]);
p = single(p);
end

function U = unit_defs(CH, grp)
U = struct('Names', {{}}, 'Idx', {{}}, 'Class', strings(1, 0), 'SOZEx', false(1, 0));
if strcmp(grp, 'Scalp')
    U = add_unit(U, 'Scalp', (1:height(CH))', "Modality", false);
    nt = find(CH.ScalpRegion ~= "Scalp_Temporal");
    if numel(nt) < height(CH), U = add_unit(U, 'Scalp_noTemporal', nt, "ScalpVariant", false); end
    ur = unique(CH.ScalpRegion, 'stable');
    for r = 1:numel(ur), U = add_unit(U, char(ur(r)), find(CH.ScalpRegion == ur(r)), "ScalpRegion", false); end
    return
end
U = add_unit(U, 'iEEG_All', (1:height(CH))', "Modality", false);
U = add_unit(U, 'iEEG_GM', find(CH.System ~= "WhiteMatter"), "Modality", false);
us = unique(CH.System(~ismember(CH.System, ["Mixed","Other"])), 'stable');
for k = 1:numel(us), U = add_unit(U, char(us(k)), find(CH.System == us(k)), "System", false); end
ut = unique(CH.Structure(CH.Structure ~= ""), 'stable');
for k = 1:numel(ut), U = add_unit(U, char(ut(k)), find(CH.Structure == ut(k)), "Structure", false); end
uf = unique(CH.Family(CH.Family ~= ""), 'stable');
for k = 1:numel(uf), U = add_unit(U, char(uf(k)), find(CH.Family == uf(k)), "ThalFamily", false); end
nB = numel(U.Names);
for k = 1:nB
    ix = U.Idx{k}; ns = ix(~CH.SOZ(ix));
    if any(CH.SOZ(ix)) && ~isempty(ns), U = add_unit(U, [U.Names{k} '|nonSOZ'], ns, U.Class(k), true); end
end
end

function U = add_unit(U, name, ix, cls, sozEx)
if isempty(ix), return; end
U.Names{end+1} = name; U.Idx{end+1} = ix(:); U.Class(end+1) = string(cls); U.SOZEx(end+1) = sozEx;
end

function predict_session(Sk, MDL, Prior, A2, C, GROUPS, usePar)
% channels predicted in parallel; each worker returns only its channel's posteriors
% (~1 MB); unit sums (Mean and confidence-weighted) accumulated here
W = window_info(Sk, C); CH = W.Channels; nB = W.nBlk; K = numel(C.STAGE_CODES);
UnitNames = {}; UnitClass = strings(1, 0); UnitSOZEx = false(1, 0); UnitNCh = []; UnitGroup = strings(1, 0); UP = {}; UW = {};
fCh = @channel_posterior;
for g = 1:numel(GROUPS)
    grp = GROUPS{g};
    if ~isfield(MDL, grp), continue; end
    ch = find(CH.Modality == string(grp));
    if isempty(ch), continue; end
    U = unit_defs(CH(ch, :), grp); nU = numel(U.Names);
    member = false(numel(ch), nU); for u = 1:nU, member(U.Idx{u}, u) = true; end
    Pc = cell(numel(ch), 1); mdl = MDL.(grp); vn = cellstr(CH.VarName(ch)); CHg = CH(ch, :);
    if usePar
        parfor j = 1:numel(ch), Pc{j} = fCh(Sk.WFFile, vn{j}, CHg(j, :), grp, mdl, W, C); end
    else
        for j = 1:numel(ch), Pc{j} = channel_posterior(Sk.WFFile, vn{j}, CHg(j, :), grp, mdl, W, C); end
    end
    sP = zeros(nB, K, nU, 'single'); sWP = sP; sW = zeros(nB, nU, 'single');
    for j = 1:numel(ch)
        p = Pc{j}; w = 1 - (-sum(p .* log(max(p, 1e-12)), 2) / log(K)) + 1e-3;
        for u = find(member(j, :))
            sP(:, :, u) = sP(:, :, u) + p; sWP(:, :, u) = sWP(:, :, u) + p .* w; sW(:, u) = sW(:, u) + w;
        end
    end
    clear Pc
    for u = 1:nU
        UP{end+1} = sP(:, :, u) / numel(U.Idx{u});          %#ok<AGROW>
        UW{end+1} = sWP(:, :, u) ./ sW(:, u);                %#ok<AGROW>
    end
    UnitNames = [UnitNames, U.Names]; UnitClass = [UnitClass, U.Class]; UnitSOZEx = [UnitSOZEx, U.SOZEx]; %#ok<AGROW>
    UnitNCh = [UnitNCh, cellfun(@numel, U.Idx)]; UnitGroup = [UnitGroup, repmat(string(grp), 1, nU)];      %#ok<AGROW>
end
UnitPost = cat(3, UP{:}); UnitPostW = cat(3, UW{:});
Lab = W.Lab; OkW = W.Ok; EvalW = W.Eval; TEnd = W.TEnd; Subject = Sk.Subject; DateTag = Sk.DateTag;
SessionType = W.SessionType; NightEpochs = W.NightEpochs;
save(Sk.OutFile, 'UnitNames', 'UnitClass', 'UnitSOZEx', 'UnitNCh', 'UnitGroup', 'UnitPost', 'UnitPostW', 'Lab', ...
    'OkW', 'EvalW', 'TEnd', 'Prior', 'A2', 'Subject', 'DateTag', 'SessionType', 'NightEpochs', '-v7.3', '-nocompression');
end