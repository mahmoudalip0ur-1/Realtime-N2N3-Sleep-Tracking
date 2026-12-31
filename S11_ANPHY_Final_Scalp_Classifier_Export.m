%% S11_ANPHY_Final_Scalp_Classifier_Export.m
% Final scalp N2+N3 tracker trained on all ANPHY-Sleep participants (public
% data), exported for release.
%   Uses the S08 training pool of the chosen reference (default FCz, the
%   reference of the released model) and the S08 settings: one scalp random
%   forest on all participants (class-balanced <= 120,000 rows, seed fixed),
%   prior and 2-s transition matrix, 30-s transition matrix for the Markov
%   forecast, and one GRU per horizon (k = 0, 1, 2, 4 epochs) trained on the
%   out-of-fold (LOSO) scalp posteriors saved by S08. The forest is also
%   flattened into node arrays (as S09) and the GRU weights are exported as
%   plain matrices, so the model can be ported outside MATLAB. A self-check
%   compares flat-array and predict() posteriors on one recording.
%   The exported file holds model parameters only: no EEG, no features, no
%   labels and no participant identifiers.
% INPUT : <OUT_DIR>/ANPHY_External/Models_<Ref>/TrainPool.mat, Posteriors_<Ref>/,
%         Index/, Features_<Ref>/ (S07, S08)
% OUTPUT: <OUT_DIR>/ANPHY_External/Release/ANPHY_Scalp_N2N3_Tracker_<Ref>.mat
%         (MODEL struct; apply with functions/n2n3_tracker_apply.m)
% =========================================================================
clear; clc; close all;
CFG = config_study();               % local folders: config_local.m

%% ============================ CONFIGURATION ============================
C.OUT_DIR  = CFG.ANPHY_OUT_DIR;
C.IDX_DIR  = fullfile(C.OUT_DIR, 'Index');
C.REL_DIR  = fullfile(C.OUT_DIR, 'Release');
C.REF      = 'FCz';                           % reference of the released model ('FCz' | 'Original')
C.PRIMARY_GATE = 'online';
% ---- identical to S08 ----
C.STAGE_CODES = [0 1 2 3 4]; C.STAGE_NAMES = {'W','N1','N2','N3','REM'}; C.N_STAGES = 5;
C.TARGET = [2 3];
C.EPOCH_SEC = 30; C.BLOCK_SEC = 2; C.EP_BLOCKS = 15; C.WIN_BLOCKS = 5;
C.BAND_NAMES = {'SO','Delta','Theta','Alpha','Sigma','Beta','Gamma','HGamma'};
C.TAU_MIN = 60; C.CALIB_MIN = 10;
C.RF_TREES = 100; C.RF_MIN_LEAF = 5; C.MAX_TRAIN_ROWS = 120000; C.POOL_PER_CLASS = 4000;
C.RNG_SEED = 7; C.HMM_PSEUDO = 1;
C.SCALP_REGIONS = {'Scalp_FrontoPolar','Scalp_Central','Scalp_Temporal','Scalp_Posterior'};
C.NORM_FREEZE = 'online';                     % 'online' | 'none'
C.TRAIN_ROWS  = 'online';                     % 'online' | 'none'
C.HORIZONS_EPOCHS = [0 1 2 4];
C.GRU_HIDDEN = 32; C.GRU_EPOCHS = 12; C.GRU_CHUNK_MIN = 30;
C.GATE_THR_ON = 0.5; C.GATE_THR_OFF = 0.5; C.GATE_CONSEC = 3;
% ---- feature engine and online artifact flags (identical to S07; stored in the model) ----
C.SCALP24  = {'FP1','FP2','F7','F8','F9','F10','F3','F4','FZ','C3','C4','CZ','T7','T8','T9','T10', ...
              'P3','P4','PZ','P7','P8','O1','O2','OZ'};
C.ALIASES  = {'T3','T7'; 'T4','T8'; 'T5','P7'; 'T6','P8'};
C.FS = 256; C.HYP_ONSET_SEC = 0;              % hypnogram epoch 1 onset (s) if the file has none
% ---- features: identical to S01 ----
C.EPOCH_SEC = 30; C.BLOCK_N = 512; C.BLOCK_SEC = 2; C.WIN_BLOCKS = 5;
C.HP_HZ = 0.3; C.NOTCH_HZ = [58 62];
C.BANDS = [0.5 2; 2 4; 4 8; 8 12; 12 16; 16 30; 30 58; 62 118];
C.BAND_NAMES = {'SO','Delta','Theta','Alpha','Sigma','Beta','Gamma','HGamma'};
C.BAND_FILT_ORDER = 3; C.PSD_FMAX = 118; C.APER_FIT_HZ = [2 40]; C.SLOPE_HI_HZ = [30 45];
C.HFD_KMAX = 8; C.LZC_STRIDE = 1; C.SEG_BLOCKS = 1800; C.WARMUP_SEC = 60;
% ---- online artifact flags ----
C.ART_BB_BAND = [4 50]; C.ART_BB_MULT = 6; C.ART_MUS_BAND = [26.25 32]; C.ART_MUS_MULT = 4;
C.ART_MEDIAN_MIN = 5; C.ART_FLAT_REL = 1e-4;
C.SCALP_GROUPS = struct('Scalp_FrontoPolar', {{'FP1','FP2','F7','F8','F9','F10'}}, ...
                        'Scalp_Central',     {{'F3','F4','FZ','C3','C4','CZ'}}, ...
                        'Scalp_Temporal',    {{'T7','T8','T9','T10'}}, ...
                        'Scalp_Posterior',   {{'P3','P4','PZ','P7','P8','O1','O2','OZ'}});
USE_PARFOR = true;

if ~exist(C.REL_DIR, 'dir'), mkdir(C.REL_DIR); end
hasPCT = USE_PARFOR && ~isempty(ver('parallel')) && license('test', 'Distrib_Computing_Toolbox');
if hasPCT && isempty(gcp('nocreate')), parpool('local'); end
C.RF_OPTS = statset('UseParallel', hasPCT);
H = C.HORIZONS_EPOCHS; K = C.N_STAGES;
D.FEAT = fullfile(C.OUT_DIR, ['Features_' C.REF]); D.MOD = fullfile(C.OUT_DIR, ['Models_' C.REF]);
D.POST = fullfile(C.OUT_DIR, ['Posteriors_' C.REF]);

%% ============================ 1) FOREST, PRIOR, TRANSITIONS (all participants) ============================
poolFile = fullfile(D.MOD, 'TrainPool.mat');
assert(isfile(poolFile), 'Missing %s (run S08 first).', poolFile);
load(poolFile, 'POOL'); nP = numel(POOL);
cnt = sum(vertcat(POOL.Counts), 1); Prior = (cnt + 1) / sum(cnt + 1);
TC = zeros(K); for k = 1:nP, TC = TC + POOL(k).Trans; end
A2 = (TC + C.HMM_PSEUDO) ./ sum(TC + C.HMM_PSEUDO, 2);
X = vertcat(POOL.X); y = vertcat(POOL.y); clear POOL
pick = balanced(y, C.STAGE_CODES, C.MAX_TRAIN_ROWS, C.RNG_SEED);
rng(C.RNG_SEED, 'twister'); tF = tic;
mdl = train_rf(X(pick, :), y(pick), C);
nPred = size(X, 2); nRows = numel(pick); clear X y
fprintf('Forest: %d participants, %d rows x %d predictors (%.1f min)\n', nP, nRows, nPred, toc(tF) / 60);

%% ============================ 2) GRUs (out-of-fold S08 posteriors of all participants) ============================
pf = dir(fullfile(D.POST, 'Post_*.mat'));
assert(numel(pf) == nP, 'Posteriors_%s has %d files, training pool %d participants.', C.REF, numel(pf), nP);
VARS = {'UnitNames','UnitGate','UnitPost','Lab','TEnd','Subject'};
S = arrayfun(@(f) load(fullfile(f.folder, f.name), VARS{:}), pf);
Sg = primary_only(S, "Scalp|" + C.PRIMARY_GATE);
A30 = trans_matrix(arrayfun(@(k) S(k).Lab(C.EP_BLOCKS:C.EP_BLOCKS:end), 1:numel(S), 'UniformOutput', false), C.STAGE_CODES, C.HMM_PSEUDO);
clear S
NETS = cell(1, numel(H)); fTr = @train_gru_job_1; tG = tic;
if hasPCT && numel(H) > 1, parfor h = 1:numel(H), NETS{h} = fTr(Sg, 0, H(h), C, 'cpu'); end   % iTest = 0: no participant held out
else, for h = 1:numel(H), NETS{h} = train_gru_job_1(Sg, 0, H(h), C, 'auto'); end, end
clear Sg
fprintf('GRUs: %d horizons (%.1f min)\n', numel(H), toc(tG) / 60);

%% ============================ 3) PORTABLE EXPORT + SELF-CHECK ============================
FLAT = flatten_forest(mdl);
GRUW = cell(1, numel(H));
for h = 1:numel(H)
    Lg = NETS{h}.Layers(arrayfun(@(l) isa(l, 'nnet.cnn.layer.GRULayer'), NETS{h}.Layers));
    Lf = NETS{h}.Layers(arrayfun(@(l) isa(l, 'nnet.cnn.layer.FullyConnectedLayer'), NETS{h}.Layers));
    GRUW{h} = struct('HorizonEpochs', H(h), 'InputWeights', Lg.InputWeights, 'RecurrentWeights', Lg.RecurrentWeights, ...
        'Bias', Lg.Bias, 'GateOrder', 'reset, update, candidate (MATLAB gruLayer)', 'ResetGateMode', Lg.ResetGateMode, ...
        'FC_Weights', Lf.Weights, 'FC_Bias', Lf.Bias, 'Output', 'softmax over C.STAGE_CODES');
end
idx = dir(fullfile(C.IDX_DIR, 'Index_*.mat')); sid = erase(idx(1).name, ["Index_", ".mat"]);
Sk = struct('Idx', fullfile(idx(1).folder, idx(1).name), 'Feat', fullfile(D.FEAT, ['WinFeat_' sid '.mat']));
W = window_info_anphy(Sk, C);
Q = load(Sk.Feat, 'Channels', 'ArtOnline', 'FeatNames'); CH = Q.Channels;
Z = load_channel_anphy(Sk.Feat, char(CH.VarName(1)), upd_mask(W, Q.ArtOnline(:, 1), C), W.CalibN, C);
Xc = double([Z, repmat(region_ind(CH(1, :), C), W.nBlk, 1)]);
[~, Pp] = predict(mdl, Xc); Pf = flat_predict(FLAT, Xc);
chk = max(abs(Pp(:) - Pf(:)));
fprintf('Self-check (one channel, %d windows): max |flat - predict| = %.2e\n', W.nBlk, chk);
assert(chk < 1e-6, 'Flat-array inference does not reproduce predict().');

%% ============================ 4) MODEL STRUCT ============================
bn = C.BAND_NAMES; [ia, ib] = find(triu(true(numel(bn)), 1));
MODEL = struct();
MODEL.Description = ['Causal scalp-EEG sleep-stage tracker (W, N1, N2, N3, REM; N2+N3 = p(N2) + p(N3)), ' ...
    'one update every 2 s from the preceding 10 s. Trained on all participants of ANPHY-Sleep.'];
MODEL.TrainingData = sprintf(['ANPHY-Sleep (Wei et al., Sci Data 11:896, 2024; CC0 1.0), %d participants, ' ...
    '%s reference, %d scalp electrodes'], nP, C.REF, numel(C.SCALP24));
MODEL.Created = char(datetime('today', 'Format', 'yyyy-MM-dd'));
MODEL.MATLAB = version;
MODEL.Reference = C.REF;
MODEL.Electrodes = C.SCALP24;
MODEL.ScalpRegions = C.SCALP_REGIONS;
MODEL.RegionElectrodes = C.SCALP_GROUPS;
MODEL.StageCodes = C.STAGE_CODES; MODEL.StageNames = C.STAGE_NAMES; MODEL.TargetN2N3 = C.TARGET;
MODEL.FeatNames56 = Q.FeatNames;
MODEL.PredictorNames = [Q.FeatNames, arrayfun(@(k) sprintf('RT_%s_over_%s', bn{ia(k)}, bn{ib(k)}), 1:numel(ia), 'UniformOutput', false), ...
    strcat('IND_', C.SCALP_REGIONS)];
assert(numel(MODEL.PredictorNames) == nPred, 'Predictor count mismatch.');
MODEL.FeatureEngine = rmfield(C, intersect(fieldnames(C), {'OUT_DIR','IDX_DIR','REL_DIR','RF_OPTS'}));
MODEL.Normalization = struct('TauMin', C.TAU_MIN, 'CalibMin', C.CALIB_MIN, 'Clip', 8, ...
    'Note', 'running z-score, frozen on windows flagged by the online artifact detector');
MODEL.Forest = mdl;                              % CompactClassificationBaggedEnsemble (no training rows)
MODEL.FlatForest = FLAT;                          % node arrays: predictor index, threshold, children, class probabilities
MODEL.ChannelWeighting = 'ConfW: w = 1 - H(p)/log(5) + 1e-3, channels flagged by the online artifact detector excluded';
MODEL.Prior = Prior; MODEL.A2 = A2; MODEL.A30 = A30;
MODEL.HorizonsEpochs = H;
MODEL.GRU = NETS;                                % SeriesNetwork per horizon; inputs [5 posteriors; phase/30; elapsed s/36000]
MODEL.GRU_Weights = GRUW;
MODEL.ControlRule = struct('On', C.GATE_THR_ON, 'Off', C.GATE_THR_OFF, 'ConsecutiveUpdates', C.GATE_CONSEC);
MODEL.SelfCheck_MaxAbsDiff_FlatVsPredict = chk;
outF = fullfile(C.REL_DIR, sprintf('ANPHY_Scalp_N2N3_Tracker_%s.mat', C.REF));
save(outF, 'MODEL', '-v7.3');
d = dir(outF); fprintf('Saved %s (%.1f MB)\nS11 complete.\n', outF, d.bytes / 2^20);

%% ============================ LOCAL FUNCTIONS ============================
%% ---- verbatim from S08 ----
function W = window_info_anphy(Sk, C)
I = load(Sk.Idx, 'Session', 'Epochs');
Q = load(Sk.Feat, 'GapBlk', 'nBlk');
E = I.Epochs; nEp = height(E); nBlk = Q.nBlk;
tEnd = (1:nBlk)' * C.BLOCK_SEC;
e = min(floor((tEnd - 1e-9) / C.EPOCH_SEC) + 1, nEp);
lab = E.Stage(e); lab(~E.Valid(e)) = NaN;
gapW = movmax(double(Q.GapBlk(:)), [C.WIN_BLOCKS - 1 0]) > 0;
calibN = round(C.CALIB_MIN * 60 / C.BLOCK_SEC);
ok = (1:nBlk)' >= C.WIN_BLOCKS & ~gapW;
W = struct('nBlk', nBlk, 'TEnd', tEnd, 'Lab', lab, 'Ok', ok, 'Eval', ok & isfinite(lab) & (1:nBlk)' > calibN, ...
    'CalibN', calibN, 'EpochIdx', e, 'NightEpochs', I.Session.NightEpochs, 'SPTEpochs', I.Session.SPTEpochs, 'Subject', string(I.Session.Subject));
end

function [Z, names] = load_channel_anphy(featFile, var, upd, calibN, C)
% window features of one channel -> + 28 band ratios -> causal running z-score (S02)
S = load(featFile, var, 'FeatNames');
X = double(S.(var)); names = S.FeatNames;
col = cellfun(@(b) find(strcmp(names, ['SP_logBP_' b]), 1), C.BAND_NAMES);
[ia, ib] = find(triu(true(numel(col)), 1));
X = [X, X(:, col(ia)) - X(:, col(ib))];
Z = causal_norm(X, upd, calibN, C);
end

function u = upd_mask(W, artOn, C)
u = W.Ok;
if strcmp(C.NORM_FREEZE, 'online'), u = u & ~artOn; end
end

function X = region_ind(CHrow, C)
X = single(CHrow.ScalpRegion == string(C.SCALP_REGIONS));
end

function Sg = primary_only(S, unitName)
% minimal copy for GRU training: the primary unit's posterior, labels, times
Sg = struct('Subject', {S.Subject}, 'Lab', {S.Lab}, 'TEnd', {S.TEnd}, 'UnitPost', []);
for k = 1:numel(S)
    u = find(S(k).UnitNames + "|" + S(k).UnitGate == unitName, 1);
    if ~isempty(u), Sg(k).UnitPost = S(k).UnitPost(:, :, u); end
end
end

function X = gru_inputs_1(Sk, unitIdx, C)
[~, phase] = epoch_grid(Sk, C);
X = [double(Sk.UnitPost(:, :, unitIdx))'; phase' / C.EPOCH_SEC; Sk.TEnd' / 36000];
end

function net = train_gru_job_1(Sg, iTest, h, C, env)
% one (fold x horizon) GRU, single modality: 30-min chunks of the other participants' posteriors
CHUNK_N = round(C.GRU_CHUNK_MIN * 60 / C.BLOCK_SEC);
Xc = {}; Yc = {}; yAll = [];
for k = setdiff(1:numel(Sg), iTest)
    if isempty(Sg(k).UnitPost), continue; end
    Xf = single(gru_inputs_1(Sg(k), 1, C));
    [eW, ~, stEp] = epoch_grid(Sg(k), C);
    if all(isnan(stEp)), continue; end
    stF = fillmissing(fillmissing(stEp, 'previous'), 'next'); T = numel(eW); nE = numel(stEp);
    for a = 1:CHUNK_N:(T - CHUNK_N + 1)
        idx = a:(a + CHUNK_N - 1);
        Xc{end+1, 1} = Xf(:, idx); Yc{end+1, 1} = categorical(stF(min(eW(idx) + h, nE))', C.STAGE_CODES); %#ok<AGROW>
        yAll = [yAll; stF(eW(idx))]; %#ok<AGROW>
    end
end
freq = arrayfun(@(c) sum(yAll == c), C.STAGE_CODES); freq = max(freq, 1) / sum(freq);
w = 1 ./ sqrt(freq); w = w / mean(w);
net = train_gru_net(Xc, Yc, w, C.N_STAGES + 2, C, env);
end

function net = train_gru_net(Xc, Yc, w, nIn, C, env)
% S03 architecture and training options (unchanged); env = 'cpu' inside parfor workers
layers = [sequenceInputLayer(nIn, 'Normalization', 'none')
          gruLayer(C.GRU_HIDDEN, 'OutputMode', 'sequence')
          dropoutLayer(0.2)
          fullyConnectedLayer(C.N_STAGES)
          softmaxLayer
          classificationLayer('Classes', categorical(C.STAGE_CODES), 'ClassWeights', w)];
opts = trainingOptions('adam', 'MaxEpochs', C.GRU_EPOCHS, 'MiniBatchSize', 32, 'InitialLearnRate', 3e-3, ...
    'GradientThreshold', 1, 'Shuffle', 'every-epoch', 'SequenceLength', 'longest', 'Verbose', false, 'Plots', 'none', ...
    'ExecutionEnvironment', env);
net = trainNetwork(Xc, Yc, layers, opts);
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

function A = trans_matrix(seqs, codes, pseudo)
K = numel(codes); T = zeros(K);
for i = 1:numel(seqs)
    y = seqs{i}(:); a = y(1:end-1); b = y(2:end); ok = isfinite(a) & isfinite(b);
    [~, ia] = ismember(a(ok), codes); [~, ib] = ismember(b(ok), codes);
    T = T + accumarray([ia ib], 1, [K K]);
end
A = (T + pseudo) ./ sum(T + pseudo, 2);
end

function [eW, phase, stEp] = epoch_grid(Sk, C)
% eW: epoch containing each 2-s update; phase: seconds elapsed in it (2..30);
% stEp: expert-scored stage per epoch (NaN = invalid)
eW = ceil(Sk.TEnd / C.EPOCH_SEC);
phase = Sk.TEnd - (eW - 1) * C.EPOCH_SEC;
stEp = Sk.Lab(C.EP_BLOCKS:C.EP_BLOCKS:end);
end

%% ---- verbatim from S09 ----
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

