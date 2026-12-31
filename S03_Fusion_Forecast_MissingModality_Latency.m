%% S03_Fusion_Forecast_MissingModality_Latency.m
% Modality fusion, online decoding and forecasting, LOSO.
%   Every non-empty combination of {Scalp, MesialTemporal, Thalamus} available
%   in a subject is decoded every 2 s by:
%     ForwardHMM  online forward filter on the fused posterior (2-s transitions)
%     GRU         unidirectional GRU (32 units), inputs = three modality
%                 posteriors, availability mask, position within the epoch and
%                 elapsed time; one network per horizon k = 0, 1, 2, 4 epochs,
%                 trained with modality dropout so one network serves every
%                 combination of available modalities
%     Markov      alpha_t * A30^k (k >= 1)      Persistence  alpha_t (k >= 1)
%   GRUs of a fold are trained on the training subjects' out-of-fold
%   posteriors only. Also scores transition-detection latency (posterior of the
%   new stage >= 0.5 for 3 updates within -60 to +90 s of a scored transition).
% INPUT : S02 posteriors
% OUTPUT: <OUT_DIR>/Fusion_Forecast_LOSO/Fold_Sub<ID>.mat (metric rows, traces,
%         trained GRUs; keep private), Tables/Window_Metrics.csv,
%         Tables/Latency_Summary.csv, Latencies_and_Traces.mat
% =========================================================================
clear; clc; close all;
CFG = config_study();               % local folders: config_local.m

%% ============================ CONFIGURATION ============================
C.OUT_DIR   = CFG.OUT_DIR;
C.POST_DIR  = fullfile(C.OUT_DIR, 'Causal_Posteriors_LOSO');
C.FC_DIR    = fullfile(C.OUT_DIR, 'Fusion_Forecast_LOSO');
C.TAB_DIR   = fullfile(C.OUT_DIR, 'Tables');
C.STAGE_CODES = [0 1 2 3 4]; C.STAGE_NAMES = {'W','N1','N2','N3','REM'}; C.N_STAGES = 5;
C.EPOCH_SEC = 30; C.BLOCK_SEC = 2; C.EP_BLOCKS = 15;
C.HORIZONS_EPOCHS = [0 1 2 4];
C.PHASE_BINS_SEC  = [0 10 20 30];
C.MODS = {'Scalp','MesialTemporal','Thalamus'};
C.AGGREGATION = 'ConfW';           % contact aggregation used for fusion / GRU ('Mean' or 'ConfW')
C.GRU_HIDDEN = 32; C.GRU_EPOCHS = 12; C.GRU_CHUNK_MIN = 30; C.GRU_DROPOUT_COPIES = 2;
C.DETECT_THR = 0.5; C.DETECT_CONSEC = 3; C.DETECT_SEARCH_SEC = [-60 90];
C.HMM_PSEUDO = 1; C.RNG_SEED = 7;
USE_PARFOR = true;
FORCE_REBUILD = false;

for d = {C.FC_DIR, C.TAB_DIR}, if ~exist(d{1}, 'dir'), mkdir(d{1}); end, end
hasPCT = USE_PARFOR && ~isempty(ver('parallel')) && license('test', 'Distrib_Computing_Toolbox');
if hasPCT && isempty(gcp('nocreate')), parpool('local'); end
MODS = C.MODS; H = C.HORIZONS_EPOCHS;
COMBOS = {};
for k = 1:numel(MODS)
    cc = nchoosek(1:numel(MODS), k);
    for r = 1:size(cc, 1), COMBOS{end+1} = MODS(cc(r, :)); end %#ok<SAGROW>
end
CHUNK_N = round(C.GRU_CHUNK_MIN * 60 / C.BLOCK_SEC);
NIN = 3*C.N_STAGES + 3 + 2;

files = dir(fullfile(C.POST_DIR, 'CausalPost_Sub*.mat'));
assert(~isempty(files), 'Run S02 first.');
fld = ifelse(strcmp(C.AGGREGATION, 'ConfW'), 'UnitPostW', 'UnitPost');
VARS = {'UnitNames','UnitClass',fld,'Lab','EvalW','TEnd','Prior','A2','Subject','DateTag','SessionType'};
S = arrayfun(@(f) load(fullfile(f.folder, f.name), VARS{:}), files);          % only what is used (~half the RAM)
if strcmp(fld, 'UnitPostW'), [S.UnitPost] = S.UnitPostW; S = rmfield(S, 'UnitPostW'); end
subjects = unique({S.Subject}, 'stable');
rsG = RandStream('mt19937ar', 'Seed', C.RNG_SEED);
fEval = @evaluate_session;
fprintf('%d sessions, %d subjects, aggregation %s, %s.\n', numel(S), numel(subjects), C.AGGREGATION, ifelse(hasPCT, 'parallel evaluation', 'serial'));

%% ============================ LOSO FOLDS ============================
tAll = tic; nDoneF = 0;
todoF = find(arrayfun(@(i) FORCE_REBUILD || ~isfile(fullfile(C.FC_DIR, sprintf('Fold_Sub%s.mat', subjects{i}))), 1:numel(subjects)));
for i = todoF
    tF = tic; fprintf('=== Forecast fold: test Sub%s ===\n', subjects{i});
    te = find(strcmp({S.Subject}, subjects{i})); tr = find(~strcmp({S.Subject}, subjects{i}));
    A30 = trans_matrix(arrayfun(@(k) S(k).Lab(C.EP_BLOCKS:C.EP_BLOCKS:end), tr, 'UniformOutput', false), C.STAGE_CODES, C.HMM_PSEUDO);
    Ak  = arrayfun(@(k) A30^k, H, 'UniformOutput', false);
    % ---------- GRU training set (chunks x modality-dropout copies) ----------
    Xc = {}; Yc = cell(numel(H), 1); yAll = [];
    for k = tr
        [Xf, avail] = gru_inputs(S(k), MODS, C);
        [eW, ~, stEp] = epoch_grid(S(k), C);
        if ~any(avail) || all(isnan(stEp)), continue; end
        stF = fillmissing(fillmissing(stEp, 'previous'), 'next');
        T = numel(eW); nE = numel(stEp);
        for a = 1:CHUNK_N:(T - CHUNK_N + 1)
            idx = a:(a + CHUNK_N - 1);
            masks = avail;
            for cpy = 1:C.GRU_DROPOUT_COPIES, masks = [masks; random_subset(avail, rsG)]; end %#ok<AGROW>
            masks = unique(masks, 'rows', 'stable');
            for mm = 1:size(masks, 1)
                Xc{end+1, 1} = apply_mask(Xf(:, idx), masks(mm, :), C); %#ok<SAGROW>
                for h = 1:numel(H), Yc{h}{end+1, 1} = categorical(stF(min(eW(idx) + H(h), nE))', C.STAGE_CODES); end
            end
            yAll = [yAll; stF(eW(idx))]; %#ok<AGROW>
        end
    end
    freq = arrayfun(@(c) sum(yAll == c), C.STAGE_CODES); freq = max(freq, 1) / sum(freq);
    w = 1 ./ sqrt(freq); w = w / mean(w);
    NETS = cell(numel(H), 1);
    for h = 1:numel(H)
        layers = [sequenceInputLayer(NIN, 'Normalization', 'none')
                  gruLayer(C.GRU_HIDDEN, 'OutputMode', 'sequence')
                  dropoutLayer(0.2)
                  fullyConnectedLayer(C.N_STAGES)
                  softmaxLayer
                  classificationLayer('Classes', categorical(C.STAGE_CODES), 'ClassWeights', w)];
        opts = trainingOptions('adam', 'MaxEpochs', C.GRU_EPOCHS, 'MiniBatchSize', 32, 'InitialLearnRate', 3e-3, ...
            'GradientThreshold', 1, 'Shuffle', 'every-epoch', 'SequenceLength', 'longest', 'Verbose', false, 'Plots', 'none');
        tN = tic; NETS{h} = trainNetwork(Xc, Yc{h}, layers, opts);
        fprintf('  GRU k=+%d trained (%d sequences, %.1f min)\n', H(h), numel(Xc), toc(tN)/60);
    end
    clear Xc Yc
    % ---------- evaluation of the test sessions (parallel) ----------
    OUT = cell(numel(te), 1); St = S(te);
    if hasPCT && numel(te) > 1
        q = parallel.pool.DataQueue; afterEach(q, @(m) fprintf('%s', m));
        parfor r = 1:numel(te)
            t0 = tic; OUT{r} = fEval(St(r), NETS, Ak, COMBOS, MODS, H, C);
            send(q, sprintf('  evaluated Sub%s %s (%.1f min)\n', St(r).Subject, St(r).DateTag, toc(t0)/60));
        end
    else
        for r = 1:numel(te), OUT{r} = evaluate_session(St(r), NETS, Ak, COMBOS, MODS, H, C); end
    end
    OUT = [OUT{:}];
    ROWS = vertcat(OUT.ROWS); LAT = vertcat(OUT.LAT); TRACE = [OUT.TRACE];
    save(fullfile(C.FC_DIR, sprintf('Fold_Sub%s.mat', subjects{i})), 'ROWS', 'LAT', 'TRACE', 'NETS', '-v7.3', '-nocompression');
    nDoneF = nDoneF + 1;
    fprintf('  fold saved (%.1f min) | folds %d/%d | ETA %.1f h\n', toc(tF)/60, nDoneF, numel(todoF), toc(tAll)/nDoneF*(numel(todoF)-nDoneF)/3600);
end

%% ============================ ASSEMBLY ============================
ff = dir(fullfile(C.FC_DIR, 'Fold_Sub*.mat'));
R = cell(numel(ff), 1); Lt = cell(numel(ff), 1); Tr = cell(numel(ff), 1);
for f = 1:numel(ff)
    L = load(fullfile(ff(f).folder, ff(f).name), 'ROWS', 'LAT', 'TRACE'); R{f} = L.ROWS; Lt{f} = L.LAT; Tr{f} = L.TRACE;
end
WM = vertcat(R{:}); LATALL = vertcat(Lt{:}); TRACES = [Tr{:}];
writetable(WM, fullfile(C.TAB_DIR, 'Window_Metrics.csv'));
LS = groupsummary(LATALL, {'Subject','DateTag','SessionType','Unit','Method','TransType'}, {'mean','median'}, {'Detected','LatencyDetectedSec'});
LS = renamevars(LS, {'GroupCount','mean_Detected','median_LatencyDetectedSec'}, {'nTransitions','DetectionRate','MedianLatencySec'});
LS = removevars(LS, intersect(LS.Properties.VariableNames, {'median_Detected','mean_LatencyDetectedSec'}));
writetable(LS, fullfile(C.TAB_DIR, 'Latency_Summary.csv'));
save(fullfile(C.OUT_DIR, 'Latencies_and_Traces.mat'), 'LATALL', 'TRACES', '-v7.3', '-nocompression');
fprintf('Forecasting complete: %d metric rows, %d transition detections.\n', height(WM), height(LATALL));

%% ============================ LOCAL FUNCTIONS ============================
function out = ifelse(c, a, b)
if c, out = a; else, out = b; end
end

function O = evaluate_session(Ss, NETS, Ak, COMBOS, MODS, H, C)
ROWS = {}; LAT = {}; TRACE = {};
[eW, phase, stEp] = epoch_grid(Ss, C);
cur = nan(numel(eW), 1); okE = eW <= numel(stEp); cur(okE) = stEp(eW(okE));
[Xf, avail] = gru_inputs(Ss, MODS, C);
meta = {Ss.Subject, Ss.DateTag, Ss.SessionType};
T = numel(Ss.Lab);
for cb = 1:numel(COMBOS)
    msk = ismember(MODS, COMBOS{cb});
    if any(msk & ~avail), continue; end
    cname = strjoin(COMBOS{cb}, '+'); ccls = ifelse(sum(msk) == 1, "SingleModality", "Fusion");
    E = ones(T, C.N_STAGES);
    for m = find(msk), E = E .* double(Ss.UnitPost(:, :, strcmp(Ss.UnitNames, MODS{m}))); end
    E = E .^ (1 / sum(msk));
    alpha = hmm_forward(E, Ss.A2, Ss.Prior);
    Xm = apply_mask(Xf, msk, C);
    Pg = cell(numel(H), 1);
    for h = 1:numel(H), Pg{h} = gru_predict(NETS{h}, Xm, C); end
    for h = 1:numel(H)
        [tgt, ok] = target(stEp, eW, cur, Ss.EvalW, H(h));
        if H(h) == 0
            ROWS{end+1} = score_row(meta, cname, ccls, sum(msk), "ForwardHMM", 0, alpha, alpha, alpha, tgt, cur, ok, phase, C); %#ok<AGROW>
            ROWS{end+1} = score_row(meta, cname, ccls, sum(msk), "GRU", 0, Pg{1}, Pg{1}, Pg{1}, tgt, cur, ok, phase, C);       %#ok<AGROW>
        else
            Pm = alpha * Ak{h};
            ROWS{end+1} = score_row(meta, cname, ccls, sum(msk), "Markov", H(h), Pm, alpha, Pm, tgt, cur, ok, phase, C);          %#ok<AGROW>
            ROWS{end+1} = score_row(meta, cname, ccls, sum(msk), "Persistence", H(h), alpha, alpha, alpha, tgt, cur, ok, phase, C); %#ok<AGROW>
            ROWS{end+1} = score_row(meta, cname, ccls, sum(msk), "GRU", H(h), Pg{h}, Pg{1}, Pg{h}, tgt, cur, ok, phase, C);       %#ok<AGROW>
        end
    end
    LAT{end+1} = latencies(alpha, stEp, Ss.TEnd, meta, cname, "ForwardHMM", C); %#ok<AGROW>
    LAT{end+1} = latencies(Pg{1}, stEp, Ss.TEnd, meta, cname, "GRU", C);        %#ok<AGROW>
    if all(msk == avail)
        h1 = find(H == 1, 1);
        TRACE{end+1} = struct('Subject', Ss.Subject, 'DateTag', Ss.DateTag, 'SessionType', Ss.SessionType, 'Combo', cname, ...
            'TEnd', Ss.TEnd, 'Lab', Ss.Lab, 'AlphaHMM', single(alpha), 'PostGRU0', single(Pg{1}), ...
            'PostGRUNext', single(Pg{h1}), 'TransScoreNext', single(1 - sum(Pg{1} .* Pg{h1}, 2))); %#ok<AGROW>
    end
end
for u = 1:numel(Ss.UnitNames)                      % structure-level nowcast
    un = Ss.UnitNames{u};
    if any(strcmp(un, MODS)), continue; end
    alpha = hmm_forward(double(Ss.UnitPost(:, :, u)), Ss.A2, Ss.Prior);
    [tgt, ok] = target(stEp, eW, cur, Ss.EvalW, 0);
    ROWS{end+1} = score_row(meta, un, Ss.UnitClass(u), NaN, "ForwardHMM", 0, alpha, alpha, alpha, tgt, cur, ok, phase, C); %#ok<AGROW>
    LAT{end+1}  = latencies(alpha, stEp, Ss.TEnd, meta, un, "ForwardHMM", C); %#ok<AGROW>
end
O.ROWS = vertcat(ROWS{:}); O.LAT = vertcat(LAT{:}); O.TRACE = [TRACE{:}];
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

function alpha = hmm_forward(E, A, p0)
[T, K] = size(E); E(~all(isfinite(E), 2), :) = 1;
alpha = zeros(T, K); a = p0(:)' .* E(1, :); a = a / sum(a); alpha(1, :) = a;
for t = 2:T
    a = (a * A) .* E(t, :); s = sum(a);
    if s <= 0, a = ones(1, K) / K; else, a = a / s; end
    alpha(t, :) = a;
end
end

function M = metrics(yTrue, yPred, codes, P)
K = numel(codes);
ok = isfinite(yTrue(:)) & isfinite(yPred(:)) & all(isfinite(P), 2);
[~, iT] = ismember(yTrue(ok), codes); [~, iP] = ismember(yPred(ok), codes); P = P(ok, :);
keep = iT > 0 & iP > 0; iT = iT(keep); iP = iP(keep); P = P(keep, :);
CM = accumarray([iT iP], 1, [K K]); N = sum(CM(:));
M.N = N; M.CM = CM; M.Acc = NaN; M.Kappa = NaN; M.MacroF1 = NaN;
M.DetNames = {'W','N1','N2','N3','REM','NREM'};
sets = {1, 2, 3, 4, 5, [3 4]}; nD = numel(sets); z = nan(1, nD);
M.DetSens = z; M.DetPrec = z; M.DetF1 = z; M.DetSpec = z; M.DetAUC = z;
if N == 0, return; end
po = trace(CM) / N; pe = sum(sum(CM, 2) .* sum(CM, 1)') / N^2;
M.Acc = po; M.Kappa = (po - pe) / max(1 - pe, eps);
present = false(1, nD);
for d = 1:nD
    S = sets{d};
    tp = sum(sum(CM(S, S))); fn = sum(sum(CM(S, :))) - tp; fp = sum(sum(CM(:, S))) - tp; tn = N - tp - fn - fp;
    present(d) = tp + fn > 0;
    M.DetSens(d) = tp / (tp + fn); M.DetPrec(d) = tp / (tp + fp);
    M.DetF1(d) = 2*tp / (2*tp + fp + fn); M.DetSpec(d) = tn / (tn + fp);
    M.DetAUC(d) = auroc(sum(P(:, S), 2), ismember(iT, S));
end
M.MacroF1 = mean(M.DetF1(present(1:K)));
end

function T = det_columns(M)
T = table(); dk = {'Sens','Prec','F1','Spec','AUC'};
for d = 1:numel(M.DetNames)
    for j = 1:numel(dk), T.(['Det' M.DetNames{d} '_' dk{j}]) = M.(['Det' dk{j}])(d); end
end
end

function a = auroc(s, l)
ok = isfinite(s(:)) & isfinite(double(l(:))); s = s(ok); l = logical(l(ok));
n1 = sum(l); n0 = sum(~l);
if n1 == 0 || n0 == 0, a = NaN; return; end
r = tiedrank(s); a = (sum(r(l)) - n1*(n1+1)/2) / (n1*n0);
end

function [X, avail] = gru_inputs(Sk, MODS, C)
T = numel(Sk.Lab); K = C.N_STAGES;
X = zeros(3*K + 5, T); avail = false(1, 3);
for m = 1:3
    k = find(strcmp(Sk.UnitNames, MODS{m}), 1);
    r = (m-1)*K + (1:K);
    if isempty(k), X(r, :) = 1/K;
    else, avail(m) = true; X(r, :) = double(Sk.UnitPost(:, :, k))'; end
end
X(3*K + (1:3), :) = repmat(double(avail'), 1, T);
[~, phase] = epoch_grid(Sk, C);
X(3*K + 4, :) = phase' / C.EPOCH_SEC;          % elapsed fraction of the current epoch
X(3*K + 5, :) = Sk.TEnd' / 36000;              % elapsed recording time (10 h units)
end

function [eW, phase, stEp] = epoch_grid(Sk, C)
% eW: epoch containing each 2-s update; phase: seconds elapsed in it (2..30);
% stEp: expert-scored stage per epoch (NaN = invalid)
eW = ceil(Sk.TEnd / C.EPOCH_SEC);
phase = Sk.TEnd - (eW - 1) * C.EPOCH_SEC;
stEp = Sk.Lab(C.EP_BLOCKS:C.EP_BLOCKS:end);
end

function X = apply_mask(X, keep, C)
K = C.N_STAGES;
for m = 1:3
    if ~keep(m), X((m-1)*K + (1:K), :) = 1/K; X(3*K + m, :) = 0; end
end
end

function m = random_subset(avail, rs)
m = avail & (rand(rs, 1, 3) < 0.5);
if ~any(m)
    a = find(avail); m = false(1, 3); m(a(randi(rs, numel(a)))) = true;
end
end

function P = gru_predict(net, X, C)
Y = predict(net, {X});
P = Y{1};
if size(P, 1) ~= C.N_STAGES, P = P'; end
P = double(P');                               % T x K
end

function [tgt, ok] = target(stEp, eW, cur, evalW, k)
tgt = nan(numel(eW), 1);
j = eW + k; inR = j <= numel(stEp);
tgt(inR) = stEp(j(inR));
ok = evalW & isfinite(tgt) & isfinite(cur);
end

function R = score_row(meta, unit, ucls, nMod, method, k, Pdec, Pnow, Pfut, tgt, cur, ok, phase, C)
[~, ip] = max(Pdec, [], 2);
pred = C.STAGE_CODES(ip)';
sc = 1 - sum(Pnow .* Pfut, 2);
if strcmp(method, "Persistence"), sc = 1 - sum(Pnow.^2, 2); end
pb = C.PHASE_BINS_SEC;
bins = ["All", compose("%d-%ds", pb(1:end-1)', pb(2:end)')'];
R = cell(numel(bins), 1);
for b = 1:numel(bins)
    if b == 1, m = ok; else, m = ok & phase > pb(b-1) & phase <= pb(b); end
    M = metrics(tgt(m), pred(m), C.STAGE_CODES, Pdec(m, :));
    auc = NaN; if k > 0, auc = auroc(sc(m), tgt(m) ~= cur(m)); end
    k30 = NaN;
    if k == 0 && b == 1
        e = ok & phase >= C.EPOCH_SEC;
        M30 = metrics(tgt(e), pred(e), C.STAGE_CODES, Pdec(e, :)); k30 = M30.Kappa;
    end
    R{b} = table(string(meta{1}), string(meta{2}), string(meta{3}), string(unit), string(ucls), nMod, ...
        string(method), k, bins(b), M.N, M.Acc, M.Kappa, M.MacroF1, auc, k30, mean(tgt(m) ~= cur(m)), ...
        'VariableNames', {'Subject','DateTag','SessionType','Combo','ComboClass','nModalities','Method', ...
                          'HorizonEpochs','PhaseBin','N','Acc','Kappa','MacroF1','AUROC_Transition','Kappa30s','TransitionRate'});
    R{b} = [R{b}, det_columns(M)];
end
R = vertcat(R{:});
end

function L = latencies(post, stEp, tEnd, meta, unit, method, C)
e = find(isfinite(stEp(1:end-1)) & isfinite(stEp(2:end)) & stEp(1:end-1) ~= stEp(2:end));
n = numel(e);
lat = nan(n, 1); det = false(n, 1); ty = strings(n, 1);
tau = e * C.EPOCH_SEC;
for i = 1:n
    a0 = stEp(e(i)); b0 = stEp(e(i)+1);
    ty(i) = trans_type(a0, b0);
    w = find(tEnd >= tau(i) + C.DETECT_SEARCH_SEC(1) & tEnd <= tau(i) + C.DETECT_SEARCH_SEC(2));
    if numel(w) < C.DETECT_CONSEC, continue; end
    above = post(w, C.STAGE_CODES == b0) >= C.DETECT_THR;
    r = conv(double(above), ones(C.DETECT_CONSEC, 1), 'valid');
    j = find(r == C.DETECT_CONSEC, 1);
    if ~isempty(j), det(i) = true; lat(i) = tEnd(w(j)) - tau(i); end
end
L = table(repmat(string(meta{1}), n, 1), repmat(string(meta{2}), n, 1), repmat(string(meta{3}), n, 1), ...
    repmat(string(unit), n, 1), repmat(string(method), n, 1), ty, stEp(e), stEp(e+1), tau, double(det), lat, ...
    'VariableNames', {'Subject','DateTag','SessionType','Unit','Method','TransType','FromStage','ToStage', ...
                      'TauSec','Detected','LatencyDetectedSec'});
end

function t = trans_type(a, b)
if b == 0, t = "Sleep->Wake";
elseif a == 0, t = "Wake->Sleep";
elseif b == 4, t = "NREM->REM";
elseif a == 4, t = "REM->NREM";
elseif a == 1 && b == 2, t = "N1->N2";
elseif a == 2 && b == 3, t = "N2->N3";
elseif a == 3 && b == 2, t = "N3->N2";
else, t = "OtherNREM";
end
end