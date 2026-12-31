%% S06_Sensitivity_Window_Personalization_Latency.m
% Sensitivity analyses that retrain the channel models, and the latency budget.
%   A) Window length: look-back windows of 4-30 s, everything else fixed.
%   B) Previous-night personalization: forests trained on the subject's first
%      recording ('Personal') or on half the LOSO rows plus that recording
%      ('Hybrid'), evaluated on the remaining recordings against LOSO.
%   C) Latency: analytic delays (filter group delay, window centroid, update
%      interval, ordinal-pattern closure, 3-update rule), measured compute time
%      per 2-s update in a streaming implementation (single thread), and a check
%      that streamed features equal the S01 batch features.
% INPUT : Index and bipolar signal files (features are recomputed for every
%         window length)
% OUTPUT: <OUT_DIR>/WindowLength_Sweep/ (features, posteriors, models; keep private)
%         Tables/Sensitivity_*.csv, Latency_Budget.csv,
%         Latency_Compute_Components.csv, Streaming_Equivalence.csv;
%         Figures/Sensitivity/FigW1..W4
% =========================================================================
clear; clc; close all;
CFG = config_study();               % local folders: config_local.m

%% ============================ CONFIGURATION ============================
C.PREP_DIR  = CFG.PREP_DIR;
C.IDX_DIR   = fullfile(C.PREP_DIR, 'Index');
C.SIG_DIR   = fullfile(C.PREP_DIR, 'Bipolar_256Hz');
C.OUT_DIR   = CFG.OUT_DIR;
C.SW_DIR    = fullfile(C.OUT_DIR, 'WindowLength_Sweep');
C.TAB_DIR   = fullfile(C.OUT_DIR, 'Tables');
C.FIG_DIR   = fullfile(C.OUT_DIR, 'Figures', 'Sensitivity');
C.FUNC_DIR  = CFG.FUNC_DIR;
C.WIN_LIST_SEC = [4 6 10 16 20 30];          % look-back windows (multiples of 2 s)
C.REF_WIN_SEC  = 10;                         % pre-specified primary window
C.KNEE_TOL     = 0.01;
% ---- features (identical to Script 1) ----
C.FS = 256; C.EPOCH_SEC = 30; C.BLOCK_N = 512; C.BLOCK_SEC = 2; C.EP_BLOCKS = 15;
C.HP_HZ = 0.3; C.NOTCH_HZ = [58 62];
C.BANDS = [0.5 2; 2 4; 4 8; 8 12; 12 16; 16 30; 30 58; 62 118];
C.BAND_NAMES = {'SO','Delta','Theta','Alpha','Sigma','Beta','Gamma','HGamma'};
C.BAND_FILT_ORDER = 3; C.PSD_FMAX = 118; C.APER_FIT_HZ = [2 40]; C.SLOPE_HI_HZ = [30 45];
C.HFD_KMAX = 8; C.LZC_STRIDE = 1; C.SEG_BLOCKS = 1800; C.WARMUP_SEC = 60;
% ---- channel models (identical to Script 2) ----
C.STAGE_CODES = [0 1 2 3 4]; C.STAGE_NAMES = {'W','N1','N2','N3','REM'}; C.N_STAGES = 5;
C.TAU_MIN = 60; C.CALIB_MIN = 10;
C.RF_TREES = 100; C.RF_MIN_LEAF = 5; C.MAX_TRAIN_ROWS = 120000; C.POOL_PER_CLASS = 4000;
C.RNG_SEED = 7; C.HMM_PSEUDO = 1;
C.SCALP_REGIONS = {'Scalp_FrontoPolar','Scalp_Central','Scalp_Temporal','Scalp_Posterior'};
C.IND_SYSTEMS   = {'MesialTemporal','TemporalNeocortex','Thalamus','WhiteMatter'};
C.GROUPS = {'Scalp','iEEG'};
% ---- fusion / GRU (identical to Script 3) ----
C.MODS = {'Scalp','MesialTemporal','Thalamus'};
C.SWEEP_HORIZONS = [0 1];                    % [0 1 2 4] for the full forecast grid (4x GRU time)
C.GRU_HIDDEN = 32; C.GRU_EPOCHS = 12; C.GRU_CHUNK_MIN = 30; C.GRU_DROPOUT_COPIES = 2;
C.DETECT_THR = 0.5; C.DETECT_CONSEC = 3; C.DETECT_SEARCH_SEC = [-60 90];
% ---- evaluation (identical to Script 5) ----
C.TARGET = [2 3]; C.THRESHOLDS = 0.5; C.ECE_BINS = 10;
C.GATE_THR_ON = 0.5; C.GATE_THR_OFF = 0.5; C.GATE_CONSEC = 3;
C.ENTRY_SEARCH_SEC = [-60 300]; C.EXIT_SEARCH_SEC = [-60 120]; C.MIN_BOUT_EPOCHS = 2;
C.EVAL_STRUCTURES = false; C.THR_FOR_STRUCTURES = false; C.NOHISTORY_FOR_STRUCTURES = false;
% ---- personalization (B) and latency (C) ----
C.PERS_ARMS = {'Personal','Hybrid'};
C.BENCH_UPDATES = 900;                       % streamed updates (30 min; must stay inside the first 1-h segment)
C.BENCH_SINGLE_THREAD = true;                % device-like timing
C.N_BOOT = 2000; C.FONT = 'Times New Roman'; C.DPI = 300; C.SAVE_PNG = true;
USE_PARFOR = true; N_WORKERS = 0; GB_PER_WORKER = 1.5; BATCH_MULT = 3;
FORCE_REBUILD = false;
FULL = "Scalp+MesialTemporal+Thalamus";

assert(all(mod(C.WIN_LIST_SEC, C.BLOCK_SEC) == 0), 'Window lengths must be multiples of %d s.', C.BLOCK_SEC);
assert(ismember(C.REF_WIN_SEC, C.WIN_LIST_SEC), 'REF_WIN_SEC must be in WIN_LIST_SEC.');
if isfolder(C.FUNC_DIR), addpath(C.FUNC_DIR); end
for d = {C.SW_DIR, C.TAB_DIR, C.FIG_DIR}, if ~exist(d{1}, 'dir'), mkdir(d{1}); end, end
LW = C.WIN_LIST_SEC; NB = LW / C.BLOCK_SEC; nbMax = max(NB);
wdir = @(L, sub) fullfile(C.SW_DIR, sprintf('W%02ds', L), sub);
for L = LW, for sd = {'Features','Posteriors','Personalized','Folds'}, if ~exist(wdir(L, sd{1}), 'dir'), mkdir(wdir(L, sd{1})); end, end, end
hasPCT = USE_PARFOR && ~isempty(ver('parallel')) && license('test', 'Distrib_Computing_Toolbox');
if hasPCT
    nW = N_WORKERS;
    if nW == 0
        nW = feature('numcores');
        if ispc, [~, sysm] = memory; nW = max(1, min(nW, floor(sysm.PhysicalMemory.Available / 2^30 / GB_PER_WORKER))); end
    end
    clus = parcluster('local'); nW = min(nW, clus.NumWorkers);
    pl = gcp('nocreate'); if isempty(pl) || pl.NumWorkers ~= nW, delete(pl); parpool(clus, nW); end
end
C.RF_OPTS = statset('UseParallel', hasPCT);
nWk = 1; if hasPCT, nWk = gcp('nocreate').NumWorkers; end
set(groot, 'defaultAxesFontName', C.FONT, 'defaultTextFontName', C.FONT, 'defaultLegendFontName', C.FONT);
rs = RandStream('mt19937ar', 'Seed', C.RNG_SEED);
useMex = exist('lz76_mex', 'file') == 3; useMexMom = exist('moments_mex', 'file') == 3;

%% ---------------- filters (identical to Script 1) ----------------
F = struct();
[z,p,k] = butter(2, C.HP_HZ/(C.FS/2), 'high');      F.sosHP = zp2sos(z,p,k);
[z,p,k] = butter(2, C.NOTCH_HZ/(C.FS/2), 'stop');   F.sosBS = zp2sos(z,p,k);
F.sosBand = cell(size(C.BANDS,1), 1);
for b = 1:size(C.BANDS,1)
    [z,p,k] = butter(C.BAND_FILT_ORDER, C.BANDS(b,:)/(C.FS/2), 'bandpass'); F.sosBand{b} = zp2sos(z,p,k);
end
F.hann  = hann(C.BLOCK_N, 'periodic');
fAll    = (0:C.BLOCK_N-1)' * C.FS / C.BLOCK_N;
F.psdBins = find(fAll >= 0.5 & fAll <= C.PSD_FMAX);
F.psdF    = fAll(F.psdBins);
F.keep    = ~(F.psdF >= C.NOTCH_HZ(1) & F.psdF <= C.NOTCH_HZ(2));
F.useMex = useMex; F.useMexMom = useMexMom;
FeatNames = feature_names(C);

%% ============================ SESSIONS ============================
idxFiles = dir(fullfile(C.IDX_DIR, 'Index_Sub*.mat'));
assert(~isempty(idxFiles), 'No Index files in %s', C.IDX_DIR);
nSes = numel(idxFiles);
SES = struct('Subject', cell(nSes, 1));
for k = 1:nSes
    I = load(fullfile(C.IDX_DIR, idxFiles(k).name), 'Session');
    SES(k).Subject = I.Session.Subject; SES(k).DateTag = I.Session.DateTag;
    SES(k).IdxFile = fullfile(C.IDX_DIR, idxFiles(k).name);
    SES(k).SigFile = fullfile(C.SIG_DIR, sprintf('Bipolar256_Sub%s_%s.mat', I.Session.Subject, I.Session.DateTag));
end
subjects = unique({SES.Subject}, 'stable');
for k = 1:nSes
    try, SES(k).SortKey = sort_key(SES(k).DateTag); catch, SES(k).SortKey = k; end
end
CALIB = strings(numel(subjects), 1);                         % first session = calibration night
for i = 1:numel(subjects)
    ks = find(strcmp({SES.Subject}, subjects{i}));
    if numel(ks) >= 2, [~, o] = min([SES(ks).SortKey]); CALIB(i) = string(SES(ks(o)).DateTag); end
end
benchK = 1;                                                  % benchmark session: first with scalp AND thalamus
for k = 1:nSes
    I = load(SES(k).IdxFile, 'Channels');
    if any(I.Channels.Modality == "Scalp") && any(I.Channels.System == "Thalamus"), benchK = k; break; end
end
REFJ = find(LW == C.REF_WIN_SEC);
featF = @(L, k) fullfile(wdir(L, 'Features'), sprintf('WinFeat_Sub%s_%s.mat', SES(k).Subject, SES(k).DateTag));
postF = @(L, k) fullfile(wdir(L, 'Posteriors'), sprintf('SweepPost_Sub%s_%s.mat', SES(k).Subject, SES(k).DateTag));
persF = @(arm, k) fullfile(wdir(C.REF_WIN_SEC, 'Personalized'), sprintf('PersPost_%s_Sub%s_%s.mat', arm, SES(k).Subject, SES(k).DateTag));
benchMdlF = fullfile(wdir(C.REF_WIN_SEC, 'Posteriors'), 'Benchmark_Models.mat');

%% ============================ 1) FEATURES FOR EVERY L (one filter pass) ============================
fProc = @process_channel_multi; tAll = tic;
for k = 1:nSes
    fprintf('[features %d/%d] Sub%s %s ', k, nSes, SES(k).Subject, SES(k).DateTag);
    isDone = arrayfun(@(L) isfile(featF(L, k)) && ismember('Done', who('-file', featF(L, k))), LW);
    if all(isDone) && ~FORCE_REBUILD, fprintf('[SKIP]\n'); continue; end
    I = load(SES(k).IdxFile, 'Session', 'Channels'); CH = I.Channels; S0 = I.Session;
    sel = CH.Modality == "Scalp" | (CH.Modality == "iEEG" & ismember(CH.System, ["MesialTemporal","Thalamus"]));
    CHs = CH(sel, :); nBlk = S0.nEpochs * C.EPOCH_SEC / C.BLOCK_SEC;
    done = true(height(CHs), 1); mo = cell(numel(LW), 1);
    for j = 1:numel(LW)
        if FORCE_REBUILD && isfile(featF(LW(j), k)), delete(featF(LW(j), k)); end
        if isfile(featF(LW(j), k)), done = done & ismember(cellstr(CHs.VarName), who('-file', featF(LW(j), k)));
        else, done(:) = false; end
        mo{j} = matfile(featF(LW(j), k), 'Writable', true);
    end
    todo = find(~done); BATCH = BATCH_MULT * nWk; tS = tic;
    fprintf('| %d channels (%d to do)\n', height(CHs), numel(todo));
    for b0 = 1:BATCH:numel(todo)
        idx = todo(b0:min(b0 + BATCH - 1, numel(todo)));
        vn = cellstr(CHs.VarName(idx)); nB = numel(idx); Wn = cell(nB, 1); sigFile = SES(k).SigFile;
        if hasPCT
            parfor r = 1:nB, Sx = load(sigFile, vn{r}); Wn{r} = fProc(Sx.(vn{r}), C, F, nBlk, NB); end
        else
            for r = 1:nB, Sx = load(sigFile, vn{r}); Wn{r} = process_channel_multi(Sx.(vn{r}), C, F, nBlk, NB); end
        end
        for r = 1:nB, for j = 1:numel(LW), m = mo{j}; m.(vn{r}) = Wn{r}{j}; end, end
        fprintf('  %d/%d channels | ETA session %s\n', b0 + nB - 1, numel(todo), fmt_dur(toc(tS) / (b0 + nB - 1) * (numel(todo) - b0 - nB + 1)));
    end
    for j = 1:numel(LW)
        m = mo{j}; m.FeatNames = FeatNames; m.Channels = CHs; m.nBlk = nBlk; m.WinSec = LW(j); m.Done = true;
    end
    clear mo
end
fprintf('Features complete (%.1f h).\n', toc(tAll) / 3600);

%% ============================ 2) LOSO FORESTS PER L ============================
fPool = @pool_session;
for j = 1:numel(LW)
    L = LW(j); nb = NB(j);
    for k = 1:nSes, SES(k).FeatFile = featF(L, k); SES(k).PostFile = postF(L, k); end
    needBench = L == C.REF_WIN_SEC && ~isfile(benchMdlF);
    if all(arrayfun(@(k) isfile(SES(k).PostFile), 1:nSes)) && ~FORCE_REBUILD && ~needBench, fprintf('[L = %d s] posteriors exist\n', L); continue; end
    poolFile = fullfile(wdir(L, 'Posteriors'), 'TrainPool.mat');
    if isfile(poolFile) && ~FORCE_REBUILD, load(poolFile, 'POOL');
    else
        PO = cell(nSes, 1); tP = tic; Sx_ = SES; pq = progress_start(nSes, sprintf('[L = %d s] training pool', L), hasPCT);
        if hasPCT, parfor k = 1:nSes, PO{k} = fPool(Sx_(k), C, k, nb, nbMax); send(pq, sprintf('Sub%s %s', Sx_(k).Subject, Sx_(k).DateTag)); end
        else, for k = 1:nSes, PO{k} = pool_session(SES(k), C, k, nb, nbMax); progress_tick(sprintf('Sub%s %s', SES(k).Subject, SES(k).DateTag)); end, end
        POOL = [PO{:}]; save(poolFile, 'POOL', '-v7.3', '-nocompression');
        fprintf('[L = %d s] training pool (%.1f min)\n', L, toc(tP) / 60);
    end
    progress_start(numel(subjects), sprintf('[L = %d s] forest folds', L), false);
    for i = 1:numel(subjects)
        te = find(strcmp({SES.Subject}, subjects{i})); tr = find(~strcmp({SES.Subject}, subjects{i}));
        isBench = needBench && strcmp(subjects{i}, SES(benchK).Subject);
        if all(arrayfun(@(k) isfile(SES(k).PostFile), te)) && ~FORCE_REBUILD && ~isBench, progress_tick(['Sub' subjects{i} ' (done before)']); continue; end
        [Prior, A2] = prior_trans_pool(POOL(tr), C);
        MDL = struct(); tF = tic;
        for g = 1:numel(C.GROUPS)
            P = [POOL(tr).(C.GROUPS{g})]; X = vertcat(P.X); y = vertcat(P.y);
            if isempty(y), continue; end
            pick = balanced(y, C.STAGE_CODES, C.MAX_TRAIN_ROWS, C.RNG_SEED + i);
            MDL.(C.GROUPS{g}) = train_rf(X(pick, :), y(pick), C); clear X y P
        end
        for k = te, if FORCE_REBUILD || ~isfile(SES(k).PostFile), predict_session(SES(k), MDL, Prior, A2, C, nb, nbMax, hasPCT); end, end
        if L == C.REF_WIN_SEC && strcmp(subjects{i}, SES(benchK).Subject), save(benchMdlF, 'MDL', '-v7.3'); end
        progress_tick(sprintf('Sub%s (%.1f min)', subjects{i}, toc(tF) / 60));
    end
end

%% ============================ 3) PERSONALIZED FORESTS (reference window) ============================
L = C.REF_WIN_SEC; nb = NB(REFJ);
for k = 1:nSes, SES(k).FeatFile = featF(L, k); end
load(fullfile(wdir(L, 'Posteriors'), 'TrainPool.mat'), 'POOL');
progress_start(sum(CALIB ~= ""), 'personalized forests', false);
for i = 1:numel(subjects)
    if CALIB(i) == "", continue; end
    te = find(strcmp({SES.Subject}, subjects{i})); tr = find(~strcmp({SES.Subject}, subjects{i}));
    kc = te(strcmp({SES(te).DateTag}, CALIB(i))); ev = setdiff(te, kc);
    todo = ev(arrayfun(@(k) FORCE_REBUILD || ~all(cellfun(@(a) isfile(persF(a, k)), C.PERS_ARMS)), ev));
    if isempty(todo), progress_tick(['Sub' subjects{i} ' (done before)']); continue; end
    tF = tic; MP = struct(); MH = struct();
    for g = 1:numel(C.GROUPS)
        grp = C.GROUPS{g};
        P = [POOL(tr).(grp)]; X = vertcat(P.X); y = vertcat(P.y);
        Pc = POOL(kc).(grp); Xc = Pc.X; yc = Pc.y;
        if isempty(yc) || ~all(ismember(C.STAGE_CODES, yc)) || isempty(y)
            fprintf('  Sub%s %s: calibration night lacks a stage -> no personalization\n', subjects{i}, grp); continue
        end
        MP.(grp) = train_rf(Xc, yc, C);
        ph = balanced(y, C.STAGE_CODES, C.MAX_TRAIN_ROWS / 2, C.RNG_SEED + 100 + i);
        MH.(grp) = train_rf([X(ph, :); Xc], [y(ph); yc], C); clear X y P
    end
    [PriorP, AP] = prior_trans_pool(POOL(kc), C); [PriorH, AH] = prior_trans_pool(POOL([tr kc]), C);
    for k = todo
        Sk = SES(k);
        if ~isempty(fieldnames(MP)), Sk.PostFile = persF('Personal', k); predict_session(Sk, MP, PriorP, AP, C, nb, nbMax, hasPCT); end
        if ~isempty(fieldnames(MH)), Sk.PostFile = persF('Hybrid', k);   predict_session(Sk, MH, PriorH, AH, C, nb, nbMax, hasPCT); end
    end
    progress_tick(sprintf('Sub%s: %d session(s) (%.1f min)', subjects{i}, numel(todo), toc(tF) / 60));
end
clear POOL MP MH

%% ============================ 4) LOSO GRU + DECODERS + METRICS PER L (+ personalized arms) ============================
MODS = C.MODS; H = C.SWEEP_HORIZONS;
COMBOS = {};
for k = 1:numel(MODS)
    cc = nchoosek(1:numel(MODS), k);
    for r = 1:size(cc, 1), COMBOS{end+1} = MODS(cc(r, :)); end %#ok<SAGROW>
end
fEval = @evaluate_session_sweep; fTr = @train_gru_job;
VARS = {'UnitNames','UnitPost','Lab','EvalW','TEnd','Prior','A2','Subject','DateTag','SessionType','NightEpochs'};
nSub = numel(subjects);
for j = 1:numel(LW)
    L = LW(j); isRef = L == C.REF_WIN_SEC; tL = tic;
    netF = @(i) fullfile(wdir(L, 'Folds'), sprintf('Nets_Sub%s.mat', subjects{i}));
    metF = @(i) fullfile(wdir(L, 'Folds'), sprintf('SweepFold_Sub%s.mat', subjects{i}));
    perO = @(i) fullfile(wdir(L, 'Folds'), sprintf('PersFold_Sub%s.mat', subjects{i}));
    needE = arrayfun(@(i) FORCE_REBUILD || ~isfile(metF(i)), 1:nSub);
    hasPers = @(i) any(arrayfun(@(k) any(cellfun(@(a) isfile(persF(a, k)), C.PERS_ARMS)), find(strcmp({SES.Subject}, subjects{i}))));
    needP = arrayfun(@(i) isRef && CALIB(i) ~= "" && hasPers(i) && (FORCE_REBUILD || ~isfile(perO(i))), 1:nSub);  % no posteriors -> nothing to do
    if ~any(needE | needP), continue; end
    S = arrayfun(@(k) load(postF(L, k), VARS{:}), 1:nSes);   % 3 modality posteriors per session (small)
    % ---- (a) GRUs: every (fold x horizon) job in ONE parfor; each worker builds its own training set
    %          (fold-seeded modality-dropout masks -> identical for every horizon and execution order)
    needN = find((needE | needP) & arrayfun(@(i) FORCE_REBUILD || ~isfile(netF(i)), 1:nSub));
    if ~isempty(needN)
        [JI, JH] = ndgrid(needN, 1:numel(H)); JI = JI(:); JH = JH(:); NJ = cell(numel(JI), 1);
        lb = arrayfun(@(q) sprintf('fold Sub%s, k = %d', subjects{JI(q)}, H(JH(q))), 1:numel(JI), 'UniformOutput', false);
        pq = progress_start(numel(JI), sprintf('[L = %d s] GRU training', L), hasPCT);
        if hasPCT && numel(JI) > 1
            parfor q = 1:numel(JI), NJ{q} = fTr(S, subjects{JI(q)}, JI(q), JH(q), MODS, H, C, 'cpu'); send(pq, lb{q}); end
        else
            for q = 1:numel(JI), NJ{q} = train_gru_job(S, subjects{JI(q)}, JI(q), JH(q), MODS, H, C, 'auto'); progress_tick(lb{q}); end
        end
        for i = needN, NETS = NJ(JI == i); save(netF(i), 'NETS'); end %#ok<NASGU>
        fprintf('[L = %d s] %d GRUs trained (%.1f min)\n', L, numel(JI), toc(tL) / 60);
    end
    % ---- (b) evaluation: every LOSO session and every personalized posterior in ONE parfor (sliced inputs)
    Sq = S([]); ARq = {}; Iq = [];
    for i = find(needE)
        k = find(strcmp({S.Subject}, subjects{i}));
        Sq = [Sq, S(k)]; ARq = [ARq, repmat({"LOSO"}, 1, numel(k))]; Iq = [Iq, repmat(i, 1, numel(k))]; %#ok<AGROW>
    end
    for i = find(needP)
        for k = find(strcmp({SES.Subject}, subjects{i}))
            for a = C.PERS_ARMS
                f = persF(a{1}, k);
                if isfile(f), Sq = [Sq, load(f, VARS{:})]; ARq{end+1} = string(a{1}); Iq(end+1) = i; end %#ok<AGROW>
            end
        end
    end
    if isempty(Iq), continue; end                               % nothing to evaluate at this L
    NETq = cell(1, numel(Iq)); AKq = NETq;
    for i = unique(Iq)
        Qn = load(netF(i), 'NETS'); tr = find(~strcmp({S.Subject}, subjects{i}));
        A30 = trans_matrix(arrayfun(@(k) S(k).Lab(C.EP_BLOCKS:C.EP_BLOCKS:end), tr, 'UniformOutput', false), C.STAGE_CODES, C.HMM_PSEUDO);
        [NETq{Iq == i}] = deal(Qn.NETS); [AKq{Iq == i}] = deal(arrayfun(@(k) A30^k, H, 'UniformOutput', false));
    end
    clear S
    OUT = cell(1, numel(Iq));
    lb = arrayfun(@(q) sprintf('Sub%s %s %s', Sq(q).Subject, Sq(q).DateTag, ARq{q}), 1:numel(Iq), 'UniformOutput', false);
    pq = progress_start(numel(Iq), sprintf('[L = %d s] evaluate', L), hasPCT);
    if hasPCT && numel(Iq) > 1, parfor q = 1:numel(Iq), OUT{q} = fEval(Sq(q), NETq{q}, AKq{q}, COMBOS, MODS, H, C, L, ARq{q}); send(pq, lb{q}); end
    else, for q = 1:numel(Iq), OUT{q} = evaluate_session_sweep(Sq(q), NETq{q}, AKq{q}, COMBOS, MODS, H, C, L, ARq{q}); progress_tick(lb{q}); end, end
    isL = cellfun(@(a) a == "LOSO", ARq);
    for i = unique(Iq)
        for loso = [true false]
            m = Iq == i & isL == loso; if ~any(m), continue; end
            O = [OUT{m}]; MET = vertcat(O.MET); EPI = vertcat(O.EPI); LAT = vertcat(O.LAT); %#ok<NASGU>
            save(ifelse(loso, metF(i), perO(i)), 'MET', 'EPI', 'LAT', '-v7.3');
        end
    end
    clear Sq OUT NETq AKq
    fprintf('[L = %d s] %d session evaluations (%.1f min)\n', L, numel(Iq), toc(tL) / 60);
end

%% ============================ 5) LATENCY BUDGET + STREAMING CHECK ============================
fprintf('Latency budget and streaming benchmark (single thread)...\n');
LB = latency_budget(F, C, LW);
Ib = load(SES(benchK).IdxFile, 'Channels'); CHb = Ib.Channels;
selB = CHb.Modality == "Scalp" | (CHb.Modality == "iEEG" & ismember(CHb.System, ["MesialTemporal","Thalamus"]));
CHb = CHb(selB, :);
pickB = [find(CHb.Modality == "Scalp", 1), find(CHb.System == "Thalamus", 1)];
QB = load(benchMdlF, 'MDL');
bi = find(strcmp(subjects, SES(benchK).Subject));
QN = load(fullfile(wdir(C.REF_WIN_SEC, 'Folds'), sprintf('Nets_Sub%s.mat', subjects{bi})), 'NETS');
QP = load(postF(C.REF_WIN_SEC, benchK), 'A2', 'Prior');
TB = {}; CK = {};
for c = pickB
    grp = ifelse(CHb.Modality(c) == "Scalp", 'Scalp', 'iEEG');
    Sx = load(SES(benchK).SigFile, char(CHb.VarName(c)));
    Wr = load(featF(C.REF_WIN_SEC, benchK), char(CHb.VarName(c)));
    [tb, ck] = streaming_benchmark(Sx.(char(CHb.VarName(c))), C, F, NB(REFJ), QB.MDL.(grp), grp, CHb(c, :), QN.NETS{1}, ...
        QP.A2, QP.Prior, Wr.(char(CHb.VarName(c))), FeatNames);
    tb.Channel = repmat(CHb.Label(c), height(tb), 1); ck.Channel = repmat(CHb.Label(c), height(ck), 1);
    TB{end+1} = tb; CK{end+1} = ck; %#ok<SAGROW>
end
TB = vertcat(TB{:}); CK = vertcat(CK{:});
nMod = [sum(CHb.Modality == "Scalp"), sum(CHb.System == "MesialTemporal"), sum(CHb.System == "Thalamus")];
perCh = mean(TB.Median_ms(TB.Level == "per channel" & TB.Component == "channel total"), 'omitnan');
perUp = mean(TB.Median_ms(TB.Component == "forward-HMM step"), 'omitnan') + mean(TB.Median_ms(TB.Component == "GRU step"), 'omitnan');
mont = {'Scalp', nMod(1); 'Thalamus', nMod(3); 'Scalp+Thalamus', nMod(1) + nMod(3); 'Scalp+MTL+Thalamus', sum(nMod)};
for m = 1:size(mont, 1)
    LB = [LB; {"Compute (measured)", string(sprintf('%s, %d channels', mont{m, 1}, mont{m, 2})), ...
        mont{m, 2} * perCh + perUp, "median ms per 2-s update, single thread, this workstation"}]; %#ok<AGROW>
end
writetable(LB, fullfile(C.TAB_DIR, 'Latency_Budget.csv'));
writetable(TB, fullfile(C.TAB_DIR, 'Latency_Compute_Components.csv'));
writetable(CK, fullfile(C.TAB_DIR, 'Streaming_Equivalence.csv'));
disp(LB);
fprintf('Streaming vs batch features: max normalized |difference| = %.2g (should be < 1e-4)\n', max(CK.MaxAbsDiff_rel, [], 'omitnan'));

%% ============================ 6) ASSEMBLY, STATISTICS, FIGURES ============================
fprintf('Assembly, statistics, figures...\n');
M_ = {}; E_ = {}; L_ = {};
for L = LW
    ff = [dir(fullfile(wdir(L, 'Folds'), 'SweepFold_Sub*.mat')); dir(fullfile(wdir(L, 'Folds'), 'PersFold_Sub*.mat'))];
    for f = 1:numel(ff), Q = load(fullfile(ff(f).folder, ff(f).name)); M_{end+1} = Q.MET; E_{end+1} = Q.EPI; L_{end+1} = Q.LAT; end %#ok<SAGROW>
end
MET = vertcat(M_{:}); EPI = vertcat(E_{:}); LAT = vertcat(L_{:});
writetable(MET, fullfile(C.TAB_DIR, 'Sensitivity_Session_Metrics.csv'));
LS = groupsummary(LAT, {'Subject','DateTag','Unit','Method','TransType','WinSec','Arm'}, {'median','mean'}, {'LatencyDetectedSec','Detected'});
writetable(LS, fullfile(C.TAB_DIR, 'Sensitivity_Latency.csv'));
KEYS = {'Subject','Unit','Method','HorizonEpochs','Window','Timing','WinSec','Arm'};
MAINW = {'Kappa5','Acc','MacroF1','F1_W','F1_N1','F1_N2','F1_N3','F1_REM','N2N3_AUC','N2N3_PRAUC','N2N3_F1', ...
         'N2N3_Kappa','N2N3_MCC','N2N3_Prec','N2N3_Sens','N2N3_AUC_Entry','N2N3_AUC_Exit'};
SUB = subject_mean(MET, KEYS, MAINW);
writetable(SUB, fullfile(C.TAB_DIR, 'Sensitivity_Subject_Metrics.csv'));
writetable(summarize(SUB, KEYS(2:end), MAINW, C, rs), fullfile(C.TAB_DIR, 'Sensitivity_Summary.csv'));
EVW = {'EntryDetRate','EntryLatMedianSec','ExitDetRate','ExitLatMedianSec','FalseOnPerHour','OnFrac_REM','SwitchesPerHour'};
ESUB = subject_mean(EPI, KEYS, EVW);
writetable(summarize(ESUB, KEYS(2:end), EVW, C, rs), fullfile(C.TAB_DIR, 'Sensitivity_Episode.csv'));

MATCH = {'Subject','DateTag'}; ST = {};
CBN = unique(MET.Unit, 'stable')';
for w = ["Whole","Night"]
    for me = ["GRU","ForwardHMM"]
        base = MET.Window == w & MET.Timing == "Every2s" & MET.HorizonEpochs == 0 & MET.Method == me & MET.Arm == "LOSO";
        beE  = EPI.Window == w & EPI.HorizonEpochs == 0 & EPI.Method == me & EPI.Arm == "LOSO";
        for cb = CBN
            for L = setdiff(LW, C.REF_WIN_SEC)
                for mt = ["Kappa5","MacroF1","N2N3_AUC","N2N3_F1","N2N3_Kappa","F1_N3","F1_REM"]
                    ST{end+1} = tag(compare(MET, base & MET.Unit == cb & MET.WinSec == L, base & MET.Unit == cb & MET.WinSec == C.REF_WIN_SEC, ...
                        MATCH, mt, "WindowLength", sprintf('%s %s L=%ds', me, cb, L), sprintf('%s %s L=%ds', me, cb, C.REF_WIN_SEC), C, rs), w); %#ok<SAGROW>
                end
                for mt = ["EntryLatMedianSec","ExitLatMedianSec","FalseOnPerHour"]
                    ST{end+1} = tag(compare(EPI, beE & EPI.Unit == cb & EPI.WinSec == L, beE & EPI.Unit == cb & EPI.WinSec == C.REF_WIN_SEC, ...
                        MATCH, mt, "WindowLength", sprintf('%s %s L=%ds', me, cb, L), sprintf('%s %s L=%ds', me, cb, C.REF_WIN_SEC), C, rs), w); %#ok<SAGROW>
                end
            end
        end
    end
end
for w = ["Whole","Night"]                                      % personalization vs strict LOSO, same sessions
    for me = ["ForwardHMM","GRU"]
        b = MET.Window == w & MET.Timing == "Every2s" & MET.HorizonEpochs == 0 & MET.Method == me & MET.WinSec == C.REF_WIN_SEC;
        for cb = CBN
            for a = string(C.PERS_ARMS)
                for mt = ["Kappa5","MacroF1","N2N3_AUC","N2N3_F1","N2N3_Kappa","F1_N3","F1_REM"]
                    ST{end+1} = tag(compare(MET, b & MET.Unit == cb & MET.Arm == a, b & MET.Unit == cb & MET.Arm == "LOSO", MATCH, mt, ...
                        "Personalization", me + " " + cb + " " + a, me + " " + cb + " LOSO", C, rs), w); %#ok<SAGROW>
                end
            end
        end
    end
end
STAT = fdr_table(ST, {'Family','Window','Metric'});
writetable(STAT, fullfile(C.TAB_DIR, 'Sensitivity_Statistics.csv'));

SUBall = SUB; SUB = SUB(SUB.Arm == "LOSO", :); ESUB = ESUB(ESUB.Arm == "LOSO", :); LS = LS(LS.Arm == "LOSO", :);
% ---- Fig W1: performance vs window length (GRU, current epoch, whole recording) ----
CBf = intersect(["Scalp","MesialTemporal","Thalamus","Scalp+Thalamus",FULL], CBN, 'stable');
MTW = ["Kappa5","MacroF1","N2N3_AUC","N2N3_F1","F1_N3","F1_REM"];
fig = figure('Color', 'w', 'Units', 'inches', 'Position', [1 1 15 7]);
tl = tiledlayout(2, numel(MTW), 'TileSpacing', 'compact');
for w = ["Whole","Night"]
    for m = 1:numel(MTW)
        ax = nexttile(tl); hold(ax, 'on');
        for c = 1:numel(CBf)
            mu = nan(1, numel(LW)); lo = mu; hi = mu;
            for jj = 1:numel(LW)
                v = SUB.(MTW(m))(SUB.Method == "GRU" & SUB.HorizonEpochs == 0 & SUB.Window == w & SUB.Timing == "Every2s" & ...
                    SUB.Unit == CBf(c) & SUB.WinSec == LW(jj)); v = v(isfinite(v));
                if isempty(v), continue; end
                mu(jj) = mean(v); ci = boot_ci(v, C.N_BOOT, rs); lo(jj) = ci(1); hi(jj) = ci(2);
            end
            errorbar(ax, LW, mu, mu - lo, hi - mu, '-o', 'LineWidth', 1.2, 'CapSize', 3, 'DisplayName', CBf(c));
        end
        xline(ax, C.REF_WIN_SEC, ':k', 'HandleVisibility', 'off');
        set(ax, 'XTick', LW, 'XLim', [min(LW) - 1, max(LW) + 1]); box(ax, 'off');
        title(ax, strrep(MTW(m), '_', ' ') + " - " + w); if m == 1, ylabel(ax, 'subject mean (95% CI)'); end
        xlabel(ax, 'Causal window (s)');
    end
end
lg = legend(ax, 'Orientation', 'horizontal', 'Box', 'off'); lg.Layout.Tile = 'south';
export_fig(fig, C, 'FigW1_Performance_vs_Window');

% ---- Fig W2: timing cost of the window (gate latencies + scored-transition latencies) ----
fig = figure('Color', 'w', 'Units', 'inches', 'Position', [1 1 14 3.8]);
tl = tiledlayout(1, 4, 'TileSpacing', 'compact');
pan = {"EPI","EntryLatMedianSec","N2+N3 entry (gate)"; "EPI","ExitLatMedianSec","N2+N3 exit (gate)"; ...
       "LAT","Wake->Sleep","Wake->Sleep (Script 3 rule)"; "LAT","Sleep->Wake","Sleep->Wake (Script 3 rule)"};
for p = 1:size(pan, 1)
    ax = nexttile(tl); hold(ax, 'on');
    for c = 1:numel(CBf)
        mu = nan(1, numel(LW));
        for jj = 1:numel(LW)
            if pan{p, 1} == "EPI"
                v = ESUB.(pan{p, 2})(ESUB.Method == "GRU" & ESUB.Window == "Whole" & ESUB.Unit == CBf(c) & ESUB.WinSec == LW(jj));
            else
                r = LS.Method == "GRU" & LS.Unit == CBf(c) & LS.TransType == pan{p, 2} & LS.WinSec == LW(jj);
                v = NaN;
                if any(r), v = splitapply(@(x) mean(x, 'omitnan'), LS.median_LatencyDetectedSec(r), findgroups(LS.Subject(r))); end
            end
            mu(jj) = mean(v, 'omitnan');
        end
        plot(ax, LW, mu, '-o', 'LineWidth', 1.2, 'DisplayName', CBf(c));
    end
    yline(ax, 0, ':k', 'HandleVisibility', 'off'); xline(ax, C.REF_WIN_SEC, ':k', 'HandleVisibility', 'off');
    set(ax, 'XTick', LW); box(ax, 'off'); xlabel(ax, 'Causal window (s)'); title(ax, pan{p, 3});
    if p == 1, ylabel(ax, 'median latency vs scored boundary (s)'); end
end
lg = legend(ax, 'Orientation', 'horizontal', 'Box', 'off'); lg.Layout.Tile = 'south';
export_fig(fig, C, 'FigW2_Latency_vs_Window');

% ---- Fig W3: accuracy-delay trade-off ----
fig = figure('Color', 'w', 'Units', 'inches', 'Position', [1 1 6 4.5]); ax = axes(fig); hold(ax, 'on');
for c = 1:numel(CBf)
    kx = nan(1, numel(LW)); ly = kx;
    for jj = 1:numel(LW)
        kx(jj) = mean(ESUB.ExitLatMedianSec(ESUB.Method == "GRU" & ESUB.Window == "Whole" & ESUB.Unit == CBf(c) & ESUB.WinSec == LW(jj)), 'omitnan');
        ly(jj) = mean(SUB.Kappa5(SUB.Method == "GRU" & SUB.HorizonEpochs == 0 & SUB.Window == "Whole" & SUB.Timing == "Every2s" & ...
            SUB.Unit == CBf(c) & SUB.WinSec == LW(jj)), 'omitnan');
    end
    h = plot(ax, kx, ly, '-o', 'LineWidth', 1.2, 'DisplayName', CBf(c));
    text(ax, kx, ly, compose(' %ds', LW), 'FontSize', 7, 'Color', h.Color);
end
xlabel(ax, 'N2+N3 exit latency (s)'); ylabel(ax, 'Five-stage \kappa'); box(ax, 'off'); legend(ax, 'Location', 'best', 'Box', 'off');
export_fig(fig, C, 'FigW3_Tradeoff');

% ---- Fig W4: previous-night personalization vs strict LOSO (same sessions, ForwardHMM and GRU, k = 0) ----
ARMS = ["LOSO", string(C.PERS_ARMS)]; MT4 = ["Kappa5","N2N3_AUC","N2N3_F1","F1_REM"];
fig = figure('Color', 'w', 'Units', 'inches', 'Position', [1 1 14 6.5]);
tl = tiledlayout(2, numel(MT4), 'TileSpacing', 'compact');
pSes = unique(MET.Subject(MET.Arm ~= "LOSO") + "|" + MET.DateTag(MET.Arm ~= "LOSO"));
inP = ismember(MET.Subject + "|" + MET.DateTag, pSes);
SUBp = subject_mean(MET(inP & MET.WinSec == C.REF_WIN_SEC, :), KEYS, MAINW);
for me = ["ForwardHMM","GRU"]
    for m = 1:numel(MT4)
        ax = nexttile(tl); hold(ax, 'on');
        for c = 1:numel(CBf)
            v = arrayfun(@(a) SUBp.(MT4(m))(SUBp.Method == me & SUBp.HorizonEpochs == 0 & SUBp.Window == "Whole" & SUBp.Timing == "Every2s" & ...
                SUBp.Unit == CBf(c) & SUBp.Arm == a), ARMS, 'UniformOutput', false);
            mu = cellfun(@(x) mean(x, 'omitnan'), v);
            plot(ax, 1:numel(ARMS), mu, '-o', 'LineWidth', 1.2, 'DisplayName', CBf(c));
        end
        set(ax, 'XTick', 1:numel(ARMS), 'XTickLabel', ARMS, 'XLim', [0.6 numel(ARMS) + 0.4]); box(ax, 'off');
        title(ax, me + ": " + strrep(MT4(m), '_', ' '));
    end
end
lg = legend(ax, 'Orientation', 'horizontal', 'Box', 'off'); lg.Layout.Tile = 'south';
export_fig(fig, C, 'FigW4_Personalization');

fprintf('\nDescriptive knee (smallest L within %.3f of the best subject-mean kappa; GRU, k = 0, whole):\n', C.KNEE_TOL);
for c = 1:numel(CBf)
    kk = arrayfun(@(L) mean(SUB.Kappa5(SUB.Method == "GRU" & SUB.HorizonEpochs == 0 & SUB.Window == "Whole" & SUB.Timing == "Every2s" & ...
        SUB.Unit == CBf(c) & SUB.WinSec == L), 'omitnan'), LW);
    kn = LW(find(kk >= max(kk) - C.KNEE_TOL, 1));
    fprintf('  %-32s kappa by L = %s | knee %d s\n', CBf(c), strjoin(compose('%.3f', kk), ' '), kn);
end
SUB = SUBall; %#ok<NASGU>
fprintf('S06 complete.\n');

%% ============================ LOCAL FUNCTIONS ============================
function R = tag(R, w)
R.Window = repmat(string(w), height(R), 1);
end

function W = process_channel_multi(x, C, F, nBlk, nbList)
% Script 1 process_channel_causal, but the block statistics are summed over several
% window lengths (nbList blocks): one filter pass, one output per window length.
B = C.BLOCK_N; nS = nBlk * B;
x(~isfinite(x)) = 0;
if numel(x) < nS, x(end+1:nS) = 0; end
x = x(1:nS);
nB = size(C.BANDS, 1);
BS.PSD = zeros(numel(F.psdBins), nBlk); BS.LZC = zeros(1, nBlk); BS.HFD = zeros(1, nBlk);
BS.BandP = zeros(nB, nBlk); BS.BandSd2 = zeros(nB, nBlk); BS.BandSdd2 = zeros(nB, nBlk); BS.BandPE = zeros(6*nB, nBlk);
bbF = {'S1','S2','S3','S4','Sd2','Sabs','Sdd2','Szc'};
for i = 1:numel(bbF), BS.BB.(bbF{i}) = zeros(1, nBlk); end
BS.BB.PE = zeros(6, nBlk);
fc = @(sos, v) sosfilt(sos, v);
wu = C.WARMUP_SEC * C.FS;
for b1 = 1:C.SEG_BLOCKS:nBlk
    b2 = min(b1 + C.SEG_BLOCKS - 1, nBlk);
    a = (b1 - 1) * B + 1; b = b2 * B;
    ea = max(1, a - wu); eb = min(nS, b + 2);
    keep = (a - ea + 1):(b - ea + 1);
    xe = fc(F.sosBS, fc(F.sosHP, double(x(ea:eb))));
    cols = b1:b2;
    Sg = block_stats(xe, keep, B, numel(cols), C, F, fc);
    BS.PSD(:, cols) = Sg.PSD; BS.LZC(cols) = Sg.LZC; BS.HFD(cols) = Sg.HFD;
    BS.BandP(:, cols) = Sg.BandP; BS.BandSd2(:, cols) = Sg.BandSd2; BS.BandSdd2(:, cols) = Sg.BandSdd2;
    BS.BandPE(:, cols) = Sg.BandPE;
    for i = 1:numel(bbF), BS.BB.(bbF{i})(cols) = Sg.BB.(bbF{i}); end
    BS.BB.PE(:, cols) = Sg.BB.PE;
end
W = cell(numel(nbList), 1);
for j = 1:numel(nbList)
    nb = nbList(j);
    A = agg_windows_nb(BS, nb);
    Wm = stats_to_features(A, nb * B, nb, C, F);
    Wm(:, 1:nb-1) = NaN;
    W{j} = single(Wm)';
end
end

function A = agg_windows_nb(BS, nb)
f = @(M) movsum(M, [nb-1 0], 2);                               % causal: blocks b-nb+1..b
fn = {'PSD','LZC','HFD','BandP','BandSd2','BandSdd2','BandPE'};
for i = 1:numel(fn), A.(fn{i}) = f(BS.(fn{i})); end
bb = fieldnames(BS.BB);
for i = 1:numel(bb), A.BB.(bb{i}) = f(BS.BB.(bb{i})); end
end

function W = window_info(Sk, C, nb, nbMax)
% as Script 2; the running normalization starts at the first full window of THIS L,
% the evaluated windows are identical for every L
I = load(Sk.IdxFile, 'Session', 'Epochs');
E = I.Epochs; nEp = height(E);
nBlk = nEp * C.EPOCH_SEC / C.BLOCK_SEC;
tEnd = (1:nBlk)' * C.BLOCK_SEC;
e = min(floor((tEnd - 1e-9) / C.EPOCH_SEC) + 1, nEp);
bad = E.IsArtifact(e) | E.IsSeizure(e);
lab = E.Stage(e); lab(~E.Valid(e)) = NaN;
calibN = round(C.CALIB_MIN * 60 / C.BLOCK_SEC);
okU = (1:nBlk)' >= nb; okE = (1:nBlk)' >= nbMax;
W = struct('nBlk', nBlk, 'TEnd', tEnd, 'Lab', lab, 'Upd', okU & ~bad, ...
    'Eval', okE & ~bad & isfinite(lab) & (1:nBlk)' > calibN, 'CalibN', calibN, ...
    'SessionType', string(I.Session.SessionType), 'NightEpochs', I.Session.NightEpochs);
end

function m = group_mask(CH, grp)
if strcmp(grp, 'Scalp'), m = CH.Modality == "Scalp";
else, m = CH.Modality == "iEEG" & ismember(CH.System, ["MesialTemporal","Thalamus"]); end
end

function P = pool_session(Sk, C, seed, nb, nbMax)
W = window_info(Sk, C, nb, nbMax);
Q = load(Sk.FeatFile, 'Channels'); CH = Q.Channels;
rs = RandStream('mt19937ar', 'Seed', C.RNG_SEED + seed);
ev = find(W.Eval);
for g = 1:numel(C.GROUPS)
    ch = find(group_mask(CH, C.GROUPS{g}));
    Xs = {}; ys = {};
    per = ceil(C.POOL_PER_CLASS / max(1, numel(ch)));
    for c = ch'
        Z = load_channel(Sk.FeatFile, char(CH.VarName(c)), W, C);
        ind = indicators(CH(c, :), C.GROUPS{g}, C);
        for s = C.STAGE_CODES
            bk = ev(W.Lab(ev) == s);
            if isempty(bk), continue; end
            bk = bk(randperm(rs, numel(bk), min(numel(bk), per)));
            Xs{end+1} = [Z(bk, :), repmat(ind, numel(bk), 1)]; %#ok<AGROW>
            ys{end+1} = repmat(s, numel(bk), 1);               %#ok<AGROW>
        end
    end
    P.(C.GROUPS{g}) = struct('X', vertcat(Xs{:}), 'y', vertcat(ys{:}));
end
P.Counts = arrayfun(@(s) sum(W.Lab(W.Eval) == s), C.STAGE_CODES);
a = W.Lab(1:end-1); b = W.Lab(2:end); ok = isfinite(a) & isfinite(b);
[~, ia] = ismember(a(ok), C.STAGE_CODES); [~, ib] = ismember(b(ok), C.STAGE_CODES);
P.Trans = accumarray([ia ib], 1, [numel(C.STAGE_CODES) numel(C.STAGE_CODES)]);
end

function predict_session(Sk, MDL, Prior, A2, C, nb, nbMax, usePar)
W = window_info(Sk, C, nb, nbMax);
Q = load(Sk.FeatFile, 'Channels'); CH = Q.Channels; nB = W.nBlk; K = numel(C.STAGE_CODES);
UNITS = {'Scalp', 'Scalp', ""; 'MesialTemporal', 'iEEG', "MesialTemporal"; 'Thalamus', 'iEEG', "Thalamus"};
UnitNames = {}; UP = {}; fCh = @channel_posterior;
for g = 1:numel(C.GROUPS)
    grp = C.GROUPS{g};
    if ~isfield(MDL, grp), continue; end
    ch = find(group_mask(CH, grp)); if isempty(ch), continue; end
    Pc = cell(numel(ch), 1); mdl = MDL.(grp); vn = cellstr(CH.VarName(ch)); CHg = CH(ch, :); ff = Sk.FeatFile;
    if usePar, parfor jj = 1:numel(ch), Pc{jj} = fCh(ff, vn{jj}, CHg(jj, :), grp, mdl, W, C); end
    else, for jj = 1:numel(ch), Pc{jj} = channel_posterior(ff, vn{jj}, CHg(jj, :), grp, mdl, W, C); end, end
    for u = find(strcmp(UNITS(:, 2), grp))'
        if UNITS{u, 3} == "", mem = true(numel(ch), 1); else, mem = CHg.System == UNITS{u, 3}; end
        if ~any(mem), continue; end
        sWP = zeros(nB, K, 'single'); sW = zeros(nB, 1, 'single');
        for jj = find(mem)'
            p = Pc{jj}; w = 1 - (-sum(p .* log(max(p, 1e-12)), 2) / log(K)) + 1e-3;
            sWP = sWP + p .* w; sW = sW + w;
        end
        UnitNames{end+1} = UNITS{u, 1}; UP{end+1} = sWP ./ sW; %#ok<AGROW>
    end
end
UnitPost = cat(3, UP{:}); UnitClass = repmat("SingleModality", 1, numel(UnitNames)); %#ok<NASGU>
Lab = W.Lab; EvalW = W.Eval; TEnd = W.TEnd; Subject = Sk.Subject; DateTag = Sk.DateTag; %#ok<NASGU>
SessionType = W.SessionType; NightEpochs = W.NightEpochs; %#ok<NASGU>
save(Sk.PostFile, 'UnitNames', 'UnitClass', 'UnitPost', 'Lab', 'EvalW', 'TEnd', 'Prior', 'A2', 'Subject', 'DateTag', ...
    'SessionType', 'NightEpochs', '-v7.3', '-nocompression');
end

function net = train_gru_job(S, subj, iFold, h, MODS, H, C, env)
% one (fold x horizon) GRU: training set built from the other subjects' out-of-subject posteriors
rs = RandStream('mt19937ar', 'Seed', C.RNG_SEED + 1000 * iFold);
[Xc, Yc, w] = gru_trainset(S(~strcmp({S.Subject}, subj)), MODS, H(h), C, rs);
net = train_gru_net(Xc, Yc, w, 3*C.N_STAGES + 5, C, env);
end

function [Xc, Yc, w] = gru_trainset(Str, MODS, h, C, rsG)
% Script 3 training set (30-min chunks x modality-dropout copies), single precision, one horizon
CHUNK_N = round(C.GRU_CHUNK_MIN * 60 / C.BLOCK_SEC);
Xc = {}; Yc = {}; yAll = [];
for k = 1:numel(Str)
    [Xf, avail] = gru_inputs(Str(k), MODS, C);
    [eW, ~, stEp] = epoch_grid(Str(k), C);
    if ~any(avail) || all(isnan(stEp)), continue; end
    stF = fillmissing(fillmissing(stEp, 'previous'), 'next');
    T = numel(eW); nE = numel(stEp);
    for a = 1:CHUNK_N:(T - CHUNK_N + 1)
        idx = a:(a + CHUNK_N - 1);
        masks = avail;
        for cpy = 1:C.GRU_DROPOUT_COPIES, masks = [masks; random_subset(avail, rsG)]; end %#ok<AGROW>
        masks = unique(masks, 'rows', 'stable');
        for mm = 1:size(masks, 1)
            Xc{end+1, 1} = single(apply_mask(Xf(:, idx), masks(mm, :), C)); %#ok<AGROW>
            Yc{end+1, 1} = categorical(stF(min(eW(idx) + h, nE))', C.STAGE_CODES); %#ok<AGROW>
        end
        yAll = [yAll; stF(eW(idx))]; %#ok<AGROW>
    end
end
freq = arrayfun(@(c) sum(yAll == c), C.STAGE_CODES); freq = max(freq, 1) / sum(freq);
w = 1 ./ sqrt(freq); w = w / mean(w);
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

function [Prior, A2] = prior_trans_pool(P, C)
cnt = sum(vertcat(P.Counts), 1); Prior = (cnt + 1) / sum(cnt + 1);
TC = zeros(numel(C.STAGE_CODES)); for k = 1:numel(P), TC = TC + P(k).Trans; end
A2 = (TC + C.HMM_PSEUDO) ./ sum(TC + C.HMM_PSEUDO, 2);
end

function T = latency_budget(F, C, LW)
% analytic delays of the causal pipeline (ms). Group delay of a biquad cascade = sum of the
% sections' delays (computed per section: converting the cascade to one polynomial is
% numerically unstable at 0.3-2 Hz).
gds = @(sos, f) sum(arrayfun(@(k) gd1(sos(k, :), f, C.FS), 1:size(sos, 1)));
R = cell(0, 4);
for b = 1:size(C.BANDS, 1)
    fcen = sqrt(prod(C.BANDS(b, :)));
    d = gds(F.sosHP, fcen) + gds(F.sosBS, fcen) + gds(F.sosBand{b}, fcen);
    R(end+1, :) = {"Causal filter group delay", string(sprintf('%s band (%.1f Hz)', C.BAND_NAMES{b}, fcen)), 1000 * d / C.FS, ...
        "HP 0.3 Hz + 58-62 Hz notch + band-pass, at the band centre"}; %#ok<AGROW>
end
for L = LW
    R(end+1, :) = {"Window centroid", string(sprintf('L = %d s', L)), 1000 * L / 2, "average age of the evidence in an L-s window"}; %#ok<AGROW>
end
R(end+1, :) = {"Update interval", "2-s step", 1000 * C.BLOCK_SEC / 2, "mean wait for the next update (max 2000 ms)"};
R(end+1, :) = {"Ordinal-pattern closure", "2 samples", 1000 * 2 / C.FS, "last order-3 pattern of a block"};
R(end+1, :) = {"Persistence rule", string(sprintf('%d consecutive updates', C.DETECT_CONSEC)), 1000 * (C.DETECT_CONSEC - 1) * C.BLOCK_SEC, ...
    "gate / latency rule of Scripts 3 and 5"};
R(end+1, :) = {"Label resolution", "30-s epochs", 15000, "the scored boundary is only known to +/- 15 s"};
T = cell2table(R, 'VariableNames', {'Component','Detail','Value_ms','Note'});
end

function g = gd1(sec, f, fs)
g = grpdelay(sec(1:3), sec(4:6), [f f + 0.01], fs); g = g(1);
end

function [TB, CK] = streaming_benchmark(x, C, F, nb, mdl, grp, CHrow, net, A2, Prior, Wref, FeatNames)
% True streaming: every 2 s, B new samples (+2 to close ordinal patterns) go through stateful
% biquads; block statistics enter a ring buffer of nb blocks; one feature vector, one forest
% row, one HMM step and one GRU step are produced. Timed per component (single thread).
B = C.BLOCK_N; nBd = size(C.BANDS, 1); x = double(x(:)); x(~isfinite(x)) = 0;
nU = min(C.BENCH_UPDATES, floor((numel(x) - 2) / B));
nU = min(nU, C.SEG_BLOCKS);                                  % batch features are exact inside the first segment
if C.BENCH_SINGLE_THREAD, nThr = maxNumCompThreads(1); cl = onCleanup(@() maxNumCompThreads(nThr)); end %#ok<NASGU>
zH = zeros(size(F.sosHP, 1), 2); zN = zeros(size(F.sosBS, 1), 2);
zB = arrayfun(@(b) zeros(size(F.sosBand{b}, 1), 2), 1:nBd, 'UniformOutput', false);
hb = zeros(0, 1); hk = repmat({zeros(0, 1)}, nBd, 1);
nP = numel(F.psdBins); lenV = nP + 2 + 3*nBd + 6*nBd + 8 + 6; ring = zeros(lenV, nb);
col = cellfun(@(b) find(strcmp(FeatNames, ['SP_logBP_' b]), 1), C.BAND_NAMES);
[ia, ib] = find(triu(true(numel(col)), 1));
alpha = 1 - exp(-C.BLOCK_SEC / (C.TAU_MIN * 60)); mu = []; ex2 = [];
ind = indicators(CHrow, grp, C); K = C.N_STAGES; a = Prior(:)';
mods = {'Scalp','MesialTemporal','Thalamus'}; slot = ifelse(strcmp(grp, 'Scalp'), 1, 3);
tm = nan(nU, 7); FE = nan(nU, numel(FeatNames));
for u = 1:nU
    i1 = ifelse(u == 1, 1, (u - 1) * B + 3); i2 = u * B + 2;
    t = tic;                                                 % 1 filtering of the new samples
    [y, zH] = sos_step(F.sosHP, x(i1:i2), zH); [y, zN] = sos_step(F.sosBS, y, zN);
    hb = [hb; y]; hb = hb(max(1, end - (B + 4) + 1):end); %#ok<AGROW>
    for b = 1:nBd, [yb, zB{b}] = sos_step(F.sosBand{b}, y, zB{b}); hk{b} = [hk{b}; yb]; hk{b} = hk{b}(max(1, end - (B + 4) + 1):end); end
    tm(u, 1) = toc(t);
    t = tic;                                                 % 2 block statistics (same functions as Script 1)
    keep = ifelse(u == 1, 1:B, 3:B + 2); Xb = hb(keep);
    M = moment_stats(hb, keep, B, 1, F.useMexMom);
    P = abs(fft(Xb .* F.hann)).^2;
    v = [P(F.psdBins); lzc_blocks(Xb, 1, F.useMex); hfd_blocks(Xb, C.HFD_KMAX)];
    bp = zeros(nBd, 1); bd = bp; bdd = bp; bpe = zeros(6*nBd, 1);
    for b = 1:nBd, [bp(b), bd(b), bdd(b), bpe((b-1)*6 + (1:6))] = band_stats(hk{b}, keep, B, 1, F.useMexMom); end
    v = [v; bp; bd; bdd; bpe; M.S1; M.S2; M.S3; M.S4; M.Sd2; M.Sabs; M.Sdd2; M.Szc; M.PE(:)];
    ring(:, mod(u - 1, nb) + 1) = v;
    tm(u, 2) = toc(t);
    if u < nb, continue; end
    t = tic;                                                 % 3 window features (ring sum)
    Fm = stats_to_features(unpack_ring(sum(ring, 2), nP, nBd), nb * B, nb, C, F);
    FE(u, :) = Fm'; tm(u, 3) = toc(t);
    t = tic;                                                 % 4 band ratios + running z-score
    f = [Fm', Fm(col(ia))' - Fm(col(ib))'];
    if isempty(mu), mu = f; ex2 = f.^2; f(~isfinite(f)) = 0; end
    ff = f; ff(~isfinite(ff)) = mu(~isfinite(ff));
    mu = (1 - alpha) * mu + alpha * ff; ex2 = (1 - alpha) * ex2 + alpha * ff.^2;
    z = (f - mu) ./ sqrt(max(ex2 - mu.^2, 1e-12)); z = max(min(z, 8), -8); z(~isfinite(z)) = 0;
    tm(u, 4) = toc(t);
    t = tic; [~, p] = predict(mdl, [single(z), ind]); tm(u, 5) = toc(t);            % 5 forest (one row)
    t = tic; a = (a * A2) .* double(p); a = a / sum(a); tm(u, 6) = toc(t);         % 6 forward-HMM step
    xin = repmat(1 / K, 3*K, 1); xin((slot - 1)*K + (1:K)) = double(p(:));
    xin = [xin; double(strcmp(mods', mods{slot})); mod(u * C.BLOCK_SEC - 1e-9, C.EPOCH_SEC) / C.EPOCH_SEC; u * C.BLOCK_SEC / 36000];
    t = tic; [net, ~] = predictAndUpdateState(net, xin); tm(u, 7) = toc(t);         % 7 GRU step
end
ok = (nb + 10):nU;                                            % skip start-up
nm = ["filtering","block statistics","window features","ratios + running z","forest (1 row)","forward-HMM step","GRU step"];
lev = ["per channel","per channel","per channel","per channel","per channel","per update","per update"];
md = 1000 * median(tm(ok, :), 1, 'omitnan'); p95 = 1000 * prctile(tm(ok, :), 95, 1);
TB = table([nm'; "channel total"], [lev'; "per channel"], [md'; sum(md(1:5))], [p95'; sum(p95(1:5))], ...
    'VariableNames', {'Component','Level','Median_ms','P95_ms'});
TB.Level(end) = "per channel";
R = double(Wref(nb:nU, :)); Sx = FE(nb:nU, :); sd = std(R, 0, 1, 'omitnan'); sd(~(sd > 0)) = 1;
CK = table(string(FeatNames(:)), (max(abs(Sx - R), [], 1, 'omitnan') ./ sd)', 'VariableNames', {'Feature','MaxAbsDiff_rel'});
end

function [y, Z] = sos_step(sos, y, Z)
% one cascade of biquads with carried state (= sosfilt on the concatenated stream)
for s = 1:size(sos, 1), [y, zf] = filter(sos(s, 1:3), sos(s, 4:6), y, Z(s, :)); Z(s, :) = zf; end
end

function A = unpack_ring(v, nP, nBd)
% inverse of the per-block vector layout used in streaming_benchmark
e = cumsum([nP, 1, 1, nBd, nBd, nBd, 6*nBd, 8, 6]); s = [1, e(1:end-1) + 1];
g = @(k) v(s(k):e(k));
A.PSD = g(1); A.LZC = g(2); A.HFD = g(3); A.BandP = g(4); A.BandSd2 = g(5); A.BandSdd2 = g(6); A.BandPE = g(7);
bb = g(8); f = {'S1','S2','S3','S4','Sd2','Sabs','Sdd2','Szc'};
for k = 1:numel(f), A.BB.(f{k}) = bb(k); end
A.BB.PE = g(9);
end

function O = evaluate_session_sweep(Ss, NETS, Ak, COMBOS, MODS, H, C, Lsec, arm)
[eW, phase, stEp] = epoch_grid(Ss, C);
cur = nan(numel(eW), 1); okE = eW <= numel(stEp); cur(okE) = stEp(eW(okE));
ne = Ss.NightEpochs; night = eW >= ne(1) & eW <= ne(2);
WIN = struct('Name', {"Whole", "Night"}, 'Mask', {true(numel(eW), 1), night});
[Xf, avail] = gru_inputs(Ss, MODS, C);
meta = struct('Subject', Ss.Subject, 'DateTag', Ss.DateTag, 'SessionType', Ss.SessionType, 'Extra', struct('WinSec', Lsec, 'Arm', string(arm)));
T = numel(Ss.Lab); MET = {}; THR = {}; EPI = {}; LAT = {};
for cb = 1:numel(COMBOS)
    msk = ismember(MODS, COMBOS{cb});
    if any(msk & ~avail), continue; end
    cname = strjoin(COMBOS{cb}, '+'); ccls = ifelse(sum(msk) == 1, "SingleModality", "Fusion");
    E = ones(T, C.N_STAGES);
    for m = find(msk), E = E .* double(Ss.UnitPost(:, :, strcmp(Ss.UnitNames, MODS{m}))); end
    E = E .^ (1 / sum(msk));
    alpha = hmm_forward(E, Ss.A2, Ss.Prior);
    Xm = apply_mask(Xf, msk, C);
    for h = 1:numel(H)
        Pg = gru_predict(NETS{h}, Xm, C);
        [tgt, ok] = target(stEp, eW, cur, Ss.EvalW, H(h));
        if H(h) == 0
            cand = {"NoHistory", no_history(E, Ss.Prior); "ForwardHMM", alpha; "GRU", Pg};
            LAT{end+1} = latencies(alpha, stEp, Ss.TEnd, {Ss.Subject, Ss.DateTag, Ss.SessionType}, cname, "ForwardHMM", C); %#ok<AGROW>
            LAT{end+1} = latencies(Pg, stEp, Ss.TEnd, {Ss.Subject, Ss.DateTag, Ss.SessionType}, cname, "GRU", C);          %#ok<AGROW>
        else
            cand = {"Markov", alpha * Ak{h}; "Persistence", alpha; "GRU", Pg};
        end
        for c = 1:size(cand, 1)
            [MET, THR, EPI] = score_all(MET, THR, EPI, meta, cname, ccls, cand{c, 1}, H(h), cand{c, 2}, ...
                tgt, cur, ok, phase, WIN, stEp, Ss.TEnd, C, false);
        end
    end
end
O.MET = rows_to_table(MET); O.EPI = rows_to_table(EPI);
O.LAT = table(); if ~isempty(LAT), O.LAT = vertcat(LAT{:}); O.LAT.WinSec = repmat(Lsec, height(O.LAT), 1); O.LAT.Arm = repmat(string(arm), height(O.LAT), 1); end
end

function P = no_history(E, prior)
% current-window evidence x training prior (scaled likelihoods of class-balanced forests)
P = E .* prior(:)'; P = P ./ sum(P, 2);
end

function [MET, THR, EPI] = score_all(MET, THR, EPI, meta, unit, ucls, method, k, P, tgt, cur, ok, phase, WIN, stEp, tEnd, C, doThr)
s = sum(P(:, ismember(C.STAGE_CODES, C.TARGET)), 2);
for w = 1:numel(WIN)
    base = ok & WIN(w).Mask;
    for tm = ["Every2s", "EpochEnd"]
        m = base; if tm == "EpochEnd", m = base & phase >= C.EPOCH_SEC; end
        MET{end+1} = add_meta(block_metrics(P(m, :), s(m), tgt(m), cur(m), k, C), meta, unit, ucls, method, k, WIN(w).Name, tm); %#ok<AGROW>
        if doThr
            for th = C.THRESHOLDS
                THR{end+1} = add_meta(thr_metrics(s(m), tgt(m), th, C), meta, unit, ucls, method, k, WIN(w).Name, tm); %#ok<AGROW>
            end
        end
    end
    if k == 0
        EPI{end+1} = add_meta(episode_metrics(s, ok, WIN(w).Mask, stEp, tEnd, cur, C), meta, unit, ucls, method, k, WIN(w).Name, "Every2s"); %#ok<AGROW>
    end
end
end

%% ===================== SESSION ORDER (recording date tag) =====================
function k = sort_key(dateTag)
t = regexp(dateTag, '^([A-Za-z]{3})(\d{1,2})_(\d{4})', 'tokens', 'once');
k = datenum(sprintf('%s-%s-%s', t{2}, t{1}, t{3}), 'dd-mmm-yyyy');
p = regexp(dateTag, '_Part(\d+)$', 'tokens', 'once');
if ~isempty(p), k = k + str2double(p{1}) / 100; end
end



%% ===================== VERBATIM FROM S01 =====================
function out = ifelse(c, a, b)
if c, out = a; else, out = b; end
end


function [BS, T] = block_stats(xe, keep, B, nBlk, C, F, filt)
% xe: filtered EXTENDED segment; keep: indices of the segment proper inside xe.
% Derivatives, zero crossings and ordinal patterns use the neighbouring
% samples from the extension, so segment edges are handled exactly.
T = struct('filt', 0, 'mom', 0, 'psd', 0, 'lzc', 0, 'hfd', 0);
x = xe(keep); Xb = reshape(x, B, nBlk);
t = tic; BS.BB = moment_stats(xe, keep, B, nBlk, F.useMexMom); T.mom = toc(t);
t = tic; P = abs(fft(Xb .* F.hann, [], 1)).^2; BS.PSD = P(F.psdBins, :); clear P; T.psd = toc(t);
t = tic; BS.LZC = lzc_blocks(Xb, C.LZC_STRIDE, F.useMex); T.lzc = toc(t);
t = tic; BS.HFD = hfd_blocks(Xb, C.HFD_KMAX);           T.hfd = toc(t);
nB = size(C.BANDS, 1);
BS.BandP = zeros(nB, nBlk); BS.BandSd2 = zeros(nB, nBlk); BS.BandSdd2 = zeros(nB, nBlk);
BS.BandPE = zeros(6*nB, nBlk);
for b = 1:nB
    t = tic; xb = filt(F.sosBand{b}, xe); T.filt = T.filt + toc(t);
    t = tic;
    [BS.BandP(b,:), BS.BandSd2(b,:), BS.BandSdd2(b,:), BS.BandPE((b-1)*6 + (1:6), :)] = band_stats(xb, keep, B, nBlk, F.useMexMom);
    T.mom = T.mom + toc(t);
end
end


function M = moment_stats(xe, keep, B, nBlk, useMex)
if useMex                                   % compiled single pass (identical results)
    R = moments_mex(xe, keep(1), keep(end), B, 1);
    M.S1 = R(1,:); M.S2 = R(2,:); M.S3 = R(3,:); M.S4 = R(4,:);
    M.Sd2 = R(5,:); M.Sabs = R(6,:); M.Sdd2 = R(7,:); M.Szc = R(8,:); M.PE = R(9:14,:);
    return
end
x = xe(keep); Xb = reshape(x, B, nBlk); X2 = Xb.^2;
M.S1 = sum(Xb, 1);        M.S2 = sum(X2, 1);
M.S3 = sum(X2 .* Xb, 1);  M.S4 = sum(X2.^2, 1);
d1e = [0; diff(xe)];      D1 = reshape(d1e(keep), B, nBlk);
M.Sd2  = sum(D1.^2, 1);   M.Sabs = sum(abs(D1), 1);
d2e = [0; diff(d1e)];     M.Sdd2 = sum(reshape(d2e(keep), B, nBlk).^2, 1);
zce = [false; (xe(1:end-1) .* xe(2:end)) < 0];
M.Szc = sum(reshape(zce(keep), B, nBlk), 1);
M.PE = ordinal_counts(xe, keep, B, nBlk);
end


function [S2, Sd2, Sdd2, PE] = band_stats(xe, keep, B, nBlk, useMex)
% only what the per-band features need: power, derivative energies, ordinal patterns
if useMex                                   % compiled single pass (identical results)
    R = moments_mex(xe, keep(1), keep(end), B, 0);
    S2 = R(1,:); Sd2 = R(2,:); Sdd2 = R(3,:); PE = R(4:9,:);
    return
end
S2 = sum(reshape(xe(keep), B, nBlk).^2, 1);
d1e = [0; diff(xe)];  Sd2  = sum(reshape(d1e(keep), B, nBlk).^2, 1);
d2e = [0; diff(d1e)]; Sdd2 = sum(reshape(d2e(keep), B, nBlk).^2, 1);
PE = ordinal_counts(xe, keep, B, nBlk);
end


function PE = ordinal_counts(xe, keep, B, nBlk)
% order-3 ordinal pattern of (x(t), x(t+1), x(t+2)) counted per block in ONE
% compiled call (histc, column-wise). Code 4*(a<b)+2*(b<c)+(a<c) takes the 6
% values {0,2,3,4,5,7}; the last two samples (no pattern) get 255 and are not
% counted. Pattern order is irrelevant for permutation entropy.
a = xe(1:end-2); b = xe(2:end-1); c = xe(3:end);
code = [uint8(a < b) * 4 + uint8(b < c) * 2 + uint8(a < c); 255; 255];
PE = histc(single(reshape(code(keep), B, nBlk)), [0 2 3 4 5 7], 1);
end


function c = lzc_blocks(Xb, stride, useMex)
[B, nBlk] = size(Xb);
idx = 1:stride:nBlk;
Bin = Xb(:, idx) > median(Xb(:, idx), 1);
if useMex, cc = lz76_mex(Bin); else, cc = lz_vec(Bin); end   % identical results
c = repelem(cc, stride); c = c(1:nBlk);            % skipped blocks take the preceding computed value
c = c * log2(B) / B;
end


function c = lz_vec(Bin)
% LZ76 (Kaspar & Schuster) complexity of every column of a logical matrix, vectorized
% across columns; identical state machine to the scalar algorithm.
[n, m] = size(Bin);
c = ones(1, m); l = ones(1, m); i = zeros(1, m); k = ones(1, m); kmax = ones(1, m);
act = 1:m; off = (0:m-1) * n; alive = true(1, m);
while ~isempty(act)
    eq = Bin(i(act) + k(act) + off(act)) == Bin(l(act) + k(act) + off(act));
    a1 = act(eq);                                   % match: extend
    k(a1) = k(a1) + 1;
    fin1 = a1(l(a1) + k(a1) > n);
    c(fin1) = c(fin1) + 1;
    a0 = act(~eq);                                  % mismatch
    kmax(a0) = max(kmax(a0), k(a0));
    i(a0) = i(a0) + 1;
    e = a0(i(a0) == l(a0));                         % component finished
    c(e) = c(e) + 1; l(e) = l(e) + kmax(e);
    fin2 = e(l(e) + 1 > n);
    rst = e(l(e) + 1 <= n);
    i(rst) = 0; k(rst) = 1; kmax(rst) = 1;
    ne = a0(i(a0) ~= l(a0)); k(ne) = 1;
    alive([fin1 fin2]) = false;
    act = act(alive(act));
end
end


function D = hfd_blocks(Xb, kmax)
% Higuchi fractal dimension of every column, vectorized over blocks
N = size(Xb, 1);
L = zeros(kmax, size(Xb, 2));
for k = 1:kmax
    Lk = 0;
    for m = 1:k
        idx = m:k:N; nI = numel(idx) - 1;
        Lk = Lk + sum(abs(diff(Xb(idx, :), 1, 1)), 1) * ((N - 1) / (nI * k)) / k;
    end
    L(k, :) = Lk / k;
end
lk = log(1 ./ (1:kmax))'; lk = lk - mean(lk);
lL = log(max(L, realmin)); lL = lL - mean(lL, 1);
D = (lk' * lL) / sum(lk.^2);
end


function Fm = stats_to_features(A, n, nb, C, F)
% returns nFeat x nCols (order must match feature_names)
B = A.BB;
mu = B.S1/n; ex2 = B.S2/n; ex3 = B.S3/n; ex4 = B.S4/n;
v  = ex2 - mu.^2; v(v <= 0) = NaN;
m3 = ex3 - 3*mu.*ex2 + 2*mu.^3;
m4 = ex4 - 4*mu.*ex3 + 6*mu.^2.*ex2 - 3*mu.^4;
vd = B.Sd2/n; vdd = B.Sdd2/n;
mob  = sqrt(vd ./ v);
comp = sqrt(vdd ./ vd) ./ mob;
pe   = B.PE ./ sum(B.PE, 1);
PEbb = -sum(pe .* log(pe + (pe == 0)), 1) / log(6);
BBf = [log10(v); mob; comp; m3 ./ v.^1.5; m4 ./ v.^2; log10(B.Sabs/n); B.Szc/n*C.FS; PEbb; A.LZC/nb; A.HFD/nb];
% ---- spectral ----
P  = A.PSD / nb;
Pk = max(P(F.keep, :), realmin); fk = F.psdF(F.keep);
pn = Pk ./ sum(Pk, 1);
SpecEnt = -sum(pn .* log(pn), 1) / log(numel(fk));
[~, iSEF] = max(cumsum(pn, 1) >= 0.95, [], 1);
SEF  = fk(iSEF)';
Cent = fk' * pn;
s1 = fk >= C.APER_FIT_HZ(1) & fk <= C.APER_FIT_HZ(2);
b1 = [ones(sum(s1),1) log10(fk(s1))] \ log10(Pk(s1, :));
s2 = fk >= C.SLOPE_HI_HZ(1) & fk <= C.SLOPE_HI_HZ(2);
b2 = [ones(sum(s2),1) log10(fk(s2))] \ log10(Pk(s2, :));
bp = A.BandP / n;
logBP = log10(max(bp, realmin));
relBP = bp ./ sum(bp, 1);
SPf = [logBP; relBP; SpecEnt; SEF; Cent; -b1(2,:); b1(1,:); b2(2,:)];
% ---- per-band complexity ----
nB = size(C.BANDS, 1);
mobB  = sqrt((A.BandSd2/n) ./ bp);
compB = sqrt((A.BandSdd2/n) ./ (A.BandSd2/n)) ./ mobB;
cnt = reshape(A.BandPE, 6, nB, []);
pb  = cnt ./ sum(cnt, 1);
PEB = reshape(-sum(pb .* log(pb + (pb == 0)), 1) / log(6), nB, []);
Fm = [BBf; SPf; mobB; compB; PEB];
Fm(~isfinite(Fm)) = NaN;
end


function names = feature_names(C)
bn = C.BAND_NAMES;
names = {'BB_logVar','BB_HjorthMob','BB_HjorthComp','BB_Skew','BB_Kurt','BB_logLineLen', ...
         'BB_ZCR','BB_PermEnt','BB_LZC','BB_HFD'};
names = [names, strcat('SP_logBP_', bn), strcat('SP_relBP_', bn), ...
         {'SP_SpecEnt','SP_SEF95','SP_Centroid','SP_AperExp','SP_AperOffset','SP_Slope30_45'}, ...
         strcat('BC_HjorthMob_', bn), strcat('BC_HjorthComp_', bn), strcat('BC_PermEnt_', bn)];
sc = {'32_64Hz','16_32Hz','8_16Hz','4_8Hz','2_4Hz','1_2Hz','0p5_1Hz'};
ssNames = [{'SS_Cumulant1','SS_Cumulant2','SS_Cumulant3'}, strcat('SS_logMeanW_', sc), ...
           strcat('SS_logRelE_', sc), strcat('SS_logStdW_', sc)];
end


function s = fmt_dur(sec)
if ~isfinite(sec), s = '--'; return; end
h = floor(sec / 3600); m = floor(mod(sec, 3600) / 60);
s = sprintf('%dh%02dm', h, m);
end



%% ===================== VERBATIM FROM S02 =====================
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



%% ===================== VERBATIM FROM S03 =====================
function alpha = hmm_forward(E, A, p0)
[T, K] = size(E); E(~all(isfinite(E), 2), :) = 1;
alpha = zeros(T, K); a = p0(:)' .* E(1, :); a = a / sum(a); alpha(1, :) = a;
for t = 2:T
    a = (a * A) .* E(t, :); s = sum(a);
    if s <= 0, a = ones(1, K) / K; else, a = a / s; end
    alpha(t, :) = a;
end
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



%% ===================== VERBATIM FROM S04 =====================
function ci = boot_ci(x, B, rs)
x = x(isfinite(x)); ci = [NaN NaN];
if numel(x) < 2, return; end
bm = mean(x(randi(rs, numel(x), numel(x), B)), 1); ci = prctile(bm, [2.5 97.5]);
end


function q = fdr_bh(p)
q = nan(size(p)); ok = isfinite(p); pv = p(ok); n = numel(pv);
if n == 0, return; end
[ps, o] = sort(pv(:)); qs = min(1, flipud(cummin(flipud(ps .* n ./ (1:n)'))));
t = zeros(n, 1); t(o) = qs; q(ok) = t;
end


function R = compare(T, mA, mB, matchVars, mt, family, labA, labB, C, rs)
A = T(mA, :); B = T(mB, :);
kA = A.(matchVars{1}); kB = B.(matchVars{1});
for i = 2:numel(matchVars), kA = kA + "|" + string(A.(matchVars{i})); kB = kB + "|" + string(B.(matchVars{i})); end
[~, ia, ib] = intersect(string(kA), string(kB));
a = A.(mt)(ia); b = B.(mt)(ib); sj = A.Subject(ia);
ok = isfinite(a) & isfinite(b); a = a(ok); b = b(ok); sj = sj(ok); d = a - b;
nS = 0; pS = NaN; pL = NaN; mA_ = NaN; mB_ = NaN; md = NaN; ci = [NaN NaN]; note = "";
if ~isempty(d)
    [gs, us] = findgroups(sj); nS = numel(us);
    dS = splitapply(@mean, d, gs); mA_ = mean(splitapply(@mean, a, gs)); mB_ = mean(splitapply(@mean, b, gs));
    md = mean(dS); ci = boot_ci(dS, C.N_BOOT, rs);
    if nS >= 3
        pS = signrank(dS); within = d - dS(gs);
        if numel(d) <= nS, note = "one session per subject";
        elseif std(within) <= 1e-9 * max(1, mean(abs(d))), note = "no within-subject variation";
        else
            lme = fitlme(table(d, categorical(sj), 'VariableNames', {'d','Subject'}), 'd ~ 1 + (1|Subject)');
            pL = lme.Coefficients.pValue(1);
        end
    else
        note = "fewer than 3 subjects";
    end
end
R = table(string(family), string(mt), string(labA), string(labB), nS, numel(d), mA_, mB_, md, ci(1), ci(2), pS, pL, note, ...
    'VariableNames', {'Family','Metric','A','B','nSubjects','nSessions','MeanA','MeanB','MeanDiff','CI95_lo','CI95_hi','p_signrank','p_LME','LME_Note'});
end


function export_fig(fig, C, name)
set(findall(fig, '-property', 'FontName'), 'FontName', C.FONT);
e = fullfile(C.FIG_DIR, 'emf'); p = fullfile(C.FIG_DIR, 'png');
if ~exist(e, 'dir'), mkdir(e); end
if C.SAVE_PNG && ~exist(p, 'dir'), mkdir(p); end
if ispc, exportgraphics(fig, fullfile(e, [name '.emf']), 'ContentType', 'vector', 'BackgroundColor', 'white');
else, exportgraphics(fig, fullfile(e, [name '.pdf']), 'ContentType', 'vector', 'BackgroundColor', 'white'); end
if C.SAVE_PNG, exportgraphics(fig, fullfile(p, [name '.png']), 'Resolution', C.DPI, 'BackgroundColor', 'white'); end
close(fig);
end


%% ===================== N2+N3 AND FIVE-STAGE METRIC LIBRARY =====================
function R = block_metrics(P, s, tgt, cur, k, C)
% Five-stage agreement + binary N2+N3 (target vs all other stages) for one evaluation block.
% P [n x 5] posterior of the TARGET epoch, s = P(N2)+P(N3), tgt = expert stage of the target
% epoch, cur = expert stage of the current epoch (only used for k > 0: entry/exit forecasts).
nm = C.STAGE_NAMES;
ok = isfinite(tgt) & all(isfinite(P), 2);
P = P(ok, :); s = s(ok); tgt = tgt(ok); cur = cur(ok);
[~, ip] = max(P, [], 2); pred = C.STAGE_CODES(ip)'; if isempty(ip), pred = zeros(0, 1); end
M = metrics(tgt, pred, C.STAGE_CODES, P);
R.N = M.N; R.Acc = M.Acc; R.Kappa5 = M.Kappa; R.MacroF1 = M.MacroF1;
for st = 1:numel(nm)
    R.(['F1_' nm{st}]) = M.DetF1(st); R.(['Sens_' nm{st}]) = M.DetSens(st);
    R.(['Prec_' nm{st}]) = M.DetPrec(st); R.(['AUC_' nm{st}]) = M.DetAUC(st);
end
for a = 1:numel(nm), for b = 1:numel(nm), R.(sprintf('CM_%s_%s', nm{a}, nm{b})) = M.CM(a, b); end, end
y = ismember(tgt, C.TARGET); d = s >= 0.5; dA = ismember(pred, C.TARGET);
R.Prevalence = mean(y);
B = binm(y, d); fb = fieldnames(B);
for i = 1:numel(fb), R.(['N2N3_' fb{i}]) = B.(fb{i}); end
BA = binm(y, dA); R.N2N3_F1_Argmax = BA.F1; R.N2N3_Kappa_Argmax = BA.Kappa;
R.N2N3_AUC = M.DetAUC(6); R.N2N3_PRAUC = avg_prec(s, y);                % DetAUC(6) = AUROC of p(N2)+p(N3) (Script 3 'NREM' set)
R.N2N3_Brier = mean((s - y).^2); R.N2N3_ECE = ece(s, y, C.ECE_BINS);
nd = sum(d);
R.FalseDet_W = NaN; R.FalseDet_N1 = NaN; R.FalseDet_REM = NaN;
if nd > 0, R.FalseDet_W = sum(d & tgt == 0) / nd; R.FalseDet_N1 = sum(d & tgt == 1) / nd; R.FalseDet_REM = sum(d & tgt == 4) / nd; end
R.N2N3_AUC_Entry = NaN; R.N2N3_AUC_Exit = NaN; R.TransitionRate = NaN;
if k > 0
    cN = ismember(cur, C.TARGET); okc = isfinite(cur);
    R.N2N3_AUC_Entry = auroc(s(okc & ~cN), y(okc & ~cN));           % currently not N2+N3: will epoch e+k be N2+N3?
    R.N2N3_AUC_Exit  = auroc(1 - s(okc & cN), ~y(okc & cN));        % currently N2+N3: will epoch e+k leave N2+N3?
    R.TransitionRate = mean(tgt(okc) ~= cur(okc));
end
end

function B = binm(y, d)
y = logical(y(:)); d = logical(d(:)); N = numel(y);
tp = sum(y & d); fp = sum(~y & d); fn = sum(y & ~d); tn = sum(~y & ~d);
B.Sens = tp / (tp + fn); B.Spec = tn / (tn + fp); B.Prec = tp / (tp + fp); B.NPV = tn / (tn + fn);
B.F1 = 2*tp / (2*tp + fp + fn); B.BalAcc = (B.Sens + B.Spec) / 2;
po = (tp + tn) / N; pe = ((tp + fp)*(tp + fn) + (fn + tn)*(fp + tn)) / N^2;
B.Kappa = (po - pe) / max(1 - pe, eps);
den = sqrt((tp + fp)*(tp + fn)*(tn + fp)*(tn + fn)); B.MCC = (tp*tn - fp*fn) / den;
if N == 0, fn_ = fieldnames(B); for i = 1:numel(fn_), B.(fn_{i}) = NaN; end, end
end

function ap = avg_prec(s, y)
% average precision (area under the precision-recall curve), tie-aware
s = s(:); y = logical(y(:)); ok = isfinite(s); s = s(ok); y = y(ok);
nP = sum(y); ap = NaN;
if nP == 0 || nP == numel(y), return; end
[u, ~, g] = unique(-s);                                % descending score groups
pos = accumarray(g, double(y), [numel(u) 1]); tot = accumarray(g, 1, [numel(u) 1]);
tpc = cumsum(pos); nc = cumsum(tot);
ap = sum((tpc ./ nc) .* (pos / nP));
end

function e = ece(s, y, nb)
s = s(:); y = double(y(:)); ok = isfinite(s); s = s(ok); y = y(ok); e = NaN;
if isempty(s), return; end
b = min(floor(s * nb) + 1, nb); e = 0;
for i = 1:nb, m = b == i; if any(m), e = e + abs(mean(y(m)) - mean(s(m))) * sum(m) / numel(s); end, end
end

function R = thr_metrics(s, tgt, th, C)
ok = isfinite(s) & isfinite(tgt); s = s(ok); tgt = tgt(ok);
y = ismember(tgt, C.TARGET); d = s >= th;
B = binm(y, d);
R.Threshold = th; R.Coverage = B.Sens; R.Precision = B.Prec; R.Specificity = B.Spec; R.F1 = B.F1; R.Kappa = B.Kappa;
R.FracDetected = mean(d);
nd = sum(d); R.FalseDet_W = NaN; R.FalseDet_N1 = NaN; R.FalseDet_REM = NaN;
if nd > 0, R.FalseDet_W = sum(d & tgt == 0) / nd; R.FalseDet_N1 = sum(d & tgt == 1) / nd; R.FalseDet_REM = sum(d & tgt == 4) / nd; end
end

function g = gate(s, thOn, thOff, n)
% causal ON/OFF state of an N2+N3 detector with persistence (n consecutive updates) and hysteresis
T = numel(s); g = false(T, 1); st = false; cOn = 0; cOff = 0;
for t = 1:T
    v = s(t);
    if ~isfinite(v), g(t) = st; continue; end
    if v >= thOn, cOn = cOn + 1; else, cOn = 0; end
    if v < thOff, cOff = cOff + 1; else, cOff = 0; end
    if ~st && cOn >= n, st = true; elseif st && cOff >= n, st = false; end
    g(t) = st;
end
end

function [det, lat, already] = first_state(g, tEnd, tau, win, wantOn)
idx = find(tEnd >= tau + win(1) & tEnd <= tau + win(2));
det = false; lat = NaN; already = false;
if isempty(idx), return; end
already = g(idx(1)) == wantOn;
j = find(g(idx) == wantOn, 1);
if ~isempty(j), det = true; lat = tEnd(idx(j)) - tau; end
end

function R = episode_metrics(s, ok, winMask, stEp, tEnd, cur, C)
% bout-level behaviour of the causal N2+N3 gate (k = 0): entry / exit latency vs the scored
% boundary (negative = before), false switch-ons per hour outside N2+N3, ON time in W / N1 / REM.
g = gate(s, C.GATE_THR_ON, C.GATE_THR_OFF, C.GATE_CONSEC);
stEp = stEp(:); isT = ismember(stEp, C.TARGET); val = isfinite(stEp);
dd = diff([0; isT & val; 0]); st = find(dd == 1); en = find(dd == -1) - 1;
keep = (en - st + 1) >= C.MIN_BOUT_EPOCHS; st = st(keep); en = en(keep);
eW = ceil(tEnd / C.EPOCH_SEC); inR = eW >= 1 & eW <= numel(stEp);
epIn = false(numel(stEp), 1); epIn(unique(eW(inR & winMask))) = true;
eL = []; eD = []; eA = []; xL = []; xD = []; xT = [];
for b = 1:numel(st)
    if st(b) > 1 && val(st(b) - 1) && ~isT(st(b) - 1) && epIn(st(b))
        [d0, l0, a0] = first_state(g, tEnd, (st(b) - 1) * C.EPOCH_SEC, C.ENTRY_SEARCH_SEC, true);
        eD(end+1) = d0; eL(end+1) = l0; eA(end+1) = a0; %#ok<AGROW>
    end
    if en(b) < numel(stEp) && val(en(b) + 1) && ~isT(en(b) + 1) && epIn(en(b))
        [d0, l0] = first_state(g, tEnd, en(b) * C.EPOCH_SEC, C.EXIT_SEARCH_SEC, false);
        xD(end+1) = d0; xL(end+1) = l0; xT(end+1) = stEp(en(b) + 1); %#ok<AGROW>
    end
end
md = @(v) median(v(isfinite(v)));
R.nEntry = numel(eD); R.EntryDetRate = mean(eD); R.EntryLatMedianSec = md(eL); R.EntryAlreadyOnFrac = mean(eA);
R.nExit = numel(xD); R.ExitDetRate = mean(xD); R.ExitLatMedianSec = md(xL);
R.ExitLatMedian_toW = md(xL(xT == 0)); R.ExitLatMedian_toN1 = md(xL(xT == 1)); R.ExitLatMedian_toREM = md(xL(xT == 4));
if isempty(eD), R.EntryDetRate = NaN; R.EntryLatMedianSec = NaN; R.EntryAlreadyOnFrac = NaN; end
if isempty(xD), R.ExitDetRate = NaN; R.ExitLatMedianSec = NaN; end
for f = {'ExitLatMedian_toW','ExitLatMedian_toN1','ExitLatMedian_toREM'}, if isempty(R.(f{1})), R.(f{1}) = NaN; end, end
if isempty(R.EntryLatMedianSec), R.EntryLatMedianSec = NaN; end
if isempty(R.ExitLatMedianSec), R.ExitLatMedianSec = NaN; end
hr = @(m) sum(m) * C.BLOCK_SEC / 3600;
curB = ismember(cur, C.TARGET); fin = isfinite(cur);
mNon = ok & winMask & fin & ~curB; mAll = ok & winMask & fin;
rise = [false; g(2:end) & ~g(1:end-1)];
sw = [false; g(2:end) ~= g(1:end-1)]; esw = [false; curB(2:end) ~= curB(1:end-1)];
R.FalseOnPerHour = sum(rise & mNon) / max(hr(mNon), eps);
R.OnFrac_W = mean(g(mAll & cur == 0)); R.OnFrac_N1 = mean(g(mAll & cur == 1)); R.OnFrac_REM = mean(g(mAll & cur == 4));
R.OnFrac_N2N3 = mean(g(mAll & curB));
R.SwitchesPerHour = sum(sw & mAll) / max(hr(mAll), eps); R.ExpertSwitchesPerHour = sum(esw & mAll) / max(hr(mAll), eps);
end

function out = add_meta(R, meta, unit, ucls, method, k, win, tm)
out = struct('Subject', string(meta.Subject), 'DateTag', string(meta.DateTag), 'SessionType', string(meta.SessionType), ...
    'Unit', string(unit), 'UnitClass', string(ucls), 'Method', string(method), 'HorizonEpochs', k, ...
    'Window', string(win), 'Timing', string(tm));
if isfield(meta, 'Extra')
    fx = fieldnames(meta.Extra); for i = 1:numel(fx), out.(fx{i}) = meta.Extra.(fx{i}); end
end
fn = fieldnames(R); for i = 1:numel(fn), out.(fn{i}) = R.(fn{i}); end
end

function T = rows_to_table(rows)
if isempty(rows), T = table(); return; end
T = struct2table(vertcat(rows{:}), 'AsArray', true);
end

function SUB = subject_mean(T, keys, vars)
% session rows -> subject means (sessions averaged within subject; NaN ignored)
[G, SUB] = findgroups(T(:, keys));
SUB.nSessions = splitapply(@numel, T.(vars{1}), G);
for v = vars(:)', SUB.(v{1}) = splitapply(@(x) mean(x, 'omitnan'), T.(v{1}), G); end
end

function SM = summarize(SUB, keys, vars, C, rs)
% subject table -> group mean + bootstrap 95% CI across subjects
[G, SM] = findgroups(SUB(:, keys));
SM.nSubjects = splitapply(@numel, SUB.(vars{1}), G);
for v = vars(:)'
    SM.([v{1} '_Mean']) = splitapply(@(x) mean(x, 'omitnan'), SUB.(v{1}), G);
    ci = nan(height(SM), 2);
    for k = 1:height(SM), ci(k, :) = boot_ci(SUB.(v{1})(G == k), C.N_BOOT, rs); end
    SM.([v{1} '_CIlo']) = ci(:, 1); SM.([v{1} '_CIhi']) = ci(:, 2);
end
end

function STAT = fdr_table(ST, groupVars)
STAT = vertcat(ST{:});
STAT.q_FDR_signrank = nan(height(STAT), 1); STAT.q_FDR_LME = nan(height(STAT), 1);
gF = findgroups(STAT(:, groupVars));
for k = 1:max(gF)
    r = gF == k;
    STAT.q_FDR_signrank(r) = fdr_bh(STAT.p_signrank(r));
    STAT.q_FDR_LME(r) = fdr_bh(STAT.p_LME(r));
end
end

%% ===================== PROGRESS REPORTING =====================
function q = progress_start(N, label, usePar)
% progress for a loop of N jobs: one line per finished job with elapsed time and ETA.
% Parallel loops: q is a DataQueue, workers call send(q, msg). Serial loops: call progress_tick(msg).
progress_tick('init', N, label); q = [];
if usePar && N > 1, q = parallel.pool.DataQueue; afterEach(q, @progress_tick); end
end

function progress_tick(msg, N, label)
persistent nTot nDone t0 lab
if strcmp(msg, 'init'), nTot = N; nDone = 0; t0 = tic; lab = label; fprintf('%s: %d job(s)\n', lab, nTot); return; end
nDone = nDone + 1; el = toc(t0);
fprintf('  %s %d/%d  %-34s | elapsed %s | ETA %s\n', lab, nDone, nTot, msg, fmt_dur(el), fmt_dur(el / nDone * (nTot - nDone)));
end