%% S08_ANPHY_LOSO_Staging_Forecast_Statistics.m
% Healthy cohort: real-time staging, forecasting and simulated stimulation
% control from scalp EEG, leave-one-participant-out, for each S07 reference.
%   Same chain as the patient pipeline (84 features, running z-score, scalp
%   forest with region indicators, confidence-weighted montage average,
%   ForwardHMM, one GRU per horizon, Markov, Persistence, NoHistory); no
%   modality dropout (one modality). Online artifact flags freeze the running
%   normalization, drop rows from training and remove channels from the
%   montage average ('online' gate, primary; 'none' for comparison).
%   Evaluation as S05 over the whole recording and the sleep period, for the
%   full montage, the four scalp regions and single electrodes. Statistics:
%   participant means, bootstrap 95% CIs, Wilcoxon signed-rank, BH-FDR.
% INPUT : S07 outputs
% OUTPUT: <OUT_DIR>/ANPHY_External/Models_<Ref>/TrainPool.mat, Posteriors_<Ref>/,
%         Folds_<Ref>/ (fold GRUs and metric rows),
%         Tables/ANPHY_*.csv, Figures/FigA1..A4
% =========================================================================
clear; clc; close all;
CFG = config_study();               % local folders: config_local.m

%% ============================ CONFIGURATION ============================
C.OUT_DIR  = CFG.ANPHY_OUT_DIR;
C.IDX_DIR  = fullfile(C.OUT_DIR, 'Index');
C.TAB_DIR  = fullfile(C.OUT_DIR, 'Tables');
C.FIG_DIR  = fullfile(C.OUT_DIR, 'Figures');
C.REFERENCES = {'Original','FCz'};            % any subset of Script 7 references (first = comparison baseline)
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
C.GATES       = {'none','online'};            % unit aggregation at test time ('online' = primary)
C.PRIMARY_GATE = 'online';
C.SINGLE_CHANNELS = {'FP1','FZ','F3','C3','C4','CZ','PZ','O1','O2','T7'};
C.HORIZONS_EPOCHS = [0 1 2 4];
C.GRU_HIDDEN = 32; C.GRU_EPOCHS = 12; C.GRU_CHUNK_MIN = 30;
C.THRESHOLDS = [0.5 0.6 0.7 0.8 0.9 0.95]; C.ECE_BINS = 10;
C.GATE_THR_ON = 0.5; C.GATE_THR_OFF = 0.5; C.GATE_CONSEC = 3;
C.ENTRY_SEARCH_SEC = [-60 300]; C.EXIT_SEARCH_SEC = [-60 120]; C.MIN_BOUT_EPOCHS = 2;
C.N_BOOT = 2000; C.FONT = 'Times New Roman'; C.DPI = 300; C.SAVE_PNG = true;
USE_PARFOR = true; FORCE_REBUILD = false;

for d = {C.TAB_DIR, C.FIG_DIR}, if ~exist(d{1}, 'dir'), mkdir(d{1}); end, end
hasPCT = USE_PARFOR && ~isempty(ver('parallel')) && license('test', 'Distrib_Computing_Toolbox');
if hasPCT && isempty(gcp('nocreate')), parpool('local'); end
C.RF_OPTS = statset('UseParallel', hasPCT);
set(groot, 'defaultAxesFontName', C.FONT, 'defaultTextFontName', C.FONT, 'defaultLegendFontName', C.FONT);
rs = RandStream('mt19937ar', 'Seed', C.RNG_SEED);
H = C.HORIZONS_EPOCHS;

idxFiles = dir(fullfile(C.IDX_DIR, 'Index_*.mat'));
assert(~isempty(idxFiles), 'Run S07 first.');
SID = erase(string({idxFiles.name}), ["Index_", ".mat"]);
nS = numel(SID);

%% ============================ PER REFERENCE ============================
for r = 1:numel(C.REFERENCES)
    ref = C.REFERENCES{r};
    D.FEAT = fullfile(C.OUT_DIR, ['Features_' ref]); D.MOD = fullfile(C.OUT_DIR, ['Models_' ref]);
    D.POST = fullfile(C.OUT_DIR, ['Posteriors_' ref]); D.FOLD = fullfile(C.OUT_DIR, ['Folds_' ref]);
    for d = {D.MOD, D.POST, D.FOLD}, if ~exist(d{1}, 'dir'), mkdir(d{1}); end, end
    SES = struct('ID', cellstr(SID(:)), 'Idx', cellstr(fullfile(C.IDX_DIR, "Index_" + SID(:) + ".mat")), ...
        'Feat', cellstr(fullfile(D.FEAT, "WinFeat_" + SID(:) + ".mat")), 'Post', cellstr(fullfile(D.POST, "Post_" + SID(:) + ".mat")));
    okS = arrayfun(@(k) isfile(SES(k).Feat), 1:nS); SES = SES(okS);
    fprintf('\n===== Reference %s: %d participants =====\n', ref, numel(SES));
    % ---------- 1) training pool ----------
    poolFile = fullfile(D.MOD, 'TrainPool.mat');
    if isfile(poolFile) && ~FORCE_REBUILD, load(poolFile, 'POOL');
    else
        PO = cell(numel(SES), 1); fPool = @pool_subject; tP = tic;
        if hasPCT, parfor k = 1:numel(SES), PO{k} = fPool(SES(k), C, k); end
        else, for k = 1:numel(SES), PO{k} = pool_subject(SES(k), C, k); end, end
        POOL = [PO{:}]; save(poolFile, 'POOL', '-v7.3', '-nocompression');
        fprintf('  training pool (%.1f min)\n', toc(tP) / 60);
    end
    % ---------- 2) LOSO forests -> posteriors ----------
    for i = 1:numel(SES)
        if isfile(SES(i).Post) && ~FORCE_REBUILD, continue; end
        tr = setdiff(1:numel(SES), i); tF = tic;
        cnt = sum(vertcat(POOL(tr).Counts), 1); Prior = (cnt + 1) / sum(cnt + 1);
        TC = zeros(C.N_STAGES); for k = tr, TC = TC + POOL(k).Trans; end
        A2 = (TC + C.HMM_PSEUDO) ./ sum(TC + C.HMM_PSEUDO, 2);
        X = vertcat(POOL(tr).X); y = vertcat(POOL(tr).y);
        pick = balanced(y, C.STAGE_CODES, C.MAX_TRAIN_ROWS, C.RNG_SEED + i);
        mdl = train_rf(X(pick, :), y(pick), C); clear X y
        predict_subject(SES(i), mdl, Prior, A2, C, hasPCT);
        fprintf('  [%s] forest fold %s (%.1f min)\n', ref, SES(i).ID, toc(tF) / 60);
    end
    % ---------- 3) LOSO GRU + decoders + metrics: (a) all (fold x horizon) GRUs in ONE parfor,
    %             (b) all participants evaluated in ONE parfor (sliced inputs), resumable per participant
    VARS = {'UnitNames','UnitClass','UnitGate','UnitPost','Lab','EvalW','TEnd','Prior','A2','Subject','DateTag', ...
            'SessionType','NightEpochs','SPTEpochs'};
    S = arrayfun(@(k) load(SES(k).Post, VARS{:}), 1:numel(SES)); nP = numel(S); tG = tic;
    outF = arrayfun(@(i) fullfile(D.FOLD, sprintf('Fold_%s.mat', S(i).Subject)), 1:nP, 'UniformOutput', false);
    netF = arrayfun(@(i) fullfile(D.FOLD, sprintf('Nets_%s.mat', S(i).Subject)), 1:nP, 'UniformOutput', false);
    needE = find(cellfun(@(f) FORCE_REBUILD || ~isfile(f), outF));
    needN = needE(cellfun(@(f) FORCE_REBUILD || ~isfile(f), netF(needE)));
    if ~isempty(needN)
        Sg = primary_only(S, "Scalp|" + C.PRIMARY_GATE);        % broadcast: primary posterior only (small)
        [JI, JH] = ndgrid(needN, 1:numel(H)); JI = JI(:); JH = JH(:); NJ = cell(numel(JI), 1); fTr = @train_gru_job_1;
        if hasPCT && numel(JI) > 1, parfor q = 1:numel(JI), NJ{q} = fTr(Sg, JI(q), H(JH(q)), C, 'cpu'); end
        else, for q = 1:numel(JI), NJ{q} = train_gru_job_1(Sg, JI(q), H(JH(q)), C, 'auto'); end, end
        for i = needN, NETS = NJ(JI == i); save(netF{i}, 'NETS'); end %#ok<NASGU>
        fprintf('  [%s] %d GRUs trained (%.1f min)\n', ref, numel(JI), toc(tG) / 60); clear Sg NJ
    end
    if ~isempty(needE)
        NETq = cell(1, numel(needE)); AKq = NETq;
        for q = 1:numel(needE)
            i = needE(q); Qn = load(netF{i}, 'NETS'); NETq{q} = Qn.NETS; tr = setdiff(1:nP, i);
            A30 = trans_matrix(arrayfun(@(k) S(k).Lab(C.EP_BLOCKS:C.EP_BLOCKS:end), tr, 'UniformOutput', false), C.STAGE_CODES, C.HMM_PSEUDO);
            AKq{q} = arrayfun(@(k) A30^k, H, 'UniformOutput', false);
        end
        Sq = S(needE); OUT = cell(1, numel(needE)); fEval = @evaluate_subject;
        if hasPCT && numel(needE) > 1, parfor q = 1:numel(needE), OUT{q} = fEval(Sq(q), NETq{q}, AKq{q}, H, C, ref); end
        else, for q = 1:numel(needE), OUT{q} = evaluate_subject(Sq(q), NETq{q}, AKq{q}, H, C, ref); end, end
        for q = 1:numel(needE), O = OUT{q}; save(outF{needE(q)}, '-struct', 'O', '-v7.3'); end
        fprintf('  [%s] %d participants evaluated (%.1f min)\n', ref, numel(needE), toc(tG) / 60); clear Sq OUT NETq AKq
    end
    clear S POOL
end

%% ============================ ASSEMBLY ============================
M_ = {}; T_ = {}; E_ = {};
for r = 1:numel(C.REFERENCES)
    ff = dir(fullfile(C.OUT_DIR, ['Folds_' C.REFERENCES{r}], 'Fold_*.mat'));
    for f = 1:numel(ff), L = load(fullfile(ff(f).folder, ff(f).name), 'MET', 'THR', 'EPI'); M_{end+1} = L.MET; T_{end+1} = L.THR; E_{end+1} = L.EPI; end %#ok<SAGROW>
end
MET = vertcat(M_{:}); THR = vertcat(T_{:}); EPI = vertcat(E_{:});
writetable(MET, fullfile(C.TAB_DIR, 'ANPHY_Session_Metrics.csv'));
writetable(THR, fullfile(C.TAB_DIR, 'ANPHY_Threshold_Metrics.csv'));
writetable(EPI, fullfile(C.TAB_DIR, 'ANPHY_Episode_Metrics.csv'));
KEYS = {'Subject','Reference','Gate','Unit','UnitClass','Method','HorizonEpochs','Window','Timing'};
MAIN = {'Kappa5','Acc','MacroF1','F1_W','F1_N1','F1_N2','F1_N3','F1_REM','N2N3_AUC','N2N3_PRAUC','N2N3_Sens','N2N3_Spec', ...
        'N2N3_Prec','N2N3_F1','N2N3_Kappa','N2N3_MCC','N2N3_BalAcc','N2N3_Brier','N2N3_ECE','FalseDet_W','FalseDet_N1', ...
        'FalseDet_REM','N2N3_AUC_Entry','N2N3_AUC_Exit','Prevalence'};
SUB = subject_mean(MET, KEYS, MAIN);
writetable(SUB, fullfile(C.TAB_DIR, 'ANPHY_Subject_Metrics.csv'));
writetable(summarize(SUB, KEYS(2:end), MAIN, C, rs), fullfile(C.TAB_DIR, 'ANPHY_Summary.csv'));
EV = {'EntryDetRate','EntryLatMedianSec','ExitDetRate','ExitLatMedianSec','ExitLatMedian_toW','ExitLatMedian_toREM', ...
      'FalseOnPerHour','OnFrac_W','OnFrac_N1','OnFrac_REM','SwitchesPerHour','ExpertSwitchesPerHour'};
ESUB = subject_mean(EPI, KEYS, EV);
writetable(summarize(ESUB, KEYS(2:end), EV, C, rs), fullfile(C.TAB_DIR, 'ANPHY_Episode_Summary.csv'));
TV = {'Coverage','Precision','Specificity','F1','Kappa','FalseDet_W','FalseDet_N1','FalseDet_REM'};
TSUB = subject_mean(THR, [KEYS, {'Threshold'}], TV);
writetable(summarize(TSUB, [KEYS(2:end), {'Threshold'}], TV, C, rs), fullfile(C.TAB_DIR, 'ANPHY_Threshold_Summary.csv'));

%% ============================ STATISTICS ============================
MATCH = {'Subject','DateTag'}; ST = {}; PG = string(C.PRIMARY_GATE);
SM = ["N2N3_AUC","N2N3_PRAUC","N2N3_F1","N2N3_Kappa","N2N3_MCC","Kappa5","MacroF1","F1_N2","F1_N3","F1_REM"];
REFS = string(C.REFERENCES);
for w = ["Whole","SPT"]
    b0 = MET.Window == w & MET.Timing == "Every2s";
    % reference: every other reference vs Original (or vs the first listed)
    for rr = REFS(2:end)
        for me = ["GRU","ForwardHMM"]
            for u = unique(MET.Unit(b0 & MET.Method == me & MET.HorizonEpochs == 0 & MET.Gate == PG), 'stable')'
                b = b0 & MET.Method == me & MET.HorizonEpochs == 0 & MET.Gate == PG & MET.Unit == u;
                for mt = SM
                    ST{end+1} = tag(compare(MET, b & MET.Reference == rr, b & MET.Reference == REFS(1), MATCH, mt, ...
                        "Reference_" + rr + "_vs_" + REFS(1), me + " " + u + " " + rr, me + " " + u + " " + REFS(1), C, rs), w); %#ok<SAGROW>
                end
            end
        end
    end
    for rr = REFS
        b = b0 & MET.Reference == rr & MET.Unit == "Scalp" & MET.HorizonEpochs == 0;
        for me = ["GRU","ForwardHMM"]
            for mt = SM
                ST{end+1} = tag(compare(MET, b & MET.Method == me & MET.Gate == "online", b & MET.Method == me & MET.Gate == "none", MATCH, mt, ...
                    "Gate_online_vs_none", rr + " " + me + " online", rr + " " + me + " none", C, rs), w); %#ok<SAGROW>
                ST{end+1} = tag(compare(MET, b & MET.Method == me & MET.Gate == PG, b & MET.Method == "NoHistory" & MET.Gate == PG, MATCH, mt, ...
                    "History_vs_NoHistory", rr + " " + me, rr + " NoHistory", C, rs), w); %#ok<SAGROW>
            end
            for mt = SM
                ST{end+1} = tag(compare(MET, b & MET.Gate == PG & MET.Method == "GRU", b & MET.Gate == PG & MET.Method == "ForwardHMM", MATCH, mt, ...
                    "Decoder_GRU_vs_HMM", rr + " GRU", rr + " ForwardHMM", C, rs), w); %#ok<SAGROW>
            end
        end
        for k = H(H > 0)
            bk = b0 & MET.Reference == rr & MET.Unit == "Scalp" & MET.Gate == PG & MET.HorizonEpochs == k;
            for mt = ["Kappa5","N2N3_AUC","N2N3_AUC_Entry","N2N3_AUC_Exit","N2N3_F1"]
                ST{end+1} = tag(compare(MET, bk & MET.Method == "GRU", bk & MET.Method == "Markov", MATCH, mt, "Forecast_GRU_vs_Markov", ...
                    sprintf('%s GRU k=%d', rr, k), sprintf('%s Markov k=%d', rr, k), C, rs), w); %#ok<SAGROW>
            end
        end
        bs = b0 & MET.Reference == rr & MET.Method == "ForwardHMM" & MET.HorizonEpochs == 0 & MET.Gate == PG;
        for u = unique(MET.Unit(bs & MET.UnitClass == "Channel"), 'stable')'
            for mt = ["N2N3_AUC","N2N3_F1","Kappa5"]
                ST{end+1} = tag(compare(MET, bs & MET.Unit == u, bs & MET.Unit == "Scalp", MATCH, mt, "SingleChannel_vs_Montage", ...
                    rr + " " + u, rr + " Scalp", C, rs), w); %#ok<SAGROW>
            end
        end
    end
end
STAT = fdr_table(ST, {'Family','Window','Metric'});
writetable(STAT, fullfile(C.TAB_DIR, 'ANPHY_Statistics.csv'));

%% ============================ FIGURES ============================
selS = @(T, rr, me, k, w) T.Reference == rr & T.Method == me & T.HorizonEpochs == k & T.Window == w & ...
    T.Timing == "Every2s" & T.Gate == PG & T.Unit == "Scalp";
% ---- Fig A1: reference comparison, paired per participant (GRU, current epoch) ----
MA = ["Kappa5","MacroF1","N2N3_AUC","N2N3_PRAUC","N2N3_F1","F1_N3","F1_REM"];
fig = figure('Color', 'w', 'Units', 'inches', 'Position', [1 1 15 3.8]);
tl = tiledlayout(1, numel(MA), 'TileSpacing', 'compact');
for m = 1:numel(MA)
    ax = nexttile(tl); hold(ax, 'on');
    V = nan(numel(SID), numel(REFS));
    for rr = 1:numel(REFS)
        T1 = SUB(selS(SUB, REFS(rr), "GRU", 0, "Whole"), :);
        [tf, loc] = ismember(SID, T1.Subject); V(tf, rr) = T1.(MA(m))(loc(tf));
    end
    plot(ax, 1:numel(REFS), V', '-', 'Color', [0.7 0.7 0.7 0.6]);
    for rr = 1:numel(REFS)
        v = V(:, rr); v = v(isfinite(v)); if isempty(v), continue; end
        ci = boot_ci(v, C.N_BOOT, rs);
        errorbar(ax, rr, mean(v), mean(v) - ci(1), ci(2) - mean(v), 'o', 'Color', 'k', 'MarkerFaceColor', [0.13 0.47 0.71], 'LineWidth', 1.5);
    end
    set(ax, 'XTick', 1:numel(REFS), 'XTickLabel', REFS, 'XLim', [0.5 numel(REFS) + 0.5]); box(ax, 'off');
    title(ax, strrep(MA(m), '_', ' '));
end
export_fig(fig, C, 'FigA1_Reference_Comparison');

% ---- Fig A2: single electrodes vs full montage (ForwardHMM, current epoch) ----
fig = figure('Color', 'w', 'Units', 'inches', 'Position', [1 1 12 4.5]);
tl = tiledlayout(1, 2, 'TileSpacing', 'compact');
for mt = ["N2N3_AUC","Kappa5"]
    ax = nexttile(tl); hold(ax, 'on');
    U2 = ["Scalp", string(C.SCALP_REGIONS), "CH_" + string(C.SINGLE_CHANNELS)];
    for rr = 1:numel(REFS)
        b = SUB.Reference == REFS(rr) & SUB.Method == "ForwardHMM" & SUB.HorizonEpochs == 0 & SUB.Window == "Whole" & ...
            SUB.Timing == "Every2s" & SUB.Gate == PG;
        v = arrayfun(@(u) SUB.(mt)(b & SUB.Unit == u), U2, 'UniformOutput', false);
        cols = lines(numel(REFS));
        h = dot_panel(ax, v, (1:numel(U2)) + 0.25 * (rr - 1.5), cols(rr, :), C, rs);
        if ~isempty(h), h.DisplayName = REFS(rr); end
    end
    set(ax, 'XTick', 1:numel(U2), 'XTickLabel', strrep(erase(U2, ["Scalp_", "CH_"]), '_', ' '), 'XTickLabelRotation', 40, 'XLim', [0.4 numel(U2) + 0.6]);
    box(ax, 'off'); title(ax, strrep(mt, '_', ' ') + " (online gate)"); legend(ax, 'Location', 'southwest', 'Box', 'off');
end
export_fig(fig, C, 'FigA2_Single_Electrodes');

% ---- Fig A3: forecasting vs horizon ----
MT3 = ["Kappa5","N2N3_AUC","N2N3_AUC_Entry","N2N3_AUC_Exit"];
MCOL = struct('GRU', [0.13 0.47 0.71], 'Markov', [0.84 0.45 0.16], 'Persistence', [0.5 0.5 0.5]);
fig = figure('Color', 'w', 'Units', 'inches', 'Position', [1 1 13 3.2 * numel(REFS)]);
tl = tiledlayout(numel(REFS), numel(MT3), 'TileSpacing', 'compact');
for rr = 1:numel(REFS)
    for m = 1:numel(MT3)
        ax = nexttile(tl); hold(ax, 'on');
        for me = ["GRU","Markov","Persistence"]
            mu = nan(1, numel(H)); lo = mu; hi = mu;
            for h = 1:numel(H)
                if H(h) == 0 && me ~= "GRU", continue; end
                v = SUB.(MT3(m))(selS(SUB, REFS(rr), me, H(h), "Whole")); v = v(isfinite(v));
                if isempty(v), continue; end
                mu(h) = mean(v); ci = boot_ci(v, C.N_BOOT, rs); lo(h) = ci(1); hi(h) = ci(2);
            end
            errorbar(ax, H, mu, mu - lo, hi - mu, '-o', 'Color', MCOL.(me), 'MarkerFaceColor', MCOL.(me), 'LineWidth', 1.2, 'CapSize', 3);
        end
        set(ax, 'XTick', H); box(ax, 'off'); title(ax, REFS(rr) + ": " + strrep(MT3(m), '_', ' '));
        if rr == numel(REFS), xlabel(ax, 'k (epochs ahead)'); end
    end
end
lg = legend(ax, {'GRU','Markov','Persistence'}, 'Orientation', 'horizontal', 'Box', 'off'); lg.Layout.Tile = 'south';
export_fig(fig, C, 'FigA3_Forecast');

% ---- Fig A4: value of online gating and of previous epochs (scalp montage, current epoch) ----
fig = figure('Color', 'w', 'Units', 'inches', 'Position', [1 1 12 4]);
tl = tiledlayout(1, 3, 'TileSpacing', 'compact');
ARMS = {"NoHistory", PG; "ForwardHMM", "none"; "ForwardHMM", PG; "GRU", "none"; "GRU", PG};
for mt = ["Kappa5","N2N3_AUC","N2N3_F1"]
    ax = nexttile(tl); hold(ax, 'on'); xl = strings(0); x = 0;
    for rr = 1:numel(REFS)
        for a = 1:size(ARMS, 1)
            x = x + 1;
            v = SUB.(mt)(SUB.Reference == REFS(rr) & SUB.Method == ARMS{a, 1} & SUB.HorizonEpochs == 0 & SUB.Window == "Whole" & ...
                SUB.Timing == "Every2s" & SUB.Gate == ARMS{a, 2} & SUB.Unit == "Scalp");
            dot_panel(ax, {v}, x, ifelse(ARMS{a, 2} == PG, [0.13 0.47 0.71], [0.6 0.6 0.6]), C, rs);
            xl(end+1) = REFS(rr) + " " + ARMS{a, 1} + " (" + ARMS{a, 2} + ")"; %#ok<SAGROW>
        end
    end
    set(ax, 'XTick', 1:x, 'XTickLabel', xl, 'XTickLabelRotation', 50, 'XLim', [0.4 x + 0.6]); box(ax, 'off');
    title(ax, strrep(mt, '_', ' '));
end
export_fig(fig, C, 'FigA4_Gating_and_History');

fprintf('\nScalp montage, GRU, current epoch, every 2 s, whole night (participant means):\n');
for rr = REFS
    b = selS(SUB, rr, "GRU", 0, "Whole");
    fprintf('  %-14s kappa5 %.3f | macroF1 %.3f | N2+N3 AUC %.3f PRAUC %.3f F1 %.3f kappa %.3f | N3 F1 %.3f | REM F1 %.3f (n = %d)\n', rr, ...
        mean(SUB.Kappa5(b), 'omitnan'), mean(SUB.MacroF1(b), 'omitnan'), mean(SUB.N2N3_AUC(b), 'omitnan'), mean(SUB.N2N3_PRAUC(b), 'omitnan'), ...
        mean(SUB.N2N3_F1(b), 'omitnan'), mean(SUB.N2N3_Kappa(b), 'omitnan'), mean(SUB.F1_N3(b), 'omitnan'), mean(SUB.F1_REM(b), 'omitnan'), sum(b));
end
fprintf('S08 complete.\n');

%% ============================ LOCAL FUNCTIONS ============================
function out = ifelse(c, a, b)
if c, out = a; else, out = b; end
end

function R = tag(R, w)
R.Window = repmat(string(w), height(R), 1);
end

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

function P = pool_subject(Sk, C, seed)
W = window_info_anphy(Sk, C);
Q = load(Sk.Feat, 'Channels', 'ArtOnline'); CH = Q.Channels; AO = Q.ArtOnline;
rs = RandStream('mt19937ar', 'Seed', C.RNG_SEED + seed);
per = ceil(C.POOL_PER_CLASS / max(1, height(CH)));
Xs = {}; ys = {};
for c = 1:height(CH)
    Z = load_channel_anphy(Sk.Feat, char(CH.VarName(c)), upd_mask(W, AO(:, c), C), W.CalibN, C);
    elig = W.Eval; if strcmp(C.TRAIN_ROWS, 'online'), elig = elig & ~AO(:, c); end
    ind = region_ind(CH(c, :), C);
    for s = C.STAGE_CODES
        bk = find(elig & W.Lab == s);
        if isempty(bk), continue; end
        bk = bk(randperm(rs, numel(bk), min(numel(bk), per)));
        Xs{end+1} = [Z(bk, :), repmat(ind, numel(bk), 1)]; %#ok<AGROW>
        ys{end+1} = repmat(s, numel(bk), 1);               %#ok<AGROW>
    end
end
P.X = vertcat(Xs{:}); P.y = vertcat(ys{:});
P.Counts = arrayfun(@(s) sum(W.Lab(W.Eval) == s), C.STAGE_CODES);
a = W.Lab(1:end-1); b = W.Lab(2:end); ok = isfinite(a) & isfinite(b);
[~, ia] = ismember(a(ok), C.STAGE_CODES); [~, ib] = ismember(b(ok), C.STAGE_CODES);
P.Trans = accumarray([ia ib], 1, [C.N_STAGES C.N_STAGES]);
end

function predict_subject(Sk, mdl, Prior, A2, C, usePar)
W = window_info_anphy(Sk, C);
Q = load(Sk.Feat, 'Channels', 'ArtOnline'); CH = Q.Channels; AO = Q.ArtOnline;
nB = W.nBlk; K = C.N_STAGES; nC = height(CH); Pc = cell(nC, 1); ff = Sk.Feat; fCh = @chan_post;
if usePar, parfor c = 1:nC, Pc{c} = fCh(ff, CH(c, :), AO(:, c), mdl, W, C); end
else, for c = 1:nC, Pc{c} = chan_post(ff, CH(c, :), AO(:, c), mdl, W, C); end, end
G = struct('none', true(nB, nC), 'online', ~AO);
SPEC = cell(0, 4);                                        % name, class, gate, channel indices
for g = string(C.GATES), SPEC(end+1, :) = {"Scalp", "Montage", g, 1:nC}; end %#ok<AGROW>
for rg = string(C.SCALP_REGIONS), ix = find(CH.ScalpRegion == rg); if ~isempty(ix), SPEC(end+1, :) = {rg, "Region", "online", ix}; end, end %#ok<AGROW>
for sc = string(C.SINGLE_CHANNELS), ix = find(CH.Label == sc, 1); if ~isempty(ix), SPEC(end+1, :) = {"CH_" + sc, "Channel", "online", ix}; end, end %#ok<AGROW>
nU = size(SPEC, 1); UnitNames = strings(1, nU); UnitClass = UnitNames; UnitGate = UnitNames; UP = cell(1, nU);
for u = 1:nU
    sWP = zeros(nB, K); sW = zeros(nB, 1); gm = G.(char(SPEC{u, 3}));
    for j = SPEC{u, 4}(:)'
        p = double(Pc{j}); w = (1 - (-sum(p .* log(max(p, 1e-12)), 2) / log(K)) + 1e-3) .* double(gm(:, j));
        sWP = sWP + p .* w; sW = sW + w;
    end
    Uu = sWP ./ sW; Uu(sW <= 0, :) = 1 / K;               % nothing usable -> no evidence
    UnitNames(u) = SPEC{u, 1}; UnitClass(u) = SPEC{u, 2}; UnitGate(u) = SPEC{u, 3}; UP{u} = single(Uu);
end
UnitPost = cat(3, UP{:}); Lab = W.Lab; EvalW = W.Eval; TEnd = W.TEnd; %#ok<NASGU>
Subject = W.Subject; DateTag = "Night1"; SessionType = "FullNight"; NightEpochs = W.NightEpochs; SPTEpochs = W.SPTEpochs; %#ok<NASGU>
save(Sk.Post, 'UnitNames', 'UnitClass', 'UnitGate', 'UnitPost', 'Lab', 'EvalW', 'TEnd', 'Prior', 'A2', 'Subject', ...
    'DateTag', 'SessionType', 'NightEpochs', 'SPTEpochs', '-v7.3', '-nocompression');
end

function p = chan_post(ff, CHrow, artOn, mdl, W, C)
Z = load_channel_anphy(ff, char(CHrow.VarName), upd_mask(W, artOn, C), W.CalibN, C);
[~, p] = predict(mdl, [Z, repmat(region_ind(CHrow, C), W.nBlk, 1)]);
p = single(p);
end

function X = gru_inputs_1(Sk, unitIdx, C)
[~, phase] = epoch_grid(Sk, C);
X = [double(Sk.UnitPost(:, :, unitIdx))'; phase' / C.EPOCH_SEC; Sk.TEnd' / 36000];
end

function Sg = primary_only(S, unitName)
% minimal copy for GRU training: the primary unit's posterior, labels, times
Sg = struct('Subject', {S.Subject}, 'Lab', {S.Lab}, 'TEnd', {S.TEnd}, 'UnitPost', []);
for k = 1:numel(S)
    u = find(S(k).UnitNames + "|" + S(k).UnitGate == unitName, 1);
    if ~isempty(u), Sg(k).UnitPost = S(k).UnitPost(:, :, u); end
end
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

function O = evaluate_subject(Ss, NETS, Ak, H, C, ref)
[eW, phase, stEp] = epoch_grid(Ss, C);
cur = nan(numel(eW), 1); okE = eW <= numel(stEp); cur(okE) = stEp(eW(okE));
spt = eW >= Ss.SPTEpochs(1) & eW <= Ss.SPTEpochs(2);
WIN = struct('Name', {"Whole", "SPT"}, 'Mask', {true(numel(eW), 1), spt});
MET = {}; THR = {}; EPI = {};
[tgt0, ok0] = target(stEp, eW, cur, Ss.EvalW, 0);
for u = 1:numel(Ss.UnitNames)
    E = double(Ss.UnitPost(:, :, u));
    alpha = hmm_forward(E, Ss.A2, Ss.Prior);
    meta = struct('Subject', Ss.Subject, 'DateTag', Ss.DateTag, 'SessionType', Ss.SessionType, ...
        'Extra', struct('Reference', string(ref), 'Gate', Ss.UnitGate(u)));
    if Ss.UnitClass(u) ~= "Montage"                           % regions / single electrodes: online HMM nowcast
        [MET, THR, EPI] = score_all(MET, THR, EPI, meta, Ss.UnitNames(u), Ss.UnitClass(u), "ForwardHMM", 0, alpha, ...
            tgt0, cur, ok0, phase, WIN, stEp, Ss.TEnd, C, false);
        continue
    end
    Xm = gru_inputs_1(Ss, u, C); prim = Ss.UnitGate(u) == string(C.PRIMARY_GATE);
    for h = 1:numel(H)
        Pg = gru_predict(NETS{h}, Xm, C);
        [tgt, ok] = target(stEp, eW, cur, Ss.EvalW, H(h));
        if H(h) == 0, cand = {"NoHistory", no_history(E, Ss.Prior); "ForwardHMM", alpha; "GRU", Pg};
        else,         cand = {"Markov", alpha * Ak{h}; "Persistence", alpha; "GRU", Pg}; end
        for c = 1:size(cand, 1)
            [MET, THR, EPI] = score_all(MET, THR, EPI, meta, Ss.UnitNames(u), Ss.UnitClass(u), cand{c, 1}, H(h), cand{c, 2}, ...
                tgt, cur, ok, phase, WIN, stEp, Ss.TEnd, C, prim);
        end
    end
end
O.MET = rows_to_table(MET); O.THR = rows_to_table(THR); O.EPI = rows_to_table(EPI);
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

%% ===================== VERBATIM FROM S02 =====================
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


function [eW, phase, stEp] = epoch_grid(Sk, C)
% eW: epoch containing each 2-s update; phase: seconds elapsed in it (2..30);
% stEp: expert-scored stage per epoch (NaN = invalid)
eW = ceil(Sk.TEnd / C.EPOCH_SEC);
phase = Sk.TEnd - (eW - 1) * C.EPOCH_SEC;
stEp = Sk.Lab(C.EP_BLOCKS:C.EP_BLOCKS:end);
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


function h = dot_panel(ax, vals, x, col, C, rs)
h = gobjects(0);
for u = 1:numel(vals)
    v = vals{u}(isfinite(vals{u}));
    if isempty(v), continue; end
    scatter(ax, x(u) + 0.04*randn(rs, numel(v), 1), v, 14, col, 'filled', 'MarkerFaceAlpha', 0.45, 'HandleVisibility', 'off');
    ci = boot_ci(v, C.N_BOOT, rs);
    if all(isfinite(ci)), plot(ax, [x(u) x(u)], ci, '-', 'Color', col, 'LineWidth', 1.5, 'HandleVisibility', 'off'); end
    hm = plot(ax, x(u), mean(v), 'o', 'MarkerFaceColor', col, 'MarkerEdgeColor', 'k', 'MarkerSize', 7);
    if isempty(h), h = hm; else, set(hm, 'HandleVisibility', 'off'); end
end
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
