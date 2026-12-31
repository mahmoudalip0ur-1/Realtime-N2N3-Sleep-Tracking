%% S05_N2N3_and_FiveStage_Performance.m
% Main patient results: N2+N3 detection, five-stage agreement, forecasting
% and simulated stimulation control, from the S02 posteriors and the GRUs
% saved by S03 (no model is retrained).
%   Units: the seven modality combinations (plus the other S02 units with the
%   ForwardHMM). Decoders: NoHistory (current window x training prior),
%   ForwardHMM and GRU at k = 0; GRU, Markov and Persistence at k >= 1.
%   Windows: whole recording and nocturnal window; decisions every 2 s and at
%   epoch end.
%   Metrics: five-stage accuracy, kappa, macro-F1, per-stage F1, confusion
%   counts; N2+N3 ROC-AUC, PR-AUC, sensitivity, specificity, precision, F1,
%   kappa, MCC, Brier score, ECE and false-detection composition; entry/exit
%   forecast AUC; precision and coverage across thresholds; control rule (ON
%   after 3 consecutive updates >= 0.5, OFF after 3 < 0.5): activation and
%   deactivation timing, false switch-ons, time ON per stage.
%   Statistics: subject means, bootstrap 95% CIs, Wilcoxon signed-rank,
%   session-level LME when identifiable, BH-FDR within family x window x metric.
% OUTPUT: <OUT_DIR>/N2N3_Evaluation/ (resumable per session)
%         Tables/N2N3_{Session_Metrics,Subject_Metrics,Summary,
%         Threshold_Metrics,Episode_Metrics,Statistics}.csv; Figures/N2N3/FigN1..N5
% =========================================================================
clear; clc; close all;
CFG = config_study();               % local folders: config_local.m

%% ============================ CONFIGURATION ============================
C.OUT_DIR   = CFG.OUT_DIR;
C.POST_DIR  = fullfile(C.OUT_DIR, 'Causal_Posteriors_LOSO');
C.FC_DIR    = fullfile(C.OUT_DIR, 'Fusion_Forecast_LOSO');
C.EV_DIR    = fullfile(C.OUT_DIR, 'N2N3_Evaluation');
C.TAB_DIR   = fullfile(C.OUT_DIR, 'Tables');
C.FIG_DIR   = fullfile(C.OUT_DIR, 'Figures', 'N2N3');
C.STAGE_CODES = [0 1 2 3 4]; C.STAGE_NAMES = {'W','N1','N2','N3','REM'}; C.N_STAGES = 5;
C.TARGET    = [2 3];                 % N2+N3
C.EPOCH_SEC = 30; C.BLOCK_SEC = 2; C.EP_BLOCKS = 15;
C.HORIZONS_EPOCHS = [0 1 2 4];       % must equal Script 3 (one saved GRU per horizon)
C.MODS = {'Scalp','MesialTemporal','Thalamus'};
C.AGGREGATION = 'ConfW';             % as Script 3
C.HMM_PSEUDO = 1;
C.THRESHOLDS = [0.5 0.6 0.7 0.8 0.9 0.95];
C.GATE_THR_ON = 0.5; C.GATE_THR_OFF = 0.5; C.GATE_CONSEC = 3;   % same rule as Script 3 latency
C.ENTRY_SEARCH_SEC = [-60 300]; C.EXIT_SEARCH_SEC = [-60 120];
C.MIN_BOUT_EPOCHS = 2;               % N2+N3 bouts of >= 1 min
C.ECE_BINS = 10;
C.EVAL_STRUCTURES = true;            % also every structure / system unit (ForwardHMM, k = 0)
C.THR_FOR_STRUCTURES = false;        % threshold table for structures too (large)
C.NOHISTORY_FOR_STRUCTURES = true;   % no-history baseline for structures too (Fig. S2-type comparison)
C.N_BOOT = 2000; C.RNG_SEED = 7;
C.FONT = 'Times New Roman'; C.DPI = 300; C.SAVE_PNG = true;
USE_PARFOR = true;
FORCE_REBUILD = false;
FULL = "Scalp+MesialTemporal+Thalamus";

for d = {C.EV_DIR, C.TAB_DIR, C.FIG_DIR}, if ~exist(d{1}, 'dir'), mkdir(d{1}); end, end
hasPCT = USE_PARFOR && ~isempty(ver('parallel')) && license('test', 'Distrib_Computing_Toolbox');
if hasPCT && isempty(gcp('nocreate')), parpool('local'); end
set(groot, 'defaultAxesFontName', C.FONT, 'defaultTextFontName', C.FONT, 'defaultLegendFontName', C.FONT);
rs = RandStream('mt19937ar', 'Seed', C.RNG_SEED);
MODS = C.MODS; H = C.HORIZONS_EPOCHS;
COMBOS = {};
for k = 1:numel(MODS)
    cc = nchoosek(1:numel(MODS), k);
    for r = 1:size(cc, 1), COMBOS{end+1} = MODS(cc(r, :)); end %#ok<SAGROW>
end

%% ============================ LOAD POSTERIORS ============================
files = dir(fullfile(C.POST_DIR, 'CausalPost_Sub*.mat'));
assert(~isempty(files), 'Run S02 first.');
fld = ifelse(strcmp(C.AGGREGATION, 'ConfW'), 'UnitPostW', 'UnitPost');
VARS = {'UnitNames','UnitClass',fld,'Lab','EvalW','TEnd','Prior','A2','Subject','DateTag','SessionType','NightEpochs'};
S = arrayfun(@(f) load(fullfile(f.folder, f.name), VARS{:}), files);
if strcmp(fld, 'UnitPostW'), [S.UnitPost] = S.UnitPostW; S = rmfield(S, 'UnitPostW'); end
subjects = unique({S.Subject}, 'stable');
fEval = @evaluate_session;
fprintf('%d sessions, %d subjects.\n', numel(S), numel(subjects));

%% ============================ EVALUATION (saved GRUs; ONE parallel pass over all sessions) ============================
% fold-specific inputs (GRUs, Markov matrices) are prepared on the client and SLICED per session,
% so every worker receives one session and its own fold only; results are saved per session (resumable)
tAll = tic;
evF = arrayfun(@(k) fullfile(C.EV_DIR, sprintf('N2N3_Sub%s_%s.mat', S(k).Subject, S(k).DateTag)), 1:numel(S), 'UniformOutput', false);
todo = find(cellfun(@(f) FORCE_REBUILD || ~isfile(f), evF));
NETq = cell(1, numel(todo)); AKq = NETq;
for i = 1:numel(subjects)
    q = find(strcmp({S(todo).Subject}, subjects{i})); if isempty(q), continue; end
    foldF = fullfile(C.FC_DIR, sprintf('Fold_Sub%s.mat', subjects{i}));
    assert(isfile(foldF), 'Missing %s (run Script 3).', foldF);
    Lf = load(foldF, 'NETS');
    assert(numel(Lf.NETS) == numel(H), 'C.HORIZONS_EPOCHS must match the GRUs saved by Script 3.');
    tr = find(~strcmp({S.Subject}, subjects{i}));
    A30 = trans_matrix(arrayfun(@(k) S(k).Lab(C.EP_BLOCKS:C.EP_BLOCKS:end), tr, 'UniformOutput', false), C.STAGE_CODES, C.HMM_PSEUDO);
    [NETq{q}] = deal(Lf.NETS); [AKq{q}] = deal(arrayfun(@(k) A30^k, H, 'UniformOutput', false));
end
Sq = S(todo); S = rmfield(S, 'UnitPost');                    % workers get sliced copies; free the client
OUT = cell(1, numel(todo)); fprintf('%d session(s) to evaluate.\n', numel(todo));
if hasPCT && numel(todo) > 1
    parfor q = 1:numel(todo), OUT{q} = fEval(Sq(q), NETq{q}, AKq{q}, COMBOS, MODS, H, C); end
else
    for q = 1:numel(todo), OUT{q} = evaluate_session(Sq(q), NETq{q}, AKq{q}, COMBOS, MODS, H, C); end
end
for q = 1:numel(todo), O = OUT{q}; save(evF{todo(q)}, '-struct', 'O', '-v7.3'); end
clear Sq OUT NETq AKq
fprintf('Evaluation: %.1f min.\n', toc(tAll) / 60);

%% ============================ ASSEMBLY ============================
M_ = cell(numel(evF), 1); T_ = M_; E_ = M_;
for f = 1:numel(evF), L = load(evF{f}); M_{f} = L.MET; T_{f} = L.THR; E_{f} = L.EPI; end
MET = vertcat(M_{:}); THR = vertcat(T_{:}); EPI = vertcat(E_{:});
writetable(MET, fullfile(C.TAB_DIR, 'N2N3_Session_Metrics.csv'));
writetable(THR, fullfile(C.TAB_DIR, 'N2N3_Threshold_Metrics.csv'));
writetable(EPI, fullfile(C.TAB_DIR, 'N2N3_Episode_Metrics.csv'));

KEYS = {'Subject','Unit','UnitClass','Method','HorizonEpochs','Window','Timing'};
vn = MET.Properties.VariableNames;
MV = vn(~ismember(vn, [KEYS, {'DateTag','SessionType'}]));
SUB = subject_mean(MET, KEYS, MV);
writetable(SUB, fullfile(C.TAB_DIR, 'N2N3_Subject_Metrics.csv'));
MAIN = {'Kappa5','Acc','MacroF1','F1_W','F1_N1','F1_N2','F1_N3','F1_REM', ...
        'N2N3_AUC','N2N3_PRAUC','N2N3_Sens','N2N3_Spec','N2N3_Prec','N2N3_F1','N2N3_Kappa','N2N3_MCC', ...
        'N2N3_BalAcc','N2N3_F1_Argmax','N2N3_Kappa_Argmax','N2N3_Brier','N2N3_ECE', ...
        'FalseDet_W','FalseDet_N1','FalseDet_REM','N2N3_AUC_Entry','N2N3_AUC_Exit','Prevalence'};
SM = summarize(SUB, KEYS(2:end), MAIN, C, rs);
writetable(SM, fullfile(C.TAB_DIR, 'N2N3_Summary.csv'));
EKEYS = KEYS;
EV = {'EntryDetRate','EntryLatMedianSec','EntryAlreadyOnFrac','ExitDetRate','ExitLatMedianSec','ExitLatMedian_toW', ...
      'ExitLatMedian_toN1','ExitLatMedian_toREM','FalseOnPerHour','OnFrac_W','OnFrac_N1','OnFrac_REM','OnFrac_N2N3', ...
      'SwitchesPerHour','ExpertSwitchesPerHour'};
ESUB = subject_mean(EPI, EKEYS, EV);
TKEYS = [KEYS, {'Threshold'}];
TV = {'Coverage','Precision','Specificity','F1','Kappa','FracDetected','FalseDet_W','FalseDet_N1','FalseDet_REM'};
TSUB = subject_mean(THR, TKEYS, TV);
writetable(summarize(ESUB, EKEYS(2:end), EV, C, rs), fullfile(C.TAB_DIR, 'N2N3_Episode_Summary.csv'));
writetable(summarize(TSUB, TKEYS(2:end), TV, C, rs), fullfile(C.TAB_DIR, 'N2N3_Threshold_Summary.csv'));

%% ============================ STATISTICS ============================
MATCH = {'Subject','DateTag'};
SMET = ["N2N3_AUC","N2N3_PRAUC","N2N3_F1","N2N3_Kappa","N2N3_MCC","N2N3_Prec","N2N3_Sens","Kappa5","MacroF1","F1_N3","F1_REM"];
COMBO_NAMES = unique(MET.Unit(ismember(MET.UnitClass, ["SingleModality","Fusion"])), 'stable')';
ST = {};
for w = ["Whole","Night"]
    base = MET.Window == w & MET.Timing == "Every2s" & MET.HorizonEpochs == 0;
    for me = ["GRU","ForwardHMM"]
        b = base & MET.Method == me;
        for cb = setdiff(COMBO_NAMES, "Scalp", 'stable')          % every montage vs scalp
            for mt = SMET
                ST{end+1} = tag(compare(MET, b & MET.Unit == cb, b & MET.Unit == "Scalp", MATCH, mt, "Montage_vs_Scalp", ...
                    me + " " + cb, me + " Scalp", C, rs), w); %#ok<SAGROW>
            end
        end
        for mt = SMET                                              % thalamus vs mesial temporal
            ST{end+1} = tag(compare(MET, b & MET.Unit == "Thalamus", b & MET.Unit == "MesialTemporal", MATCH, mt, ...
                "Thalamus_vs_MTL", me + " Thalamus", me + " MesialTemporal", C, rs), w); %#ok<SAGROW>
        end
    end
    for cb = COMBO_NAMES                                           % value of previous epochs
        for me = ["ForwardHMM","GRU"]
            for mt = SMET
                ST{end+1} = tag(compare(MET, base & MET.Method == me & MET.Unit == cb, base & MET.Method == "NoHistory" & MET.Unit == cb, ...
                    MATCH, mt, "History_vs_NoHistory", me + " " + cb, "NoHistory " + cb, C, rs), w); %#ok<SAGROW>
            end
        end
    end
    for cb = COMBO_NAMES                                           % learned vs online-HMM decoder
        for mt = SMET
            ST{end+1} = tag(compare(MET, base & MET.Method == "GRU" & MET.Unit == cb, base & MET.Method == "ForwardHMM" & MET.Unit == cb, ...
                MATCH, mt, "Decoder_GRU_vs_HMM", "GRU " + cb, "ForwardHMM " + cb, C, rs), w); %#ok<SAGROW>
        end
    end
    for k = H(H > 0)                                               % forecasting: GRU vs Markov
        bk = MET.Window == w & MET.Timing == "Every2s" & MET.HorizonEpochs == k;
        for cb = intersect(["Scalp","MesialTemporal","Thalamus",FULL], COMBO_NAMES, 'stable')
            for mt = ["N2N3_AUC","N2N3_AUC_Entry","N2N3_AUC_Exit","N2N3_F1"]
                ST{end+1} = tag(compare(MET, bk & MET.Method == "GRU" & MET.Unit == cb, bk & MET.Method == "Markov" & MET.Unit == cb, ...
                    MATCH, mt, "Forecast_GRU_vs_Markov", sprintf('GRU k=%d %s', k, cb), sprintf('Markov k=%d %s', k, cb), C, rs), w); %#ok<SAGROW>
            end
        end
    end
    be = EPI.Window == w & EPI.Method == "GRU";
    for cb = setdiff(COMBO_NAMES, "Scalp", 'stable')               % stimulator-relevant gate behaviour vs scalp
        for mt = ["EntryLatMedianSec","ExitLatMedianSec","FalseOnPerHour","OnFrac_W","OnFrac_REM","SwitchesPerHour"]
            ST{end+1} = tag(compare(EPI, be & EPI.Unit == cb, be & EPI.Unit == "Scalp", MATCH, mt, "Gate_vs_Scalp", ...
                "GRU " + cb, "GRU Scalp", C, rs), w); %#ok<SAGROW>
        end
    end
end
STAT = fdr_table(ST, {'Family','Window','Metric'});
writetable(STAT, fullfile(C.TAB_DIR, 'N2N3_Statistics.csv'));

%% ============================ FIGURES ============================
CB = intersect(["Scalp","MesialTemporal","Thalamus","Scalp+Thalamus","Scalp+MesialTemporal","MesialTemporal+Thalamus",FULL], COMBO_NAMES, 'stable');
CBL = strrep(strrep(strrep(CB, "MesialTemporal", "MTL"), "Thalamus", "Thal"), "+", " + ");
sel = @(T, me, k, w, tm) T.Method == me & T.HorizonEpochs == k & T.Window == w & T.Timing == tm;
% ---- Fig N1: N2+N3 discrimination and agreement by montage (GRU, current epoch) ----
MT1 = ["N2N3_AUC","N2N3_PRAUC","N2N3_F1","N2N3_Kappa"]; YL1 = ["ROC-AUC","PR-AUC","F1 (p \geq 0.5)","\kappa (binary)"];
fig = figure('Color', 'w', 'Units', 'inches', 'Position', [1 1 14 6.5]);
tl = tiledlayout(2, numel(MT1), 'TileSpacing', 'compact');
for w = ["Whole","Night"]
    for m = 1:numel(MT1)
        ax = nexttile(tl); hold(ax, 'on');
        v = arrayfun(@(u) SUB.(MT1(m))(sel(SUB, "GRU", 0, w, "Every2s") & SUB.Unit == u), CB, 'UniformOutput', false);
        dot_panel(ax, v, 1:numel(CB), [0.13 0.47 0.71], C, rs);
        v2 = arrayfun(@(u) SUB.(MT1(m))(sel(SUB, "ForwardHMM", 0, w, "Every2s") & SUB.Unit == u), CB, 'UniformOutput', false);
        dot_panel(ax, v2, (1:numel(CB)) + 0.2, [0.2 0.6 0.2], C, rs);
        v3 = arrayfun(@(u) SUB.(MT1(m))(sel(SUB, "NoHistory", 0, w, "Every2s") & SUB.Unit == u), CB, 'UniformOutput', false);
        dot_panel(ax, v3, (1:numel(CB)) + 0.4, [0.6 0.6 0.6], C, rs);
        set(ax, 'XTick', 1:numel(CB), 'XTickLabel', CBL, 'XTickLabelRotation', 35, 'XLim', [0.4 numel(CB) + 0.8]); box(ax, 'off');
        ylim(ax, ifelse(m <= 2, [0.5 1], [0 1]));
        if w == "Whole" && m == 1, text(ax, 0.5, 0.52, 'blue GRU | green ForwardHMM | grey NoHistory', 'FontSize', 7); end
        title(ax, YL1(m) + " - " + w); if m == 1, ylabel(ax, 'N2+N3 vs all other stages'); end
    end
end
export_fig(fig, C, 'FigN1_N2N3_by_Montage');

% ---- Fig N2: precision vs coverage across confidence thresholds ----
fig = figure('Color', 'w', 'Units', 'inches', 'Position', [1 1 10 4.2]);
tl = tiledlayout(1, 2, 'TileSpacing', 'compact');
for w = ["Whole","Night"]
    ax = nexttile(tl); hold(ax, 'on');
    for c = 1:numel(CB)
        r = sel(TSUB, "GRU", 0, w, "Every2s") & TSUB.Unit == CB(c);
        G = groupsummary(TSUB(r, :), 'Threshold', 'mean', {'Coverage','Precision'});
        plot(ax, G.mean_Coverage, G.mean_Precision, '-o', 'LineWidth', 1.2, 'DisplayName', CBL(c));
    end
    xlabel(ax, 'Coverage of expert N2+N3 (sensitivity)'); ylabel(ax, 'Precision'); xlim(ax, [0 1]); ylim(ax, [0.4 1]); box(ax, 'off');
    title(ax, sprintf('%s: thresholds %s', w, strjoin(string(C.THRESHOLDS), ', ')));
end
legend(ax, 'Location', 'southwest', 'Box', 'off');
export_fig(fig, C, 'FigN2_Precision_Coverage');

% ---- Fig N3: N2+N3 forecasting vs horizon (unconditional, entry, exit) ----
CB3 = intersect(["Scalp","MesialTemporal","Thalamus",FULL], COMBO_NAMES, 'stable');
MT3 = ["N2N3_AUC","N2N3_AUC_Entry","N2N3_AUC_Exit"];
MCOL = struct('GRU', [0.13 0.47 0.71], 'Markov', [0.84 0.45 0.16], 'Persistence', [0.5 0.5 0.5], 'ForwardHMM', [0.2 0.6 0.2]);
fig = figure('Color', 'w', 'Units', 'inches', 'Position', [1 1 12 7.5]);
tl = tiledlayout(numel(MT3), numel(CB3), 'TileSpacing', 'compact');
for m = 1:numel(MT3)
    for c = 1:numel(CB3)
        ax = nexttile(tl); hold(ax, 'on');
        for me = ["GRU","Markov","Persistence"]
            mu = nan(1, numel(H)); lo = mu; hi = mu;
            for h = 1:numel(H)
                meth = me; if H(h) == 0 && me ~= "GRU", continue; end
                v = SUB.(MT3(m))(sel(SUB, meth, H(h), "Whole", "Every2s") & SUB.Unit == CB3(c)); v = v(isfinite(v));
                if isempty(v), continue; end
                mu(h) = mean(v); ci = boot_ci(v, C.N_BOOT, rs); lo(h) = ci(1); hi(h) = ci(2);
            end
            errorbar(ax, H, mu, mu - lo, hi - mu, '-o', 'Color', MCOL.(me), 'MarkerFaceColor', MCOL.(me), 'LineWidth', 1.2, 'CapSize', 3);
        end
        set(ax, 'XTick', H, 'XLim', [-0.3 max(H) + 0.3]); ylim(ax, [0.4 1]); box(ax, 'off');
        if m == 1, title(ax, CB3(c)); end
        if c == 1, ylabel(ax, strrep(MT3(m), '_', ' ')); end
        if m == numel(MT3), xlabel(ax, 'k (epochs ahead)'); end
    end
end
lg = legend(ax, {'GRU','Markov','Persistence'}, 'Orientation', 'horizontal', 'Box', 'off'); lg.Layout.Tile = 'south';
export_fig(fig, C, 'FigN3_N2N3_Forecast');

% ---- Fig N4: gate behaviour (entry / exit latency, false switch-ons, ON during REM) ----
MT4 = ["EntryLatMedianSec","ExitLatMedianSec","FalseOnPerHour","OnFrac_REM"];
YL4 = ["Entry latency (s)","Exit latency (s)","False switch-ons per hour","Fraction of REM gated ON"];
fig = figure('Color', 'w', 'Units', 'inches', 'Position', [1 1 14 3.8]);
tl = tiledlayout(1, numel(MT4), 'TileSpacing', 'compact');
for m = 1:numel(MT4)
    ax = nexttile(tl); hold(ax, 'on');
    v = arrayfun(@(u) ESUB.(MT4(m))(ESUB.Method == "GRU" & ESUB.Window == "Whole" & ESUB.Unit == u), CB, 'UniformOutput', false);
    dot_panel(ax, v, 1:numel(CB), [0.13 0.47 0.71], C, rs);
    if m <= 2, yline(ax, 0, ':k'); end
    set(ax, 'XTick', 1:numel(CB), 'XTickLabel', CBL, 'XTickLabelRotation', 35, 'XLim', [0.4 numel(CB) + 0.6]); box(ax, 'off');
    title(ax, YL4(m));
end
export_fig(fig, C, 'FigN4_Gate_Behaviour');

% ---- Fig N5: five-stage confusion matrices (row-normalized, subjects weighted equally) ----
CB5 = intersect(["Scalp","Thalamus","Scalp+Thalamus",FULL], COMBO_NAMES, 'stable');
nm = C.STAGE_NAMES; K = numel(nm);
fig = figure('Color', 'w', 'Units', 'inches', 'Position', [1 1 3.4*numel(CB5) 3.4]);
tl = tiledlayout(1, numel(CB5), 'TileSpacing', 'compact');
for c = 1:numel(CB5)
    r = sel(SUB, "GRU", 0, "Whole", "EpochEnd") & SUB.Unit == CB5(c);
    CMn = zeros(K); nS = 0;
    for j = find(r)'
        Cm = zeros(K); for a = 1:K, for b = 1:K, Cm(a, b) = SUB.(sprintf('CM_%s_%s', nm{a}, nm{b}))(j); end, end
        Cm = Cm ./ max(sum(Cm, 2), eps); CMn = CMn + Cm; nS = nS + 1;
    end
    CMn = CMn / max(nS, 1);
    ax = nexttile(tl); imagesc(ax, CMn, [0 1]); colormap(ax, flipud(gray)); axis(ax, 'square');
    for a = 1:K, for b = 1:K
        text(ax, b, a, sprintf('%.2f', CMn(a, b)), 'HorizontalAlignment', 'center', 'FontSize', 8, 'Color', ifelse(CMn(a, b) > 0.5, 'w', 'k'));
    end, end
    set(ax, 'XTick', 1:K, 'XTickLabel', nm, 'YTick', 1:K, 'YTickLabel', nm); xlabel(ax, 'Predicted'); if c == 1, ylabel(ax, 'Expert'); end
    title(ax, CBL(CB == CB5(c)));
end
export_fig(fig, C, 'FigN5_Confusion_FiveStage');

%% ---------------- console summary ----------------
fprintf('\nN2+N3 (GRU, current epoch, every 2 s) - subject means:\n');
fprintf('%-34s %6s %6s %6s %6s %6s | %6s %6s\n', 'Montage', 'AUC', 'PRAUC', 'F1', 'kappa', 'MCC', 'k5', 'mF1');
for w = ["Whole","Night"]
    fprintf('-- %s\n', w);
    for c = 1:numel(CB)
        r = sel(SUB, "GRU", 0, w, "Every2s") & SUB.Unit == CB(c);
        fprintf('%-34s %6.3f %6.3f %6.3f %6.3f %6.3f | %6.3f %6.3f\n', CB(c), mean(SUB.N2N3_AUC(r), 'omitnan'), mean(SUB.N2N3_PRAUC(r), 'omitnan'), ...
            mean(SUB.N2N3_F1(r), 'omitnan'), mean(SUB.N2N3_Kappa(r), 'omitnan'), mean(SUB.N2N3_MCC(r), 'omitnan'), ...
            mean(SUB.Kappa5(r), 'omitnan'), mean(SUB.MacroF1(r), 'omitnan'));
    end
end
fprintf('\nValue of previous epochs (whole recording, kappa5 / N2+N3 AUC, subject means):\n');
for c = 1:numel(CB)
    q = @(me, mt) mean(SUB.(mt)(sel(SUB, me, 0, "Whole", "Every2s") & SUB.Unit == CB(c)), 'omitnan');
    fprintf('%-34s NoHistory %.3f / %.3f | ForwardHMM %.3f / %.3f | GRU %.3f / %.3f\n', CB(c), q("NoHistory","Kappa5"), q("NoHistory","N2N3_AUC"), ...
        q("ForwardHMM","Kappa5"), q("ForwardHMM","N2N3_AUC"), q("GRU","Kappa5"), q("GRU","N2N3_AUC"));
end
fprintf('S05 complete.\n');

%% ============================ LOCAL FUNCTIONS ============================
function R = tag(R, w)
R.Window = repmat(string(w), height(R), 1);
end

function O = evaluate_session(Ss, NETS, Ak, COMBOS, MODS, H, C)
[eW, phase, stEp] = epoch_grid(Ss, C);
cur = nan(numel(eW), 1); okE = eW <= numel(stEp); cur(okE) = stEp(eW(okE));
ne = Ss.NightEpochs; night = eW >= ne(1) & eW <= ne(2);
WIN = struct('Name', {"Whole", "Night"}, 'Mask', {true(numel(eW), 1), night});
[Xf, avail] = gru_inputs(Ss, MODS, C);
meta = struct('Subject', Ss.Subject, 'DateTag', Ss.DateTag, 'SessionType', Ss.SessionType);
T = numel(Ss.Lab); MET = {}; THR = {}; EPI = {};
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
        if H(h) == 0, cand = {"NoHistory", no_history(E, Ss.Prior); "ForwardHMM", alpha; "GRU", Pg};
        else,         cand = {"Markov", alpha * Ak{h}; "Persistence", alpha; "GRU", Pg}; end
        for c = 1:size(cand, 1)
            [MET, THR, EPI] = score_all(MET, THR, EPI, meta, cname, ccls, cand{c, 1}, H(h), cand{c, 2}, ...
                tgt, cur, ok, phase, WIN, stEp, Ss.TEnd, C, true);
        end
    end
end
if C.EVAL_STRUCTURES
    [tgt, ok] = target(stEp, eW, cur, Ss.EvalW, 0);
    for u = 1:numel(Ss.UnitNames)
        if any(strcmp(Ss.UnitNames{u}, MODS)), continue; end
        Eu = double(Ss.UnitPost(:, :, u));
        [MET, THR, EPI] = score_all(MET, THR, EPI, meta, Ss.UnitNames{u}, Ss.UnitClass(u), "ForwardHMM", 0, ...
            hmm_forward(Eu, Ss.A2, Ss.Prior), tgt, cur, ok, phase, WIN, stEp, Ss.TEnd, C, C.THR_FOR_STRUCTURES);
        if C.NOHISTORY_FOR_STRUCTURES
            [MET, THR, EPI] = score_all(MET, THR, EPI, meta, Ss.UnitNames{u}, Ss.UnitClass(u), "NoHistory", 0, ...
                no_history(Eu, Ss.Prior), tgt, cur, ok, phase, WIN, stEp, Ss.TEnd, C, false);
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

%% ===================== VERBATIM FROM S03 =====================
function out = ifelse(c, a, b)
if c, out = a; else, out = b; end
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
