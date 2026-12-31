%% S04_Statistics_Exploratory_Figures.m
% Earlier statistics and exploratory figures from the S03 metric rows; the
% main patient results are produced by S05.
%   Subject = unit of inference; paired comparisons by Wilcoxon signed-rank on
%   subject means, session-level linear mixed-effects models when identifiable,
%   bootstrap 95% CIs and BH-FDR per family x metric. Families: missing
%   modality, decoder, nowcast modality, within-epoch refinement, latency.
% INPUT : S03 outputs
% OUTPUT: Tables/Subject_Metrics.csv, Summary_Table.csv,
%         Statistics.csv; Figures/Fig1..Fig7
% =========================================================================
clear; clc; close all;
CFG = config_study();               % local folders: config_local.m

%% ============================ CONFIGURATION ============================
C.OUT_DIR = CFG.OUT_DIR;
C.TAB_DIR = fullfile(C.OUT_DIR, 'Tables');
C.FIG_DIR = fullfile(C.OUT_DIR, 'Figures');
C.STAGE_CODES = [0 1 2 3 4]; C.STAGE_NAMES = {'W','N1','N2','N3','REM'}; C.EPOCH_SEC = 30;
C.N_BOOT = 2000; C.RNG_SEED = 7;
C.FONT = 'Times New Roman'; C.DPI = 300; C.SAVE_PNG = true;
PRIMARY_FULLNIGHT_ONLY = false;     % recordings are ~24 h; all included sessions are analysed
FULL = "Scalp+MesialTemporal+Thalamus";
set(groot, 'defaultAxesFontName', C.FONT, 'defaultTextFontName', C.FONT, 'defaultLegendFontName', C.FONT);
rs = RandStream('mt19937ar', 'Seed', C.RNG_SEED);
DET = {'W','N1','N2','N3','REM','NREM'};
DETM = string([strcat('Det', DET, '_F1'), strcat('Det', DET, '_AUC')]);

WM = readtable(fullfile(C.TAB_DIR, 'Window_Metrics.csv'), 'TextType', 'string');
LL = load(fullfile(C.OUT_DIR, 'Latencies_and_Traces.mat'), 'LATALL', 'TRACES');
LAT = LL.LATALL;
if PRIMARY_FULLNIGHT_ONLY
    WM = WM(WM.SessionType == "FullNight", :);
    LAT = LAT(LAT.SessionType == "FullNight", :);
end
COMBOS = unique(WM.Combo(WM.ComboClass == "SingleModality" | WM.ComboClass == "Fusion"), 'stable');
HZ = unique(WM.HorizonEpochs)';

%% ===================== 1) SUBJECT TABLE + SUMMARY =====================
KEYS = {'Subject','Combo','ComboClass','Method','HorizonEpochs','PhaseBin'};
vnW = WM.Properties.VariableNames;
MV = vnW(~cellfun('isempty', regexp(vnW, '^(Acc|Kappa|MacroF1|AUROC_Transition|Kappa30s|Det)', 'once')));
SUB = groupsummary(WM, KEYS, 'mean', MV);
SUB.Properties.VariableNames = regexprep(SUB.Properties.VariableNames, '^mean_', '');
SUB = renamevars(SUB, 'GroupCount', 'nSessions');
writetable(SUB, fullfile(C.TAB_DIR, 'Subject_Metrics.csv'));

[G, T] = findgroups(SUB(:, KEYS(2:end)));
T.nSubjects = splitapply(@numel, SUB.Kappa, G);
SUMV = [{'Kappa','AUROC_Transition','Kappa30s','MacroF1'}, MV(startsWith(MV, 'Det'))];
for m = SUMV
    T.([m{1} '_Mean']) = splitapply(@(x) mean(x, 'omitnan'), SUB.(m{1}), G);
    ci = nan(height(T), 2);
    for k = 1:height(T), ci(k, :) = boot_ci(SUB.(m{1})(G == k), C.N_BOOT, rs); end
    T.([m{1} '_CIlo']) = ci(:, 1); T.([m{1} '_CIhi']) = ci(:, 2);
end
writetable(T, fullfile(C.TAB_DIR, 'Summary_Table.csv'));

%% ===================== 2) STATISTICS =====================
MATCH = {'Subject','DateTag'};
ALLB = WM.PhaseBin == "All";
ST = {};
for k = HZ
    hk = WM.HorizonEpochs == k;
    meths = ["GRU","Markov"]; if k == 0, meths = ["GRU","ForwardHMM"]; end
    for me = meths
        for cb = COMBOS'
            if cb == FULL, continue; end
            mA = ALLB & hk & WM.Method == me & WM.Combo == cb;
            mB = ALLB & hk & WM.Method == me & WM.Combo == FULL;
            for mt = ["Kappa","AUROC_Transition", DETM]
                if k == 0 && mt == "AUROC_Transition", continue; end
                ST{end+1} = compare(WM, mA, mB, MATCH, mt, "MissingModality", ...
                    sprintf('%s k=%d %s', me, k, cb), sprintf('%s k=%d %s', me, k, FULL), C, rs); %#ok<SAGROW>
            end
        end
    end
    if k > 0
        for cb = intersect(["Scalp","MesialTemporal","Thalamus",FULL], COMBOS')
            base = ALLB & hk & WM.Combo == cb;
            for pr = [["GRU","Markov"]; ["Markov","Persistence"]]'
                for mt = ["Kappa","AUROC_Transition", DETM]
                    ST{end+1} = compare(WM, base & WM.Method == pr(1), base & WM.Method == pr(2), MATCH, mt, "Method", ...
                        sprintf('%s k=%d %s', pr(1), k, cb), sprintf('%s k=%d %s', pr(2), k, cb), C, rs); %#ok<SAGROW>
                end
            end
        end
    end
end
nb = ALLB & WM.HorizonEpochs == 0 & WM.Method == "ForwardHMM";
for cb = ["MesialTemporal","Thalamus","MesialTemporal+Thalamus","Thal_Pulvinar"]
    for mt = ["Kappa","Kappa30s", DETM]
        ST{end+1} = compare(WM, nb & WM.Combo == cb, nb & WM.Combo == "Scalp", MATCH, mt, "NowcastModality", ...
            "ForwardHMM k=0 " + cb, "ForwardHMM k=0 Scalp", C, rs); %#ok<SAGROW>
    end
end
for cb = intersect(["Scalp","MesialTemporal","Thalamus",FULL], COMBOS')
    base = WM.HorizonEpochs == 0 & WM.Method == "GRU" & WM.Combo == cb;
    ST{end+1} = compare(WM, base & WM.PhaseBin == "20-30s", base & WM.PhaseBin == "0-10s", MATCH, "Kappa", ...
        "WithinEpoch", "GRU k=0 late(20-30s) " + cb, "GRU k=0 early(0-10s) " + cb, C, rs); %#ok<SAGROW>
end
LS = groupsummary(LAT(LAT.Method == "ForwardHMM", :), {'Subject','DateTag','Unit','TransType'}, ...
    {'median','mean'}, {'LatencyDetectedSec','Detected'});
TT = ["Sleep->Wake","Wake->Sleep","NREM->REM","REM->NREM","N2->N3","N3->N2","N1->N2"];
for tt = TT
    for u = ["Thalamus","MesialTemporal","Thal_Pulvinar",FULL]
        mA = LS.Unit == u & LS.TransType == tt; mB = LS.Unit == "Scalp" & LS.TransType == tt;
        ST{end+1} = compare(LS, mA, mB, MATCH, "median_LatencyDetectedSec", "Latency_" + tt, u, "Scalp", C, rs); %#ok<SAGROW>
        ST{end+1} = compare(LS, mA, mB, MATCH, "mean_Detected", "Latency_" + tt, u, "Scalp", C, rs);             %#ok<SAGROW>
    end
end
STAT = vertcat(ST{:});
STAT.q_FDR_signrank = nan(height(STAT), 1); STAT.q_FDR_LME = nan(height(STAT), 1);
gF = findgroups(STAT.Family, STAT.Metric);
for k = 1:max(gF)
    r = gF == k;
    STAT.q_FDR_signrank(r) = fdr_bh(STAT.p_signrank(r));
    STAT.q_FDR_LME(r)      = fdr_bh(STAT.p_LME(r));
end
writetable(STAT, fullfile(C.TAB_DIR, 'Statistics.csv'));

%% ===================== 3) FIGURES =====================
SA = SUB(SUB.PhaseBin == "All", :);
% ---- Fig 1: missing-modality robustness (GRU, kappa) ----
fig = figure('Color', 'w', 'Units', 'inches', 'Position', [1 1 7 4.5]);
M1 = nan(numel(COMBOS), numel(HZ));
for c = 1:numel(COMBOS), for h = 1:numel(HZ)
    r = SA.Method == "GRU" & SA.Combo == COMBOS(c) & SA.HorizonEpochs == HZ(h);
    M1(c, h) = mean(SA.Kappa(r), 'omitnan');
end, end
ax = axes(fig); imagesc(ax, M1, [0 1]); colormap(ax, parula); cb = colorbar(ax); cb.Label.String = '\kappa';
for c = 1:size(M1,1), for h = 1:size(M1,2), text(ax, h, c, sprintf('%.2f', M1(c,h)), 'HorizontalAlignment', 'center', 'FontSize', 8); end, end
set(ax, 'XTick', 1:numel(HZ), 'XTickLabel', compose('epoch +%d', HZ), 'YTick', 1:numel(COMBOS), 'YTickLabel', COMBOS);
title(ax, 'GRU (modality dropout): available modalities x horizon');
export_fig(fig, C, 'Fig1_MissingModality_Heatmap');

% ---- Fig 2: forecast performance vs horizon ----
CB2 = intersect(["Scalp","MesialTemporal","Thalamus",FULL], COMBOS', 'stable');
MCOL = struct('GRU', [0.13 0.47 0.71], 'Markov', [0.84 0.45 0.16], 'Persistence', [0.5 0.5 0.5], 'ForwardHMM', [0.2 0.6 0.2]);
fig = figure('Color', 'w', 'Units', 'inches', 'Position', [1 1 12 6]);
tl = tiledlayout(2, numel(CB2), 'TileSpacing', 'compact');
for row = 1:2
    mt = ifelse(row == 1, "Kappa", "AUROC_Transition");
    for c = 1:numel(CB2)
        ax = nexttile(tl); hold(ax, 'on');
        for me = ["GRU","Markov","Persistence"]
            [mu, lo, hi] = curve(SA, me, CB2(c), HZ, mt, C, rs);
            if row == 1 && me ~= "GRU", mu(HZ == 0) = NaN; end
            errorbar(ax, HZ, mu, mu - lo, hi - mu, '-o', 'Color', MCOL.(me), 'MarkerFaceColor', MCOL.(me), 'LineWidth', 1.2, 'CapSize', 3);
        end
        if row == 1
            [mu, lo, hi] = curve(SA, "ForwardHMM", CB2(c), 0, mt, C, rs);
            errorbar(ax, 0, mu, mu - lo, hi - mu, 's', 'Color', MCOL.ForwardHMM, 'MarkerFaceColor', MCOL.ForwardHMM);
        end
        set(ax, 'XTick', HZ, 'XLim', [-0.3 max(HZ) + 0.3]); ylim(ax, ifelse(row == 1, [0 1], [0.4 1])); box(ax, 'off');
        if row == 1, title(ax, CB2(c)); end
        if c == 1, ylabel(ax, ifelse(row == 1, '\kappa (stage of epoch e+k)', 'AUROC (epoch e+k \neq e)')); end
        if row == 2, xlabel(ax, 'k (epochs ahead)'); end
    end
end
lg = legend(ax, {'GRU','Markov','Persistence'}, 'Orientation', 'horizontal', 'Box', 'off'); lg.Layout.Tile = 'south';
export_fig(fig, C, 'Fig2_Forecast_vs_Horizon');

% ---- Fig 3: within-epoch refinement (k = 0 current epoch, k = 1 next epoch) ----
PB = ["0-10s","10-20s","20-30s"];
fig = figure('Color', 'w', 'Units', 'inches', 'Position', [1 1 9 3.6]);
tl = tiledlayout(1, 2, 'TileSpacing', 'compact');
for kk = [0 1]
    ax = nexttile(tl); hold(ax, 'on');
    for c = 1:numel(CB2)
        mu = nan(1, numel(PB));
        for p = 1:numel(PB)
            r = SUB.Method == "GRU" & SUB.Combo == CB2(c) & SUB.HorizonEpochs == kk & SUB.PhaseBin == PB(p);
            mu(p) = mean(SUB.Kappa(r), 'omitnan');
        end
        plot(ax, 1:numel(PB), mu, '-o', 'LineWidth', 1.2, 'DisplayName', CB2(c));
    end
    set(ax, 'XTick', 1:numel(PB), 'XTickLabel', PB, 'XLim', [0.7 numel(PB) + 0.3]); ylim(ax, [0 1]); box(ax, 'off');
    xlabel(ax, 'Time elapsed in current epoch'); ylabel(ax, '\kappa');
    title(ax, ifelse(kk == 0, 'Current epoch (k = 0)', 'Next epoch (k = 1)'));
end
legend(ax, 'Location', 'southeast', 'Box', 'off');
export_fig(fig, C, 'Fig3_WithinEpoch_Refinement');

% ---- Fig 4: transition-detection latency ----
U4 = ["Scalp","MesialTemporal","Thalamus"]; UCOL = [0.5 0.5 0.5; 0.13 0.47 0.71; 0.84 0.45 0.16];
TT4 = ["Wake->Sleep","Sleep->Wake","NREM->REM","REM->NREM","N2->N3"];
fig = figure('Color', 'w', 'Units', 'inches', 'Position', [1 1 12 3.6]);
tl = tiledlayout(1, numel(TT4), 'TileSpacing', 'compact');
for t = 1:numel(TT4)
    ax = nexttile(tl); hold(ax, 'on');
    for u = 1:numel(U4)
        v = LS.median_LatencyDetectedSec(LS.Unit == U4(u) & LS.TransType == TT4(t));
        v = v(isfinite(v)); if isempty(v), continue; end
        scatter(ax, u + 0.08*randn(rs, numel(v), 1), v, 12, UCOL(u,:), 'filled', 'MarkerFaceAlpha', 0.4);
        plot(ax, u + [-0.25 0.25], median(v) * [1 1], '-', 'Color', UCOL(u,:), 'LineWidth', 2.5);
    end
    yline(ax, 0, ':k');
    set(ax, 'XTick', 1:numel(U4), 'XTickLabel', U4, 'XLim', [0.4 numel(U4) + 0.6]); box(ax, 'off');
    title(ax, TT4(t)); if t == 1, ylabel(ax, 'Detection latency (s) vs scored boundary'); end
end
export_fig(fig, C, 'Fig4_Transition_Latency');

% ---- Fig 5: structure-level nowcast (ForwardHMM, current epoch) ----
r5 = SA.Method == "ForwardHMM" & SA.HorizonEpochs == 0;
U5 = unique(SA.Combo(r5 & ismember(SA.ComboClass, ["SingleModality","Modality","ScalpVariant","ScalpRegion","System","Structure","ThalFamily"]) & ~contains(SA.Combo, "|nonSOZ")), 'stable')';
U5 = U5(arrayfun(@(u) numel(unique(SA.Subject(r5 & SA.Combo == u))) >= 3, U5));
fig = figure('Color', 'w', 'Units', 'inches', 'Position', [1 1 11 4]); ax = axes(fig); hold(ax, 'on');
v5 = arrayfun(@(u) SA.Kappa(r5 & SA.Combo == u), U5, 'UniformOutput', false);
dot_panel(ax, v5, 1:numel(U5), [0.13 0.47 0.71], C, rs);
set(ax, 'XTick', 1:numel(U5), 'XTickLabel', strrep(U5, '_', ' '), 'XTickLabelRotation', 35, 'XLim', [0.4 numel(U5) + 0.6]);
ylabel(ax, 'Real-time \kappa (current epoch)'); ylim(ax, [0 1]); box(ax, 'off');
export_fig(fig, C, 'Fig5_Structure_Nowcast');

% ---- Fig 6: real-time example (session with most modalities, full night) ----
TR = LL.TRACES;
if ~isempty(TR)
    nm = arrayfun(@(t) numel(strsplit(t.Combo, '+')) + (t.SessionType == "FullNight"), TR);
    [~, k] = max(nm); t6 = TR(k);
    hrs = t6.TEnd / 3600; yPos = [5 3 2 1 4];
    y = nan(size(t6.Lab)); for s = 1:5, y(t6.Lab == C.STAGE_CODES(s)) = yPos(s); end
    fig = figure('Color', 'w', 'Units', 'inches', 'Position', [1 1 11 6.5]);
    tl = tiledlayout(3, 1, 'TileSpacing', 'compact');
    ax = nexttile(tl); stairs(ax, hrs, y, 'k'); set(ax, 'YTick', 1:5, 'YTickLabel', {'N3','N2','N1','REM','W'}, 'YLim', [0.5 5.5]);
    title(ax, 'Example recording - expert hypnogram'); box(ax, 'off');
    ax = nexttile(tl); area(ax, hrs, double(t6.PostGRU0), 'LineStyle', 'none'); ylim(ax, [0 1]);
    legend(ax, C.STAGE_NAMES, 'Orientation', 'horizontal', 'Location', 'northoutside', 'Box', 'off');
    title(ax, ['Real-time posterior of the current epoch, updated every 2 s (GRU, ' t6.Combo ')']); box(ax, 'off');
    ax = nexttile(tl); plot(ax, hrs, double(t6.TransScoreNext), 'Color', [0.84 0.45 0.16]); ylim(ax, [0 1]);
    ylabel(ax, 'P(next epoch \neq current)'); xlabel(ax, 'Time (h)'); box(ax, 'off');
    export_fig(fig, C, 'Fig6_RealTime_Example');
end
% ---- Fig 7: one-vs-rest detection (W, N1, N2, N3, REM, NREM) vs horizon (GRU) ----
DT = string(DET); MM = ["F1","AUC"];
fig = figure('Color', 'w', 'Units', 'inches', 'Position', [1 1 18 6]);
tl = tiledlayout(numel(MM), numel(DT), 'TileSpacing', 'compact');
for r = 1:numel(MM)
    for d = 1:numel(DT)
        ax = nexttile(tl); hold(ax, 'on');
        for c = 1:numel(CB2)
            [mu, lo, hi] = curve(SA, "GRU", CB2(c), HZ, char("Det" + DT(d) + "_" + MM(r)), C, rs);
            errorbar(ax, HZ, mu, mu - lo, hi - mu, '-o', 'LineWidth', 1.2, 'CapSize', 3, 'DisplayName', CB2(c));
        end
        set(ax, 'XTick', HZ, 'XLim', [-0.3 max(HZ) + 0.3]); ylim(ax, ifelse(MM(r) == "AUC", [0.5 1], [0 1])); box(ax, 'off');
        if r == 1, title(ax, DT(d) + " vs all other stages"); end
        if d == 1, ylabel(ax, MM(r)); end
        if r == numel(MM), xlabel(ax, 'k (0 = current epoch)'); end
    end
end
lg = legend(ax, 'Orientation', 'horizontal', 'Box', 'off'); lg.Layout.Tile = 'south';
export_fig(fig, C, 'Fig7_Stage_Detection_vs_Horizon');
fprintf('Statistics, tables and figures complete.\n');


%% ============================ LOCAL FUNCTIONS ============================
function out = ifelse(c, a, b)
if c, out = a; else, out = b; end
end

function [mu, lo, hi] = curve(SA, me, cb, HZ, mt, C, rs)
mu = nan(1, numel(HZ)); lo = mu; hi = mu;
for h = 1:numel(HZ)
    v = SA.(mt)(SA.Method == me & SA.Combo == cb & SA.HorizonEpochs == HZ(h));
    v = v(isfinite(v)); if isempty(v), continue; end
    mu(h) = mean(v); ci = boot_ci(v, C.N_BOOT, rs);
    lo(h) = ifelse(isfinite(ci(1)), ci(1), mu(h)); hi(h) = ifelse(isfinite(ci(2)), ci(2), mu(h));
end
end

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
