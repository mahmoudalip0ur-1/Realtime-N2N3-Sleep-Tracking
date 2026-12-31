%% S10_Onset_Rescoring_GateVariants_TraceExport.m
% Control-rule timing, rule variants and example-night export, from the S02
% posteriors and the GRUs saved by S03 (no model is retrained).
%   1) Each scored N2+N3 entry/exit and stage transition is classified as
%      'already in the new state' when the search window opens, or as an onset
%      whose latency is the first switch ('clean' if no switch in the preceding
%      60 s).
%   2) Control-rule variants (ON threshold 0.5/0.7/0.8, 3 or 5 updates): false
%      switch-ons, time ON in W/N1/REM, activation and deactivation timing.
%   3) Time ON outside N2+N3 split into the first 120 s after leaving N2+N3
%      (deactivation lag) and later.
%   4) 2-s traces of one night (current N2+N3 estimate and +30-s forecast) for
%      figures; the night is chosen automatically unless set below.
%   Units: the seven modality combinations; ForwardHMM and GRU. Statistics as S05.
% OUTPUT: Tables/Gate_*.csv, Transition_Onset_*.csv,
%         Onset_Statistics.csv, Example_Trace_*.csv,
%         Example_Hypnogram_*.csv (example files contain patient data)
% =========================================================================
clear; clc; close all;
CFG = config_study();               % local folders: config_local.m

%% ============================ CONFIGURATION ============================
C.OUT_DIR   = CFG.OUT_DIR;
C.POST_DIR  = fullfile(C.OUT_DIR, 'Causal_Posteriors_LOSO');
C.FC_DIR    = fullfile(C.OUT_DIR, 'Fusion_Forecast_LOSO');
C.RS_DIR    = fullfile(C.OUT_DIR, 'Onset_Rescoring');
C.TAB_DIR   = fullfile(C.OUT_DIR, 'Tables');
C.STAGE_CODES = [0 1 2 3 4]; C.STAGE_NAMES = {'W','N1','N2','N3','REM'}; C.N_STAGES = 5;
C.TARGET    = [2 3];                     % N2+N3
C.EPOCH_SEC = 30; C.BLOCK_SEC = 2; C.EP_BLOCKS = 15;
C.HORIZONS_EPOCHS = [0 1 2 4];           % must equal Script 3 (one saved GRU per horizon)
C.MODS = {'Scalp','MesialTemporal','Thalamus'};
C.AGGREGATION = 'ConfW';                 % as Scripts 3 and 5
C.METHODS = ["ForwardHMM","GRU"];
% ---- stimulator gate variants (first = Script 5 primary rule) ----
C.GATES = struct('Name', {"On50_Off50_n3", "On70_Off50_n3", "On80_Off50_n5"}, ...
                 'On',   {0.5, 0.7, 0.8}, 'Off', {0.5, 0.5, 0.5}, 'N', {3, 3, 5});
C.PRIMARY_GATE = "On50_Off50_n3";
C.ENTRY_SEARCH_SEC = [-60 300]; C.EXIT_SEARCH_SEC = [-60 120]; C.MIN_BOUT_EPOCHS = 2;   % as Script 5
C.CLEAN_PRE_SEC = 60;                    % "clean" onset: not in the new state during the 60 s before the window
C.EARLY_SEC = 120;                       % ON time within 120 s after leaving N2+N3 = exit lag
% ---- posterior-based transition detection (Script 3 rule) ----
C.TRANS_SEARCH_SEC = [-60 90]; C.TRANS_THR = 0.5; C.TRANS_CONSEC = 3;
C.TRANS_TYPES = ["Wake->Sleep","Sleep->Wake","N1->N2","N2->N3","N3->N2","NREM->REM","REM->NREM"];
% ---- trace export ----
C.TRACE_SUBJECT = '';                       % '' = automatic: all three modalities, full night, most N2+N3 at night
C.TRACE_DATETAG = '';                       % optional recording tag of TRACE_SUBJECT
C.TRACE_UNITS = ["Scalp","MesialTemporal","Thalamus","Scalp+Thalamus","Scalp+MesialTemporal+Thalamus"];
C.N_BOOT = 2000; C.RNG_SEED = 7;
USE_PARFOR = true;
FORCE_REBUILD = false;
FULL = "Scalp+MesialTemporal+Thalamus";

for d = {C.RS_DIR, C.TAB_DIR}, if ~exist(d{1}, 'dir'), mkdir(d{1}); end, end
hasPCT = USE_PARFOR && ~isempty(ver('parallel')) && license('test', 'Distrib_Computing_Toolbox');
if hasPCT && isempty(gcp('nocreate')), parpool('local'); end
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
fprintf('%d sessions, %d subjects.\n', numel(S), numel(subjects));

% ---- trace session (chosen now, while posteriors are in memory) ----
kT = pick_trace_session(S, MODS, C);
fprintf('Trace session: Sub%s %s\n', S(kT).Subject, S(kT).DateTag);

%% ============================ EVALUATION (one parallel pass, resumable per session) ============================
evF = arrayfun(@(k) fullfile(C.RS_DIR, sprintf('Onset_Sub%s_%s.mat', S(k).Subject, S(k).DateTag)), 1:numel(S), 'UniformOutput', false);
todo = find(cellfun(@(f) FORCE_REBUILD || ~isfile(f), evF));
NETq = cell(1, numel(todo));
NETS_BY_SUBJECT = struct();
for i = 1:numel(subjects)
    foldF = fullfile(C.FC_DIR, sprintf('Fold_Sub%s.mat', subjects{i}));
    assert(isfile(foldF), 'Missing %s (run Script 3).', foldF);
    Lf = load(foldF, 'NETS');
    assert(numel(Lf.NETS) == numel(H), 'C.HORIZONS_EPOCHS must match the GRUs saved by Script 3.');
    NETS_BY_SUBJECT.(['S' subjects{i}]) = Lf.NETS;
    q = find(strcmp({S(todo).Subject}, subjects{i}));
    if ~isempty(q), [NETq{q}] = deal(Lf.NETS); end
end
Sq = S(todo); S = rmfield(S, 'UnitPost');                    % workers get sliced copies; the trace session is reloaded later
fEval = @evaluate_session; tAll = tic;
OUT = cell(1, numel(todo)); fprintf('%d session(s) to evaluate.\n', numel(todo));
if hasPCT && numel(todo) > 1
    parfor q = 1:numel(todo), OUT{q} = fEval(Sq(q), NETq{q}, COMBOS, MODS, H, C); end
else
    for q = 1:numel(todo), OUT{q} = evaluate_session(Sq(q), NETq{q}, COMBOS, MODS, H, C); end
end
for q = 1:numel(todo), O = OUT{q}; save(evF{todo(q)}, '-struct', 'O', '-v7.3'); end
clear Sq OUT NETq
fprintf('Evaluation: %.1f min.\n', toc(tAll) / 60);

%% ============================ ASSEMBLY ============================
E_ = cell(numel(evF), 1); G_ = E_; T_ = E_;
for f = 1:numel(evF), L = load(evF{f}); E_{f} = L.EV; G_{f} = L.GS; T_{f} = L.TR; end
EV = vertcat(E_{:}); GS = vertcat(G_{:}); TR = vertcat(T_{:});
writetable(EV, fullfile(C.TAB_DIR, 'Gate_Events.csv'));
writetable(GS, fullfile(C.TAB_DIR, 'Gate_Onset_Session.csv'));
writetable(TR, fullfile(C.TAB_DIR, 'Transition_Onset_Events.csv'));

GKEYS = {'Subject','Unit','UnitClass','Method','Gate','Window'};
gv = GS.Properties.VariableNames;
GV = gv(~ismember(gv, [GKEYS, {'DateTag','SessionType'}]));
GSUB = subject_mean(GS, GKEYS, GV);
writetable(GSUB, fullfile(C.TAB_DIR, 'Gate_Onset_Subject.csv'));
writetable(summarize(GSUB, GKEYS(2:end), GV, C, rs), fullfile(C.TAB_DIR, 'Gate_Onset_Summary.csv'));

% ---- transition events -> session -> subject -> group ----
TR.EligibleDetected = TR.Detected; TR.EligibleDetected(TR.AlreadyAbove == 1 | ~isfinite(TR.AlreadyAbove)) = NaN;
TR.OnsetLat = TR.LatencyOnsetSec;  TR.OnsetLat(~(TR.Detected == 1)) = NaN;
TR.CleanLat = TR.LatencyOnsetSec;  TR.CleanLat(~(TR.Clean == 1 & TR.Detected == 1)) = NaN;
TR.Anticip  = double(TR.OnsetLat < 0); TR.Anticip(~isfinite(TR.OnsetLat)) = NaN;
TKEYS = {'Subject','DateTag','SessionType','Unit','UnitClass','Method','TransType'};
[Gt, TS] = findgroups(TR(:, TKEYS));
mf = @(v) mean(v(isfinite(v))); md = @(v) median(v(isfinite(v)));
TS.nTransitions     = splitapply(@numel, TR.TauSec, Gt);
TS.AlreadyAboveFrac = splitapply(mf, TR.AlreadyAbove, Gt);
TS.OnsetDetRate     = splitapply(mf, TR.EligibleDetected, Gt);
TS.OnsetLatMedian   = splitapply(md, TR.OnsetLat, Gt);
TS.OnsetAnticipFrac = splitapply(mf, TR.Anticip, Gt);
TS.CleanN           = splitapply(@(v) sum(v == 1), TR.Clean, Gt);
TS.CleanLatMedian   = splitapply(md, TR.CleanLat, Gt);
TS.LatMedian_Script3Def = splitapply(md, TR.LatencyScript3Sec, Gt);
TV = {'nTransitions','AlreadyAboveFrac','OnsetDetRate','OnsetLatMedian','OnsetAnticipFrac','CleanN','CleanLatMedian','LatMedian_Script3Def'};
TSUB = subject_mean(TS, {'Subject','Unit','UnitClass','Method','TransType'}, TV);
writetable(TSUB, fullfile(C.TAB_DIR, 'Transition_Onset_Subject.csv'));
writetable(summarize(TSUB, {'Unit','UnitClass','Method','TransType'}, TV, C, rs), fullfile(C.TAB_DIR, 'Transition_Onset_Summary.csv'));

%% ============================ STATISTICS ============================
MATCH = {'Subject','DateTag'};
COMBO_NAMES = unique(GS.Unit, 'stable')';
GMET = ["EntryAlreadyFrac","EntryOnsetDetRate","EntryOnsetLatMedian","EntryCleanLatMedian", ...
        "ExitAlreadyFrac","ExitOnsetDetRate","ExitOnsetLatMedian","FalseOnPerHour","OnFrac_W","OnFrac_REM", ...
        "OnFrac_REM_Late","OnFrac_W_Late","OnFrac_N2N3","SwitchesPerHour"];
VMET = ["FalseOnPerHour","OnFrac_W","OnFrac_N1","OnFrac_REM","OnFrac_N2N3","SwitchesPerHour","EntryOnsetLatMedian","ExitOnsetLatMedian"];
ST = {};
for w = ["Whole","Night"]
    b = GS.Window == w & GS.Gate == C.PRIMARY_GATE;
    for me = C.METHODS
        bm = b & GS.Method == me;
        for cb = setdiff(COMBO_NAMES, "Scalp", 'stable')
            for mt = GMET
                ST{end+1} = tag(compare(GS, bm & GS.Unit == cb, bm & GS.Unit == "Scalp", MATCH, mt, "Onset_vs_Scalp", ...
                    me + " " + cb, me + " Scalp", C, rs), w); %#ok<SAGROW>
            end
        end
        for mt = GMET
            ST{end+1} = tag(compare(GS, bm & GS.Unit == "Thalamus", bm & GS.Unit == "MesialTemporal", MATCH, mt, ...
                "Onset_Thalamus_vs_MTL", me + " Thalamus", me + " MesialTemporal", C, rs), w); %#ok<SAGROW>
        end
    end
    for cb = intersect(["Scalp","Thalamus","Scalp+Thalamus",FULL], COMBO_NAMES, 'stable')
        bg = GS.Window == w & GS.Method == "GRU" & GS.Unit == cb;
        for gi = 2:numel(C.GATES)
            for mt = VMET
                ST{end+1} = tag(compare(GS, bg & GS.Gate == C.GATES(gi).Name, bg & GS.Gate == C.PRIMARY_GATE, MATCH, mt, ...
                    "GateVariant_vs_Primary", "GRU " + cb + " " + C.GATES(gi).Name, "GRU " + cb + " " + C.PRIMARY_GATE, C, rs), w); %#ok<SAGROW>
            end
        end
    end
end
for tt = C.TRANS_TYPES
    for me = C.METHODS
        bt = TS.TransType == tt & TS.Method == me;
        for u = intersect(["MesialTemporal","Thalamus","Scalp+Thalamus",FULL], COMBO_NAMES, 'stable')
            for mt = ["OnsetLatMedian","AlreadyAboveFrac","OnsetDetRate"]
                ST{end+1} = tag(compare(TS, bt & TS.Unit == u, bt & TS.Unit == "Scalp", MATCH, mt, "TransOnset_" + tt, ...
                    me + " " + u, me + " Scalp", C, rs), "Whole"); %#ok<SAGROW>
            end
        end
    end
end
STAT = fdr_table(ST, {'Family','Window','Metric'});
writetable(STAT, fullfile(C.TAB_DIR, 'Onset_Statistics.csv'));

%% ============================ TRACE EXPORT ============================
St = load(fullfile(files(kT).folder, files(kT).name), VARS{:});
if strcmp(fld, 'UnitPostW'), St.UnitPost = St.UnitPostW; St = rmfield(St, 'UnitPostW'); end
[TRC, HYP] = trace_table(St, NETS_BY_SUBJECT.(['S' St.Subject]), MODS, H, C);
tagS = sprintf('Sub%s_%s', St.Subject, St.DateTag);
writetable(TRC, fullfile(C.TAB_DIR, ['Example_Trace_' tagS '.csv']));
writetable(HYP, fullfile(C.TAB_DIR, ['Example_Hypnogram_' tagS '.csv']));

%% ---------------- console summary ----------------
fprintf('\nN2+N3 gate (GRU, %s, whole recording) - subject means:\n', C.PRIMARY_GATE);
fprintf('%-32s %7s %8s %8s %7s %8s %8s %8s\n', 'Unit', 'EntAlr', 'EntLat', 'EntClean', 'ExAlr', 'ExLat', 'REMon', 'REMlate');
for cb = COMBO_NAMES
    r = GSUB.Unit == cb & GSUB.Method == "GRU" & GSUB.Gate == C.PRIMARY_GATE & GSUB.Window == "Whole";
    q = @(v) mean(GSUB.(v)(r), 'omitnan');
    fprintf('%-32s %7.2f %8.1f %8.1f %7.2f %8.1f %8.2f %8.2f\n', cb, q('EntryAlreadyFrac'), q('EntryOnsetLatMedian'), ...
        q('EntryCleanLatMedian'), q('ExitAlreadyFrac'), q('ExitOnsetLatMedian'), q('OnFrac_REM'), q('OnFrac_REM_Late'));
end
fprintf('S10 complete.\n');

%% ============================ LOCAL FUNCTIONS ============================
function R = tag(R, w)
R.Window = repmat(string(w), height(R), 1);
end

function k = pick_trace_session(S, MODS, C)
k = [];
if ~isempty(C.TRACE_SUBJECT)
    k = find(strcmp({S.Subject}, C.TRACE_SUBJECT) & (isempty(C.TRACE_DATETAG) | strcmp({S.DateTag}, C.TRACE_DATETAG)), 1);
    assert(~isempty(k), 'Trace session Sub%s %s not found.', C.TRACE_SUBJECT, C.TRACE_DATETAG);
    return
end
best = -1;
for i = 1:numel(S)
    if ~all(ismember(MODS, S(i).UnitNames)), continue; end
    stEp = S(i).Lab(C.EP_BLOCKS:C.EP_BLOCKS:end); ne = S(i).NightEpochs;
    e = max(1, ne(1)):min(numel(stEp), ne(2));
    sc = sum(ismember(stEp(e), C.TARGET)) + 1e6 * (string(S(i).SessionType) == "FullNight");
    if sc > best, best = sc; k = i; end
end
if isempty(k), k = 1; end
end

function O = evaluate_session(Ss, NETS, COMBOS, MODS, H, C)
[eW, ~, stEp] = epoch_grid(Ss, C);
nEp = numel(stEp); okE = eW <= nEp;
cur = nan(numel(eW), 1); cur(okE) = stEp(eW(okE));
ne = Ss.NightEpochs; nightEp = false(nEp, 1); nightEp(max(1, ne(1)):min(nEp, ne(2))) = true;
nightU = false(numel(eW), 1); nightU(okE) = nightEp(eW(okE));
WIN = struct('Name', {"Whole", "Night"}, 'Mask', {true(numel(eW), 1), nightU});
[tSince, prevSt] = run_clock(stEp, eW, Ss.TEnd, C);
[Xf, avail] = gru_inputs(Ss, MODS, C);
h0 = find(H == 0, 1);
meta = struct('Subject', Ss.Subject, 'DateTag', Ss.DateTag, 'SessionType', Ss.SessionType);
T = numel(Ss.Lab); EV = {}; GS = {}; TR = {};
for cb = 1:numel(COMBOS)
    msk = ismember(MODS, COMBOS{cb});
    if any(msk & ~avail), continue; end
    cname = strjoin(COMBOS{cb}, '+'); ccls = ifelse(sum(msk) == 1, "SingleModality", "Fusion");
    E = ones(T, C.N_STAGES);
    for m = find(msk), E = E .* double(Ss.UnitPost(:, :, strcmp(Ss.UnitNames, MODS{m}))); end
    E = E .^ (1 / sum(msk));
    alpha = hmm_forward(E, Ss.A2, Ss.Prior);
    Pg = gru_predict(NETS{h0}, apply_mask(Xf, msk, C), C);
    for me = C.METHODS
        if me == "GRU", P = Pg; else, P = alpha; end
        s = sum(P(:, ismember(C.STAGE_CODES, C.TARGET)), 2);
        TR{end+1} = add_cols(trans_onsets(P, stEp, Ss.TEnd, C), meta, cname, ccls, me, "na"); %#ok<AGROW>
        for gi = 1:numel(C.GATES)
            G = C.GATES(gi);
            g = gate(s, G.On, G.Off, G.N);
            ev = gate_events(g, stEp, Ss.TEnd, nightEp, C);
            EV{end+1} = add_cols(ev, meta, cname, ccls, me, G.Name); %#ok<AGROW>
            for w = 1:numel(WIN)
                R = gate_summary(g, ev, Ss.EvalW, WIN(w).Mask, w == 2, cur, tSince, prevSt, C);
                GS{end+1} = add_meta(R, meta, cname, ccls, me, G.Name, WIN(w).Name); %#ok<AGROW>
            end
        end
    end
end
O.EV = vertcat(EV{:}); O.TR = vertcat(TR{:}); O.GS = struct2table(vertcat(GS{:}), 'AsArray', true);
end

function [tSince, prevSt] = run_clock(stEp, eW, tEnd, C)
% per update: seconds since the start of the current expert-stage run, and the stage of the preceding run
n = numel(stEp); runStart = zeros(n, 1); prevRun = nan(n, 1); rsE = 1; pv = NaN;
for e = 1:n
    if e > 1 && ~isequaln(stEp(e), stEp(e-1)), pv = stEp(e-1); rsE = e; end
    runStart(e) = rsE; prevRun(e) = pv;
end
ok = eW >= 1 & eW <= n;
tSince = nan(numel(eW), 1); prevSt = nan(numel(eW), 1);
tSince(ok) = tEnd(ok) - (runStart(eW(ok)) - 1) * C.EPOCH_SEC;
prevSt(ok) = prevRun(eW(ok));
end

function T = gate_events(g, stEp, tEnd, nightEp, C)
% scored N2+N3 bouts (>= MIN_BOUT_EPOCHS) entered from / left to a valid non-N2+N3 epoch (Script 5 definition)
stEp = stEp(:); nEp = numel(stEp); isT = ismember(stEp, C.TARGET); val = isfinite(stEp);
dd = diff([0; isT & val; 0]); st = find(dd == 1); en = find(dd == -1) - 1;
keep = (en - st + 1) >= C.MIN_BOUT_EPOCHS; st = st(keep); en = en(keep);
Ty = strings(0, 1); Tau = []; Fr = []; To = []; Bt = []; Nt = []; Ss0 = []; Al = []; Cl = []; De = []; La = []; An = []; L5 = [];
for b = 1:numel(st)
    if st(b) > 1 && val(st(b) - 1) && ~isT(st(b) - 1)
        tau = (st(b) - 1) * C.EPOCH_SEC; R = one_event(g, tEnd, tau, C.ENTRY_SEARCH_SEC, true, C);
        Ty(end+1, 1) = "Entry"; Tau(end+1, 1) = tau; Fr(end+1, 1) = stEp(st(b) - 1); To(end+1, 1) = stEp(st(b)); %#ok<AGROW>
        Bt(end+1, 1) = en(b) - st(b) + 1; Nt(end+1, 1) = nightEp(st(b)); Ss0(end+1, 1) = stage_at(stEp, tau + C.ENTRY_SEARCH_SEC(1), C); %#ok<AGROW>
        Al(end+1, 1) = R.Already; Cl(end+1, 1) = R.Clean; De(end+1, 1) = R.Detected; La(end+1, 1) = R.Lat; An(end+1, 1) = R.Anticip; L5(end+1, 1) = R.LatS5; %#ok<AGROW>
    end
    if en(b) < nEp && val(en(b) + 1) && ~isT(en(b) + 1)
        tau = en(b) * C.EPOCH_SEC; R = one_event(g, tEnd, tau, C.EXIT_SEARCH_SEC, false, C);
        Ty(end+1, 1) = "Exit"; Tau(end+1, 1) = tau; Fr(end+1, 1) = stEp(en(b)); To(end+1, 1) = stEp(en(b) + 1); %#ok<AGROW>
        Bt(end+1, 1) = en(b) - st(b) + 1; Nt(end+1, 1) = nightEp(en(b)); Ss0(end+1, 1) = stage_at(stEp, tau + C.EXIT_SEARCH_SEC(1), C); %#ok<AGROW>
        Al(end+1, 1) = R.Already; Cl(end+1, 1) = R.Clean; De(end+1, 1) = R.Detected; La(end+1, 1) = R.Lat; An(end+1, 1) = R.Anticip; L5(end+1, 1) = R.LatS5; %#ok<AGROW>
    end
end
T = table(Ty, Tau(:), Fr(:), To(:), Bt(:), logical(Nt(:)), Ss0(:), Al(:), Cl(:), De(:), La(:), An(:), L5(:), ...
    'VariableNames', {'Type','BoundarySec','FromStage','ToStage','BoutEpochs','InNight','StageAtSearchStart', ...
                      'AlreadyInTarget','Clean','Detected','LatencySec','Anticipatory','LatencyScript5Sec'});
end

function s = stage_at(stEp, t, C)
e = floor(t / C.EPOCH_SEC) + 1; s = NaN;
if e >= 1 && e <= numel(stEp), s = stEp(e); end
end

function R = one_event(g, tEnd, tau, win, wantOn, C)
R = struct('Already', NaN, 'Clean', NaN, 'Detected', 0, 'Lat', NaN, 'Anticip', NaN, 'LatS5', NaN);
idx = find(tEnd >= tau + win(1) & tEnd <= tau + win(2));
if isempty(idx), return; end
pre = find(tEnd >= tau + win(1) - C.CLEAN_PRE_SEC & tEnd < tau + win(1));
j0 = find(g(idx) == wantOn, 1);
if ~isempty(j0), R.LatS5 = tEnd(idx(j0)) - tau; end              % Script 5 definition
R.Already = double(g(idx(1)) == wantOn);
if R.Already, R.Clean = 0; return; end
R.Clean = double(~isempty(pre) && all(g(pre) ~= wantOn));
if ~isempty(j0), R.Detected = 1; R.Lat = tEnd(idx(j0)) - tau; R.Anticip = double(R.Lat < 0); end
end

function R = gate_summary(g, ev, evalW, winMask, isNight, cur, tSince, prevSt, C)
m = evalW & winMask & isfinite(cur);
hr = @(x) sum(x) * C.BLOCK_SEC / 3600;
curB = ismember(cur, C.TARGET);
rise = [false; g(2:end) & ~g(1:end-1)]; sw = [false; g(2:end) ~= g(1:end-1)];
R.Hours = hr(m);
R.FalseOnPerHour  = sum(rise & m & ~curB) / max(hr(m & ~curB), eps);
R.SwitchesPerHour = sum(sw & m) / max(hr(m), eps);
R.ExpertSwitchesPerHour = sum([false; curB(2:end) ~= curB(1:end-1)] & m) / max(hr(m), eps);
R.OnFrac_N2N3 = mean(g(m & curB));
early = tSince <= C.EARLY_SEC & ismember(prevSt, C.TARGET);      % first EARLY_SEC s after leaving N2+N3
for st = {'W', 0; 'N1', 1; 'REM', 4}'
    nm = st{1}; code = st{2}; ms = m & cur == code;
    R.(['OnFrac_' nm]) = mean(g(ms));
    R.(['OnFrac_' nm '_Early']) = mean(g(ms & early));
    R.(['OnFrac_' nm '_Late'])  = mean(g(ms & ~early));
    R.(['ShareOn_' nm '_Early']) = sum(g(ms & early)) / max(sum(g(ms)), 1);
    R.(['TimeFrac_' nm '_Early']) = mean(early(ms));               % share of that stage's time that is "early"
end
if isNight, ev = ev(ev.InNight, :); end
R = event_block(R, ev(ev.Type == "Entry", :), 'Entry');
R = event_block(R, ev(ev.Type == "Exit", :), 'Exit');
ex = ev(ev.Type == "Exit" & ev.AlreadyInTarget == 0 & ev.Detected == 1, :);
for st = {'W', 0; 'N1', 1; 'REM', 4}'
    v = ex.LatencySec(ex.ToStage == st{2}); R.(['ExitOnsetLatMedian_to' st{1}]) = median(v(isfinite(v)));
end
fn = fieldnames(R); for i = 1:numel(fn), if isempty(R.(fn{i})), R.(fn{i}) = NaN; end, end
end

function R = event_block(R, T, p)
mf = @(v) mean(v(isfinite(v))); md = @(v) median(v(isfinite(v)));
ai = T.AlreadyInTarget; el = ai == 0;
R.([p 'N']) = height(T);
R.([p 'AlreadyFrac'])      = mf(ai);
R.([p 'OnsetDetRate'])     = mf(T.Detected(el));
R.([p 'OnsetLatMedian'])   = md(T.LatencySec(el & T.Detected == 1));
R.([p 'OnsetAnticipFrac']) = mf(T.Anticipatory(el & T.Detected == 1));
R.([p 'OnsetWithin30sFrac']) = mf(double(T.Detected(el) == 1 & T.LatencySec(el) <= 30));
cl = T.Clean == 1;
R.([p 'CleanN'])           = sum(cl);
R.([p 'CleanDetRate'])     = mf(T.Detected(cl));
R.([p 'CleanLatMedian'])   = md(T.LatencySec(cl & T.Detected == 1));
R.([p 'LatMedian_Script5Def']) = md(T.LatencyScript5Sec);
if strcmp(p, 'Entry')                                             % what the detector saw when it was already ON
    a = T.StageAtSearchStart(ai == 1);
    for st = {'W', 0; 'N1', 1; 'REM', 4}', R.(['EntryAlreadyOn_From' st{1} 'Frac']) = mf(double(a == st{2})); end
end
end

function T = trans_onsets(P, stEp, tEnd, C)
% Script 3 transitions (expert stage change between consecutive epochs), detection = posterior of the
% new stage >= TRANS_THR for TRANS_CONSEC updates; onset latency at the CONFIRMING update
stEp = stEp(:); S = C.TRANS_SEARCH_SEC; nc = C.TRANS_CONSEC;
e = find(isfinite(stEp(1:end-1)) & isfinite(stEp(2:end)) & stEp(1:end-1) ~= stEp(2:end)); n = numel(e);
ty = strings(n, 1); al = nan(n, 1); cl = nan(n, 1); de = zeros(n, 1); lo = nan(n, 1); l3 = nan(n, 1);
tau = e * C.EPOCH_SEC;
for i = 1:n
    a0 = stEp(e(i)); b0 = stEp(e(i) + 1); ty(i) = trans_type(a0, b0);
    w = find(tEnd >= tau(i) + S(1) & tEnd <= tau(i) + S(2));
    if numel(w) < nc, continue; end
    pb = P(:, C.STAGE_CODES == b0); ab = pb(w) >= C.TRANS_THR;
    r = conv(double(ab), ones(nc, 1), 'valid'); j = find(r == nc, 1);
    if ~isempty(j), l3(i) = tEnd(w(j)) - tau(i); end              % Script 3 definition (run start)
    al(i) = double(ab(1));
    if ab(1), cl(i) = 0; continue; end
    pre = find(tEnd >= tau(i) + S(1) - C.CLEAN_PRE_SEC & tEnd < tau(i) + S(1));
    cl(i) = double(~isempty(pre) && all(pb(pre) < C.TRANS_THR));
    if ~isempty(j), de(i) = 1; lo(i) = tEnd(w(j + nc - 1)) - tau(i); end
end
T = table(ty, stEp(e), stEp(e + 1), tau, al, cl, de, lo, l3, 'VariableNames', ...
    {'TransType','FromStage','ToStage','TauSec','AlreadyAbove','Clean','Detected','LatencyOnsetSec','LatencyScript3Sec'});
end

function [TRC, HYP] = trace_table(Ss, NETS, MODS, H, C)
[eW, phase, stEp] = epoch_grid(Ss, C);
nEp = numel(stEp); okE = eW <= nEp;
cur = nan(numel(eW), 1); cur(okE) = stEp(eW(okE));
ne = Ss.NightEpochs; nightU = eW >= ne(1) & eW <= ne(2);
[Xf, avail] = gru_inputs(Ss, MODS, C);
h0 = find(H == 0, 1); h1 = find(H == 1, 1);
TRC = table(Ss.TEnd(:), Ss.TEnd(:) / 3600, eW(:), phase(:), cur, nightU(:), logical(Ss.EvalW(:)), ...
    'VariableNames', {'TimeSec','TimeH','Epoch','PhaseSec','ExpertStage','Night','Eval'});
iT = ismember(C.STAGE_CODES, C.TARGET); T = numel(Ss.Lab);
for u = C.TRACE_UNITS
    parts = split(u, "+")'; msk = ismember(MODS, cellstr(parts));
    if any(msk & ~avail), continue; end
    E = ones(T, C.N_STAGES);
    for m = find(msk), E = E .* double(Ss.UnitPost(:, :, strcmp(Ss.UnitNames, MODS{m}))); end
    E = E .^ (1 / sum(msk));
    alpha = hmm_forward(E, Ss.A2, Ss.Prior);
    Xm = apply_mask(Xf, msk, C);
    Pg = gru_predict(NETS{h0}, Xm, C); Pn = gru_predict(NETS{h1}, Xm, C);
    tg = matlab.lang.makeValidName(strrep(char(u), '+', '_'));
    s = sum(Pg(:, iT), 2);
    TRC.(['PN2N3_GRU_' tg]) = single(s);
    TRC.(['PN2N3_HMM_' tg]) = single(sum(alpha(:, iT), 2));
    TRC.(['Gate_GRU_' tg])  = gate(s, C.GATES(1).On, C.GATES(1).Off, C.GATES(1).N);
    TRC.(['PN2N3next30s_GRU_' tg]) = single(sum(Pn(:, iT), 2));
    if any(u == ["Thalamus", "Scalp+MesialTemporal+Thalamus", "Scalp+Thalamus"])
        for k = 1:C.N_STAGES, TRC.(sprintf('P_%s_GRU_%s', C.STAGE_NAMES{k}, tg)) = single(Pg(:, k)); end
    end
end
HYP = table((1:nEp)', ((1:nEp)' - 1) * C.EPOCH_SEC, stEp(:), ...
    (1:nEp)' >= ne(1) & (1:nEp)' <= ne(2), 'VariableNames', {'Epoch','StartSec','ExpertStage','Night'});
end

function T = add_cols(T, meta, unit, ucls, method, gateName)
n = height(T);
M = table(repmat(string(meta.Subject), n, 1), repmat(string(meta.DateTag), n, 1), repmat(string(meta.SessionType), n, 1), ...
    repmat(string(unit), n, 1), repmat(string(ucls), n, 1), repmat(string(method), n, 1), repmat(string(gateName), n, 1), ...
    'VariableNames', {'Subject','DateTag','SessionType','Unit','UnitClass','Method','Gate'});
T = [M, T];
end

function out = add_meta(R, meta, unit, ucls, method, gateName, win)
out = struct('Subject', string(meta.Subject), 'DateTag', string(meta.DateTag), 'SessionType', string(meta.SessionType), ...
    'Unit', string(unit), 'UnitClass', string(ucls), 'Method', string(method), 'Gate', string(gateName), 'Window', string(win));
fn = fieldnames(R); for i = 1:numel(fn), out.(fn{i}) = R.(fn{i}); end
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

%% ===================== VERBATIM FROM S03 / S05 =====================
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
X(3*K + 4, :) = phase' / C.EPOCH_SEC;
X(3*K + 5, :) = Sk.TEnd' / 36000;
end

function [eW, phase, stEp] = epoch_grid(Sk, C)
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
P = double(P');
end

function g = gate(s, thOn, thOff, n)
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

function SUB = subject_mean(T, keys, vars)
[G, SUB] = findgroups(T(:, keys));
SUB.nSessions = splitapply(@numel, T.(vars{1}), G);
for v = vars(:)', SUB.(v{1}) = splitapply(@(x) mean(x, 'omitnan'), T.(v{1}), G); end
end

function SM = summarize(SUB, keys, vars, C, rs)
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
