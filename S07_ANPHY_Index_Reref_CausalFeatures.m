%% S07_ANPHY_Index_Reref_CausalFeatures.m
% Healthy cohort (ANPHY-Sleep, public): index files and causal window features.
%   Reads the 256-Hz single-channel files and hypnograms, uses the 24 scalp
%   electrodes matching the patient montage, and computes the S01 features (same
%   causal filters, 10-s window every 2 s) for each reference: 'Original' (as
%   recorded) and 'FCz' (each electrode minus FCz, the acquisition reference of
%   the patient recordings); 'ContraMastoid' and 'Average' are optional.
%   A mirror test on C3/C4 detects a (C3+C4)/2 recording reference; if
%   present, C4 is dropped from 'Original'. Supra-orbital channels are excluded.
%   Artifacts are flagged online per channel and 2-s block (broadband and muscle
%   power relative to a 5-min running median, flat or missing signal); the
%   dataset's artifact matrix is not used. The stage mapping is read from the
%   hypnogram's label key. Run once with INSPECT_ONLY = true to check files and
%   stage counts.
% INPUT : <ANPHY_DIR>/<participant>/<participant>_<CHANNEL>.mat, _hypnogram.mat
% OUTPUT: <OUT_DIR>/ANPHY_External/Index/, Features_<Ref>/,
%         Tables/ANPHY_Session_Inventory.csv, ANPHY_Reference_Diagnostic.csv
% =========================================================================
clear; clc; close all;
CFG = config_study();               % local folders: config_local.m

%% ============================ CONFIGURATION ============================
C.ANPHY_DIR = CFG.ANPHY_DIR;
C.SUBJECT_PATTERN = 'EPCTL*';
C.OUT_DIR  = CFG.ANPHY_OUT_DIR;
C.IDX_DIR  = fullfile(C.OUT_DIR, 'Index');
C.TAB_DIR  = fullfile(C.OUT_DIR, 'Tables');
C.FUNC_DIR = CFG.FUNC_DIR;     % lz76_mex / moments_mex (optional)
C.REFERENCES = {'Original','FCz'};            % optional: 'ContraMastoid', 'Average'
C.MONTAGE  = 'SCALP24';                       % 'SCALP24' (primary) | 'All' (HD-EEG ceiling; separate folders)
C.SCALP24  = {'FP1','FP2','F7','F8','F9','F10','F3','F4','FZ','C3','C4','CZ','T7','T8','T9','T10', ...
              'P3','P4','PZ','P7','P8','O1','O2','OZ'};
C.ALIASES  = {'T3','T7'; 'T4','T8'; 'T5','P7'; 'T6','P8'};
C.EXCLUDE  = {'SO1','SO2'};
C.MASTOIDS = {'TP9','TP10'};                  % left, right
C.ORIGINAL_DROP_C4 = 'auto';                % 'auto' (use the mirror test) | true | false
C.MIRROR_MAX_CORR = -0.95; C.MIRROR_MAX_RATIO = 0.20;   % mirror test on 0.5-Hz high-passed N2
C.FS = 256; C.HYP_ONSET_SEC = 0;              % hypnogram epoch 1 onset (s) if the file has none
C.NUMERIC_STAGE_MAP = [0 0; 1 1; 2 2; 3 3; 4 4; 5 -1];   % FALLBACK only (label_key is used when present)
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
USE_PARFOR = true; FORCE_REBUILD = false;
INSPECT_ONLY = false;                         % true: print file contents + parsed hypnograms, compute nothing

C.FEAT_SUFFIX = ifelse(strcmp(C.MONTAGE, 'SCALP24'), '', ['_' C.MONTAGE]);
if isfolder(C.FUNC_DIR), addpath(C.FUNC_DIR); end
for d = [{C.OUT_DIR, C.IDX_DIR, C.TAB_DIR}, cellfun(@(r) fullfile(C.OUT_DIR, ['Features_' r C.FEAT_SUFFIX]), C.REFERENCES, 'UniformOutput', false)]
    if ~exist(d{1}, 'dir'), mkdir(d{1}); end
end
hasPCT = USE_PARFOR && ~isempty(ver('parallel')) && license('test', 'Distrib_Computing_Toolbox');
if hasPCT && ~INSPECT_ONLY && isempty(gcp('nocreate')), parpool('local'); end
F = make_filters(C);
F.useMex = exist('lz76_mex', 'file') == 3; F.useMexMom = exist('moments_mex', 'file') == 3;
FeatNames = feature_names(C);
fProc = @process_channel_anphy;

%% ============================ PARTICIPANTS ============================
sd = dir(fullfile(C.ANPHY_DIR, C.SUBJECT_PATTERN)); sd = sd([sd.isdir]);
assert(~isempty(sd), 'No participant folders %s in %s', C.SUBJECT_PATTERN, C.ANPHY_DIR);
INV = cell(numel(sd), 1); RDX = INV; tAll = tic;
for s = 1:numel(sd)
    sid = sd(s).name; fold = fullfile(sd(s).folder, sid);
    idxFile = fullfile(C.IDX_DIR, ['Index_' sid '.mat']);
    featFiles = cellfun(@(r) fullfile(C.OUT_DIR, ['Features_' r C.FEAT_SUFFIX], ['WinFeat_' sid '.mat']), C.REFERENCES, 'UniformOutput', false);
    if ~FORCE_REBUILD && ~INSPECT_ONLY && isfile(idxFile) && all(cellfun(@(f) isfile(f) && ismember('Done', who('-file', f)), featFiles))
        L = load(idxFile, 'Inv', 'RefDiag'); INV{s} = L.Inv; RDX{s} = L.RefDiag; fprintf('[%d/%d] %s [SKIP]\n', s, numel(sd), sid); continue;
    end
    tS = tic;
    % ---------- channel files ----------
    ff = dir(fullfile(fold, '*.mat'));
    lab = string(regexprep({ff.name}, ['^' sid '_|\.mat$'], '', 'ignorecase'));
    isHyp = contains(lab, "hypnogram", 'IgnoreCase', true);
    if ~any(isHyp), fprintf('[%d/%d] %s: [SKIP] no hypnogram file\n', s, numel(sd), sid); continue; end
    hypFile = fullfile(fold, ff(find(isHyp, 1)).name);
    ff = ff(~isHyp); lab = canon(lab(~isHyp), C);
    keepL = ~ismember(lab, string(C.EXCLUDE)); ff = ff(keepL); lab = lab(keepL);
    need = needed_labels(lab, C);
    miss = setdiff(string(montage_list(cellstr(string(C.SCALP24)), C)), lab, 'stable');
    if isempty(need) || ~any(ismember(need, string(C.SCALP24)))
        fprintf('[%d/%d] %s: [SKIP] none of the montage electrodes found. Labels seen: %s\n', s, numel(sd), sid, ...
            strjoin(lab(1:min(12, end)), ' ')); continue
    end
    if ~isempty(miss) && strcmp(C.MONTAGE, 'SCALP24'), fprintf('  %s: montage electrodes missing: %s\n', sid, strjoin(miss, ' ')); end
    if INSPECT_ONLY && s == 1
        fprintf('\n--- %s: contents of %s ---\n', sid, ff(1).name); whos('-file', fullfile(fold, ff(1).name));
        fprintf('--- contents of %s ---\n', [sid '_hypnogram.mat']); whos('-file', hypFile);
        Lk = load(hypFile); if isfield(Lk, 'label_key'), fprintf('--- label_key ---\n'); disp(Lk.label_key); end
    end
    [stage, t0, hypNote] = read_hyp_mat(hypFile, C);
    % unreadable (corrupt) channel files are treated as missing electrodes
    bad = false(size(need));
    for j = 1:numel(need)
        [x0, fs0] = read_channel_safe(fullfile(fold, ff(find(lab == need(j), 1)).name), C.FS);
        if ~isempty(x0), break; end
        bad(j) = true;
    end
    if isempty(x0), fprintf('[%d/%d] %s: [SKIP] no readable channel file\n', s, numel(sd), sid); continue; end
    nEpSig = floor((numel(x0) / fs0 - t0) / C.EPOCH_SEC);
    fprintf('[%d/%d] %s | %d channel files | hypnogram %s: %d epochs (W %d N1 %d N2 %d N3 %d REM %d other %d) | signal %.2f h = %d epochs | fs %g\n', ...
        s, numel(sd), sid, numel(lab), hypNote, numel(stage), sum(stage == 0), sum(stage == 1), sum(stage == 2), sum(stage == 3), ...
        sum(stage == 4), sum(stage < 0), numel(x0) / fs0 / 3600, nEpSig, fs0);
    if abs(nEpSig - numel(stage)) > 2, fprintf('  NOTE: signal and hypnogram differ by %d epochs (check onset)\n', nEpSig - numel(stage)); end
    if sum(stage == 1) > sum(stage == 2), fprintf(2, '  WARNING %s: N1 > N2 - implausible for a healthy night; check the stage mapping\n', sid); end
    assert(fs0 == C.FS, '%s: sampling rate %g Hz, expected %d Hz', sid, fs0, C.FS);
    if INSPECT_ONLY, continue; end
    nEp = min(numel(stage), nEpSig); stage = stage(1:nEp); nSamp = nEp * C.EPOCH_SEC * C.FS; i0 = round(t0 * C.FS);
    % ---------- load only the needed channels (parallel) ----------
    X = nan(nSamp, numel(need), 'single'); fns = arrayfun(@(n) fullfile(fold, ff(find(lab == n, 1)).name), need, 'UniformOutput', false);
    if hasPCT, parfor j = 1:numel(need), X(:, j) = crop(read_channel_safe(fns{j}, C.FS), i0, nSamp); end
    else, for j = 1:numel(need), X(:, j) = crop(read_channel_safe(fns{j}, C.FS), i0, nSamp); end, end
    bad = all(~isfinite(X), 1);
    if any(bad)
        fprintf(2, '  %s: unreadable file(s) treated as missing: %s\n', sid, strjoin(need(bad), ' '));
        X = X(:, ~bad); need = need(~bad);
    end
    names = cellstr(need(:));
    RefDiag = reference_diagnostic(X, names, stage, C, sid);
    fprintf('  reference check: %s\n', RefDiag.Verdict);
    gapS = any(~isfinite(reshape(X(:, 1), C.EPOCH_SEC * C.FS, nEp)), 1)';
    slp = find(ismember(stage, 1:4));
    Epochs = table((1:nEp)', (0:nEp-1)' * C.EPOCH_SEC, stage, gapS, ismember(stage, 0:4) & ~gapS, ...
        'VariableNames', {'Epoch','StartSec','Stage','HasGap','Valid'});
    Session = struct('Subject', sid, 'DateTag', 'Night1', 'Hypnogram', hypFile, 'OnsetSec', t0, 'Fs', C.FS, 'nEpochs', nEp, ...
        'DurationH', nEp * C.EPOCH_SEC / 3600, 'SessionType', 'FullNight', 'NightEpochs', [1 nEp], ...
        'SPTEpochs', [min([slp; nEp]) max([slp; 1])]);
    % ---------- derived signals for every reference -> one parallel feature pass ----------
    CHS = struct(); Y = {}; owner = []; jobLabel = strings(0, 1); notes = strings(1, numel(C.REFERENCES));
    for r = 1:numel(C.REFERENCES)
        [Yr, CHr, notes(r)] = rereference(X, names, C.REFERENCES{r}, RefDiag, C);
        if isempty(Yr), fprintf('  [%s] not available: %s\n', C.REFERENCES{r}, notes(r)); continue; end
        CHS.(C.REFERENCES{r}) = CHr; Y{end+1} = Yr; owner = [owner, repmat(r, 1, size(Yr, 2))]; jobLabel = [jobLabel; CHr.Label]; %#ok<AGROW>
    end
    Y = [Y{:}]; clear X Yr
    nBlk = nEp * C.EPOCH_SEC / C.BLOCK_SEC; nJ = size(Y, 2); Wc = cell(nJ, 1); Ac = cell(nJ, 1);
    jl = arrayfun(@(j) sprintf('%s %s', C.REFERENCES{owner(j)}, jobLabel(j)), 1:nJ, 'UniformOutput', false);
    pq = progress_start(nJ, sprintf('  %s features', sid), hasPCT);
    if hasPCT, parfor j = 1:nJ, [Wc{j}, Ac{j}] = fProc(Y(:, j), C, F, nBlk); send(pq, jl{j}); end
    else, for j = 1:nJ, [Wc{j}, Ac{j}] = process_channel_anphy(Y(:, j), C, F, nBlk); progress_tick(jl{j}); end, end
    GapBlk = any(~isfinite(reshape(Y(:, 1), C.BLOCK_N, nBlk)), 1)'; clear Y
    for r = find(ismember(1:numel(C.REFERENCES), owner))
        js = find(owner == r); CHr = CHS.(C.REFERENCES{r}); out = struct();
        for c = 1:numel(js), out.(char(CHr.VarName(c))) = Wc{js(c)}; end
        out.ArtOnline = [Ac{js}] | GapBlk; out.GapBlk = GapBlk; out.Channels = CHr; out.FeatNames = FeatNames;
        out.nBlk = nBlk; out.Reference = C.REFERENCES{r}; out.ReferenceNote = notes(r); out.Done = true;
        save(featFiles{r}, '-struct', 'out', '-v7.3');
        fprintf('  [%s] %d channels (%s) | online artifact flags %.1f%% of channel-windows\n', C.REFERENCES{r}, numel(js), notes(r), 100 * mean(out.ArtOnline(:)));
    end
    Inv = table(string(sid), nEp * C.EPOCH_SEC / 3600, numel(lab), sum(stage == 0), sum(stage == 1), sum(stage == 2), sum(stage == 3), ...
        sum(stage == 4), string(RefDiag.Verdict), 'VariableNames', {'Subject','Hours','nChannelFiles','W','N1','N2','N3','REM','ReferenceVerdict'});
    save(idxFile, 'Session', 'Epochs', 'CHS', 'RefDiag', 'Inv', '-v7.3');
    INV{s} = Inv; RDX{s} = RefDiag;
    fprintf('  done (%.1f min) | ETA %.1f h\n', toc(tS) / 60, toc(tAll) / s * (numel(sd) - s) / 3600);
end
if ~INSPECT_ONLY
    writetable(vertcat(INV{~cellfun('isempty', INV)}), fullfile(C.TAB_DIR, 'ANPHY_Session_Inventory.csv'));
    writetable(struct2table(vertcat(RDX{~cellfun('isempty', RDX)})), fullfile(C.TAB_DIR, 'ANPHY_Reference_Diagnostic.csv'));
end
fprintf('S07 complete (%.1f h).\n', toc(tAll) / 3600);

%% ============================ LOCAL FUNCTIONS ============================
function out = ifelse(c, a, b)
if c, out = a; else, out = b; end
end

function L = canon(L, C)
L = upper(strtrim(string(L)));
L = regexprep(L, '^EEG[_ \-]?|[_ \-]?(REF|AVG)$', '');
for a = 1:size(C.ALIASES, 1), L(L == C.ALIASES{a, 1}) = C.ALIASES{a, 2}; end
end

function need = needed_labels(lab, C)
mont = string(montage_list(cellstr(lab), C));
extra = ["FCZ","C3","C4", string(C.MASTOIDS)];
if ~ismember("FCZ", lab), extra = [extra, "FC1", "FC2"]; end         % FCz fallback = mean(FC1, FC2)
if any(strcmp(C.REFERENCES, 'Average')), extra = [extra, lab]; end
need = unique([mont, extra(ismember(extra, lab))], 'stable');
end

function x = crop(x, i0, n)
x = single(x(:)); x = x(min(numel(x) + 1, i0 + 1):end);
if numel(x) < n, x(end+1:n) = NaN; end
x = x(1:n);
end

function [x, fs] = read_channel_safe(f, fsDefault)
% read_channel_mat, but a corrupt / unreadable file returns empty instead of stopping the run
try, [x, fs] = read_channel_mat(f, fsDefault); catch, x = []; fs = fsDefault; end
end

function [x, fs] = read_channel_mat(f, fsDefault)
[x, fs] = find_signal(load(f)); if isnan(fs), fs = fsDefault; end
assert(~isempty(x), 'No signal vector found in %s', f);
end

function [x, fs] = find_signal(Q)
x = []; fs = NaN; fn = fieldnames(Q);
for i = 1:numel(fn)
    v = Q.(fn{i});
    if isstruct(v) && isscalar(v)
        [x2, fs2] = find_signal(v); if numel(x2) > numel(x), x = x2; end; if isnan(fs), fs = fs2; end
    elseif (isnumeric(v) || islogical(v)) && isscalar(v) && any(strcmpi(fn{i}, {'fs','srate','fsample','sampling_rate','samplingrate','sf','sr','freq'}))
        fs = double(v);
    elseif isnumeric(v) && isvector(v) && numel(v) > 1000 && numel(v) > numel(x)
        x = double(v(:));
    end
end
end

function [stage, t0, note] = read_hyp_mat(f, C)
% stage per 30-s epoch from a hypnogram .mat (vector / labels / table; per epoch or per sample)
Q = load(f); Q0 = Q; if isfield(Q, 'label_key'), Q = rmfield(Q, 'label_key'); end
[v, t0, src] = find_stages(Q, ''); note = src;
fsH = C.FS; if isfield(Q0, 'fs') && isscalar(Q0.fs), fsH = double(Q0.fs); end
if isfield(Q0, 'label_key')
    M = key_map(Q0.label_key);
    if ~isempty(M), C.NUMERIC_STAGE_MAP = M; note = note + " | label_key " + strjoin(compose('%g->%s', M(:, 1), stage_name(M(:, 2))'), ' ');
    else, note = note + " | label_key NOT understood -> fallback map"; end
end
if isnan(t0), t0 = C.HYP_ONSET_SEC; end
assert(~isempty(v), 'No stage vector found in %s', f);
if istable(v)                                               % start / duration table
    vn = v.Properties.VariableNames;
    js = find(~cellfun('isempty', regexpi(vn, 'stage|label|hyp|score', 'once')), 1);
    jt = find(~cellfun('isempty', regexpi(vn, 'start|onset|time', 'once')), 1);
    jd = find(~cellfun('isempty', regexpi(vn, 'dur', 'once')), 1);
    code = to_codes(v.(vn{js}), C);
    if isempty(jt), stage = code(:); note = note + " (table, per epoch)"; return; end
    st = double(v.(vn{jt})); du = repmat(C.EPOCH_SEC, numel(st), 1); if ~isempty(jd), du = double(v.(vn{jd})); end
    t0 = min(st); ee = []; cc = [];
    for i = 1:numel(st)
        n = max(1, round(du(i) / C.EPOCH_SEC));
        ee = [ee, round((st(i) - t0) / C.EPOCH_SEC) + (1:n)]; cc = [cc, repmat(code(i), 1, n)]; %#ok<AGROW>
    end
    stage = -ones(max(ee), 1); stage(ee) = cc; note = note + " (start/duration table)"; return
end
code = to_codes(v, C);
if numel(code) > 20 * 1500                                    % per-sample labels -> value at each epoch centre
    stage = code(round(((1:floor(numel(code) / (C.EPOCH_SEC * fsH))) - 0.5) * C.EPOCH_SEC * fsH));
    note = note + " (per sample)";
else
    stage = code(:); note = note + " (per epoch)";
end
stage = stage(:);
end

function M = key_map(K)
% [code stage] pairs from label_key, whichever way it is written:
%   (a) K.<StageName> = code         e.g. K.Wake = 0, K.N2 = 2
%   (b) K.<name with code> = 'label'  e.g. K.code_0 = 'W'
%   (c) two parallel arrays           e.g. K.codes = [0 1 ...], K.labels = {'W','N1',...}
%   (d) a containers.Map              code -> label or label -> code
M = zeros(0, 2);
if isa(K, 'containers.Map'), k = keys(K); v = values(K); K = struct('a_codes', {k}, 'b_labels', {v}); end
if ~isstruct(K) || ~isscalar(K), return; end
fn = fieldnames(K);
for i = 1:numel(fn)                                          % (a)
    v = K.(fn{i}); c = stage_code(fn{i});
    if isnumeric(v) && isscalar(v) && isfinite(c), M(end+1, :) = [double(v) c]; end %#ok<AGROW>
end
if ~isempty(M), return; end
for i = 1:numel(fn)                                          % (b)
    v = K.(fn{i});
    if ischar(v) || (isstring(v) && isscalar(v))
        c = stage_code(v); d = sscanf(regexprep(fn{i}, '[^0-9]', ' '), '%d');
        if isfinite(c) && ~isempty(d), M(end+1, :) = [d(end) c]; end %#ok<AGROW>
    end
end
if ~isempty(M), return; end
num = {}; txt = {};                                          % (c)
for i = 1:numel(fn)
    v = K.(fn{i});
    if iscell(v) && all(cellfun(@(x) isnumeric(x) && isscalar(x), v)), v = cell2mat(v); end
    if isnumeric(v) && numel(v) > 1, num{end+1} = double(v(:)); end %#ok<AGROW>
    if iscellstr(v) || (isstring(v) && numel(v) > 1) || iscategorical(v), txt{end+1} = string(v(:)); end %#ok<AGROW>
end
for a = 1:numel(num), for b = 1:numel(txt)
    if numel(num{a}) == numel(txt{b}) && isempty(M)
        c = arrayfun(@stage_code, txt{b}); M = [num{a}(isfinite(c)) c(isfinite(c))];
    end
end, end
end

function c = stage_code(t)
% stage code (0 W, 1 N1, 2 N2, 3 N3, 4 REM, -1 unscored) of a text label; NaN if not a stage name
t = upper(regexprep(char(string(t)), '[^A-Za-z0-9?]', '')); c = NaN;
t = regexprep(t, '^(SLEEP)?STAGE', '');
if any(strcmp(t, {'W','WAKE','WK','AWAKE','S0','SLEEPS0','0W'})), c = 0;
elseif any(strcmp(t, {'N1','NREM1','S1','SLEEPS1','STAGE1'})), c = 1;
elseif any(strcmp(t, {'N2','NREM2','S2','SLEEPS2','STAGE2'})), c = 2;
elseif any(strcmp(t, {'N3','NREM3','S3','S4','SLEEPS3','SLEEPS4','SWS','N4'})), c = 3;
elseif any(strcmp(t, {'R','REM','SLEEPREM','RAPIDEYEMOVEMENT'})), c = 4;
elseif any(strcmp(t, {'UNSCORED','UNKNOWN','MOVEMENT','MT','ARTIFACT','ARTEFACT','NOTSCORED','NONE','NAN','?','L','LIGHTS'})), c = -1;
end
end

function s = stage_name(c)
nm = ["?","W","N1","N2","N3","REM"]; s = nm(min(max(c(:)', -1), 4) + 2);
end

function [v, t0, src] = find_stages(Q, pre)
v = []; t0 = NaN; src = ""; fn = fieldnames(Q); best = -1;
for i = 1:numel(fn)
    x = Q.(fn{i}); nm = [pre fn{i}];
    if (isnumeric(x)) && isscalar(x) && ~isempty(regexpi(fn{i}, 'onset|start|offset|t0', 'once')), t0 = double(x); continue; end
    if isstruct(x) && isscalar(x)
        [v2, t2, s2] = find_stages(x, [nm '.']); if ~isempty(v2), sc = score_cand(v2, fn{i}); if sc > best, v = v2; src = s2; best = sc; end, end
        if isnan(t0), t0 = t2; end, continue
    end
    if ischar(x) && size(x, 1) > 50, x = cellstr(x); end            % char matrix of labels
    if istable(x) || ((isnumeric(x) || iscellstr(x) || isstring(x) || iscategorical(x)) && min(size(x)) == 1 && numel(x) > 50)
        sc = score_cand(x, fn{i}); if sc > best, v = x; src = string(nm); best = sc; end
    end
end
end

function sc = score_cand(x, name)
sc = 1 + 2 * ~isempty(regexpi(name, 'stage|hyp|label|score', 'once'));
if isnumeric(x), u = unique(x(isfinite(x))); sc = sc + (all(u == round(u)) && numel(u) <= 10); end
end

function c = to_codes(v, C)
if isnumeric(v) || islogical(v)
    v = double(v(:)); c = -ones(size(v));
    for k = 1:size(C.NUMERIC_STAGE_MAP, 1), c(v == C.NUMERIC_STAGE_MAP(k, 1)) = C.NUMERIC_STAGE_MAP(k, 2); end
    return
end
t = upper(strtrim(string(v(:)))); c = -ones(numel(t), 1);
c(ismember(t, ["W","WAKE","SLEEP-S0","0"])) = 0; c(ismember(t, ["N1","S1","SLEEP-S1","NREM1","1"])) = 1;
c(ismember(t, ["N2","S2","SLEEP-S2","NREM2","2"])) = 2; c(ismember(t, ["N3","S3","S4","SLEEP-S3","SLEEP-S4","NREM3","3"])) = 3;
c(ismember(t, ["R","REM","SLEEP-REM","4"])) = 4;
end

function R = reference_diagnostic(X, names, stage, C, sid)
% Recorded against (C3+C4)/2, C3 and C4 become mirror images (C3 + C4 ~ 0). Tested on up to
% 30 min of N2 after a zero-phase 0.5-Hz high-pass (offline diagnostic only - not part of the
% causal pipeline), 10-s filter edges discarded. Ratio = SD(C3+C4) / SD(C3-C4) (0 = perfect mirror).
% A perfect mirror is not expected even with this reference: per-channel amplifier noise,
% hardware filter mismatch and electrode-specific artifacts leave a small residual.
R = struct('Subject', string(sid), 'Corr_C3_C4', NaN, 'SumDiffRatio', NaN, 'SDratio_C3_C4', NaN, ...
    'Corr_C1_C2', NaN, 'HasFCz', any(strcmp(names, 'FCZ')), 'FlatChannels', "", 'Mirror', false, 'Verdict', "");
e = find(stage == 2); e = e(1:min(120, numel(e))); if isempty(e), e = find(stage >= 0, 120); end
seg = {}; [b, a] = butter(2, 0.5 / (C.FS / 2), 'high'); edge = 10 * C.FS;
cut = [0; find(diff(e(:)) > 1); numel(e)];                                % contiguous runs of epochs
for r = 1:numel(cut) - 1
    ee = e(cut(r) + 1:cut(r + 1)); ix = ((ee(1) - 1) * C.EPOCH_SEC * C.FS + 1):(ee(end) * C.EPOCH_SEC * C.FS);
    if numel(ix) <= 3 * edge, continue; end
    Z = double(X(ix, :)); Z(~isfinite(Z)) = 0; Z = filtfilt(b, a, Z); seg{end+1} = Z(edge + 1:end - edge, :); %#ok<AGROW>
end
if isempty(seg), R.Verdict = "no clean N2 stretch for the check"; return; end
Z = vertcat(seg{:});
sdv = std(Z, 0, 1); flat = names(sdv < C.ART_FLAT_REL * median(sdv));
R.FlatChannels = strjoin(string(flat), ' ');
k = @(n) find(strcmp(names, n), 1); i3 = k('C3'); i4 = k('C4');
if ~isempty(i3) && ~isempty(i4)
    a3 = Z(:, i3); a4 = Z(:, i4);
    R.Corr_C3_C4 = corr(a3, a4); R.SumDiffRatio = std(a3 + a4) / std(a3 - a4); R.SDratio_C3_C4 = std(a3) / std(a4);
end
if ~isempty(k('C1')) && ~isempty(k('C2')), R.Corr_C1_C2 = corr(Z(:, k('C1')), Z(:, k('C2'))); end
R.Mirror = R.Corr_C3_C4 <= C.MIRROR_MAX_CORR && R.SumDiffRatio <= C.MIRROR_MAX_RATIO;
if R.Mirror
    R.Verdict = sprintf("C3/C4 mirror images (r = %.3f, SD sum/diff = %.3f): consistent with a (C3+C4)/2 reference", R.Corr_C3_C4, R.SumDiffRatio);
elseif strlength(R.FlatChannels) > 0
    R.Verdict = "flat channel(s) " + R.FlatChannels + ": likely the recording reference";
else
    R.Verdict = sprintf("C3/C4 not mirrored (r = %.3f, SD sum/diff = %.3f)", R.Corr_C3_C4, R.SumDiffRatio);
end
end

function L = montage_list(eegNames, C)
if strcmp(C.MONTAGE, 'All'), L = eegNames(:)'; L = L(~ismember(L, C.EXCLUDE));
else, L = C.SCALP24(ismember(C.SCALP24, eegNames)); end
end

function F = make_filters(C)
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
F.artBB   = F.psdF >= C.ART_BB_BAND(1) & F.psdF <= C.ART_BB_BAND(2) & F.keep;
F.artMus  = F.psdF >= C.ART_MUS_BAND(1) & F.psdF <= C.ART_MUS_BAND(2);
end

function [Y, CH, note] = rereference(X, names, ref, RD, C)
mont = montage_list(names, C); note = ""; Y = []; CH = table();
col = @(n) find(strcmp(names, n), 1);
act = mont; refParts = repmat({{}}, 1, numel(act)); R = [];
switch ref
    case 'Original'
        drop = ifelse(ischar(C.ORIGINAL_DROP_C4), RD.Mirror, logical(C.ORIGINAL_DROP_C4));
        if drop && all(ismember({'C3','C4'}, act))
            act = setdiff(act, {'C4'}, 'stable'); refParts = repmat({{}}, 1, numel(act)); note = "C4 dropped (mirror of C3: 'C3' is effectively the C3-C4 derivation)";
        end
        act = setdiff(act, cellstr(split(RD.FlatChannels)), 'stable'); refParts = repmat({{}}, 1, numel(act));
        Y = X(:, cellfun(col, act)); if isempty(note), note = "as recorded"; end
    case 'FCz'
        r = col('FCZ'); rp = {'FCZ'};
        if isempty(r) && all(ismember({'FC1','FC2'}, names)), R = mean(X(:, [col('FC1') col('FC2')]), 2); rp = {'FC1','FC2'}; note = "FCz absent: mean(FC1,FC2)";
        elseif isempty(r), note = "no FCz, FC1/FC2"; return
        else, R = X(:, r); note = "minus FCz"; end
        act = setdiff(act, {'FCZ'}, 'stable'); refParts = repmat({rp}, 1, numel(act));
        Y = X(:, cellfun(col, act)) - R;
    case 'ContraMastoid'
        pr = C.MASTOIDS;
        if ~all(ismember(pr, names)), note = "no " + strjoin(string(pr), '/'); return; end
        act = setdiff(act, pr, 'stable'); Y = zeros(size(X, 1), numel(act), 'single');
        for j = 1:numel(act)
            num = sscanf(regexprep(act{j}, '^[A-Z]+', ''), '%d');
            if isempty(num), rp = pr; elseif mod(num, 2) == 1, rp = pr(2); else, rp = pr(1); end
            Y(:, j) = X(:, col(act{j})) - mean(X(:, cellfun(col, rp)), 2); refParts{j} = rp;
        end
        note = "contralateral " + strjoin(string(pr), '/');
    case 'Average'
        eeg = ~ismember(names, cellstr(split(RD.FlatChannels)));
        R = mean(X(:, eeg), 2, 'omitnan'); Y = X(:, cellfun(col, act)) - R;
        refParts = repmat({names(eeg)}, 1, numel(act)); note = sprintf("average of %d electrodes", sum(eeg));
end
n = numel(act);
CH = table(string(act(:)), compose("ch%03d", (1:n)'), repmat("Scalp", n, 1), region_of(act(:), C), ...
    repmat(string(ref), n, 1), string(act(:)), refParts(:), ...
    'VariableNames', {'Label','VarName','Modality','ScalpRegion','Reference','Active','RefParts'});
end

function r = region_of(L, C)
r = strings(numel(L), 1); g = fieldnames(C.SCALP_GROUPS);
for i = 1:numel(L)
    for k = 1:numel(g), if any(strcmp(C.SCALP_GROUPS.(g{k}), L{i})), r(i) = g{k}; end, end
    if r(i) == ""
        p = regexp(L{i}, '^[A-Z]+', 'match', 'once');
        if any(strcmp(p, {'FP','AF','N','NZ'})), r(i) = "Scalp_FrontoPolar";
        elseif any(strcmp(p, {'F','FC','C','CP'})), r(i) = "Scalp_Central";
        elseif any(strcmp(p, {'FT','T','TP'})), r(i) = "Scalp_Temporal";
        else, r(i) = "Scalp_Posterior"; end
    end
end
end

function [W, artW] = process_channel_anphy(x, C, F, nBlk)
% S01 process_channel_causal + causal online artifact flags from the same block spectra
B = C.BLOCK_N; nS = nBlk * B;
x = double(x(:)); x(~isfinite(x)) = 0;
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
    xe = fc(F.sosBS, fc(F.sosHP, x(ea:eb)));
    cols = b1:b2;
    Sg = block_stats(xe, keep, B, numel(cols), C, F, fc);
    BS.PSD(:, cols) = Sg.PSD; BS.LZC(cols) = Sg.LZC; BS.HFD(cols) = Sg.HFD;
    BS.BandP(:, cols) = Sg.BandP; BS.BandSd2(:, cols) = Sg.BandSd2; BS.BandSdd2(:, cols) = Sg.BandSdd2;
    BS.BandPE(:, cols) = Sg.BandPE;
    for i = 1:numel(bbF), BS.BB.(bbF{i})(cols) = Sg.BB.(bbF{i}); end
    BS.BB.PE(:, cols) = Sg.BB.PE;
end
A = agg_windows(BS, C);
Wm = stats_to_features(A, C.WIN_BLOCKS * B, C.WIN_BLOCKS, C, F);
Wm(:, 1:C.WIN_BLOCKS-1) = NaN;
W = single(Wm)';
% ---- online artifact flags (causal running medians) ----
nMed = round(C.ART_MEDIAN_MIN * 60 / C.BLOCK_SEC);
pbb = sum(BS.PSD(F.artBB, :), 1)'; pmu = sum(BS.PSD(F.artMus, :), 1)';
v = BS.BB.S2' / B - (BS.BB.S1' / B).^2;
mbb = movmedian(pbb, [nMed - 1 0]); mmu = movmedian(pmu, [nMed - 1 0]); mv = movmedian(v, [nMed - 1 0]);
blk = pbb > C.ART_BB_MULT * mbb | pmu > C.ART_MUS_MULT * mmu | v < C.ART_FLAT_REL * mv;
artW = movmax(double(blk), [C.WIN_BLOCKS - 1 0]) > 0;
end

function A = agg_windows(BS, C)
f = @(M) movsum(M, [C.WIN_BLOCKS-1 0], 2);
fn = {'PSD','LZC','HFD','BandP','BandSd2','BandSdd2','BandPE'};
for i = 1:numel(fn), A.(fn{i}) = f(BS.(fn{i})); end
bb = fieldnames(BS.BB);
for i = 1:numel(bb), A.BB.(bb{i}) = f(BS.BB.(bb{i})); end
end

%% ===================== VERBATIM FROM S01 =====================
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

function s = fmt_dur(sec)
if ~isfinite(sec), s = '--'; return; end
h = floor(sec / 3600); m = floor(mod(sec, 3600) / 60);
s = sprintf('%dh%02dm', h, m);
end