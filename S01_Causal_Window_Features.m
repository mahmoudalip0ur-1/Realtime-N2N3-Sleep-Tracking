%% S01_Causal_Window_Features.m
% Causal window features for every patient channel.
%   Every 2 s, the 10-s window ending at that moment (5 x 2-s blocks) is
%   described by 56 features (broadband Hjorth parameters, moments, line
%   length, zero crossings, permutation entropy, Lempel-Ziv complexity, Higuchi
%   fractal dimension; band powers, relative powers, spectral entropy, SEF95,
%   centroid, aperiodic exponent/offset, 30-45 Hz slope; per-band Hjorth and
%   permutation entropy). Filtering is causal (forward second-order sections:
%   0.3-Hz high-pass, 58-62 Hz band-stop, eight band-passes), applied in 1-h
%   segments that start 60 s earlier on past data. The only look-ahead is the
%   2 samples (8 ms) that close the last order-3 ordinal pattern of a block.
%   The 28 band-power ratios are added at load time (S02).
% INPUT : <PREP_DIR>/Index/Index_Sub<ID>_<Tag>.mat
%         <PREP_DIR>/Bipolar_256Hz/Bipolar256_Sub<ID>_<Tag>.mat (README, "Input data")
% OUTPUT: <OUT_DIR>/Window_Features/WinFeat_Sub<ID>_<Tag>.mat
%         one [nBlocks x 56] single matrix per channel; resumable per channel
% Optional compiled lz76_mex / moments_mex in functions/ give identical results.
% Folders are set in config_local.m; everything else is in this script.
% =========================================================================
clear; clc; close all;
CFG = config_study();               % local folders: config_local.m

%% ============================ CONFIGURATION ============================
C.PREP_DIR  = CFG.PREP_DIR;
C.IDX_DIR   = fullfile(C.PREP_DIR, 'Index');
C.SIG_DIR   = fullfile(C.PREP_DIR, 'Bipolar_256Hz');
C.OUT_DIR   = CFG.OUT_DIR;
C.WF_DIR    = fullfile(C.OUT_DIR, 'Window_Features');
C.FUNC_DIR  = CFG.FUNC_DIR;
C.FS        = 256;
C.EPOCH_SEC = 30;
C.BLOCK_N   = 512;                 % 2-s blocks
C.WIN_BLOCKS = 5;                  % 10-s causal window, updated every 2 s
C.HP_HZ     = 0.3;
C.NOTCH_HZ  = [58 62];
C.BANDS     = [0.5 2; 2 4; 4 8; 8 12; 12 16; 16 30; 30 58; 62 118];
C.BAND_NAMES = {'SO','Delta','Theta','Alpha','Sigma','Beta','Gamma','HGamma'};
C.BAND_FILT_ORDER = 3;
C.PSD_FMAX  = 118;
C.APER_FIT_HZ = [2 40];
C.SLOPE_HI_HZ = [30 45];
C.HFD_KMAX  = 8;
C.LZC_STRIDE = 1;
C.SEG_BLOCKS = 1800;               % 1-h processing segments
C.WARMUP_SEC = 60;                 % causal filter warm-up on past data
USE_PARFOR    = true;
N_WORKERS     = 0;                 % 0 = automatic (cores and free RAM)
GB_PER_WORKER = 1.0;
BATCH_MULT    = 3;                 % channels per write = BATCH_MULT x workers
FORCE_REBUILD = false;

if ~exist(C.WF_DIR, 'dir'), mkdir(C.WF_DIR); end
if isfolder(C.FUNC_DIR), addpath(C.FUNC_DIR); end
useMex = exist('lz76_mex', 'file') == 3; useMexMom = exist('moments_mex', 'file') == 3;
fprintf('LZC: %s | statistics: %s\n', ifelse(useMex, 'lz76_mex', 'MATLAB'), ifelse(useMexMom, 'moments_mex', 'MATLAB'));
hasPCT = USE_PARFOR && ~isempty(ver('parallel')) && license('test', 'Distrib_Computing_Toolbox');
nCores = feature('numcores'); freeGB = NaN;
if ispc, [~, sysm] = memory; freeGB = sysm.PhysicalMemory.Available / 2^30; end
if hasPCT
    clus = parcluster('local'); nW = N_WORKERS;
    if nW == 0, nW = nCores; if isfinite(freeGB), nW = max(1, min(nW, floor(freeGB / GB_PER_WORKER))); end, end
    nW = min(nW, clus.NumWorkers); pl = gcp('nocreate');
    if isempty(pl) || pl.NumWorkers ~= nW, delete(pl); pl = parpool(clus, nW); end
end
nWk = 1; if hasPCT, nWk = gcp('nocreate').NumWorkers; end
fprintf('Hardware: %d cores | %.1f GB free | %s with %d worker(s)\n', nCores, freeGB, ifelse(hasPCT, 'parfor', 'serial'), nWk);
fProc = @process_channel_causal;
BATCH = BATCH_MULT * nWk;

%% ---------------- filters / constants ----------------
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
tAll = tic; nDoneS = 0; nTodoS = numel(idxFiles);
for iF = 1:numel(idxFiles)
    I = load(fullfile(C.IDX_DIR, idxFiles(iF).name), 'Session', 'Channels');
    S = I.Session; CH = I.Channels;
    outFile = fullfile(C.WF_DIR, sprintf('WinFeat_Sub%s_%s.mat', S.Subject, S.DateTag));
    sigFile = fullfile(C.SIG_DIR, sprintf('Bipolar256_Sub%s_%s.mat', S.Subject, S.DateTag));
    fprintf('[%d/%d] Sub%s | %s ', iF, numel(idxFiles), S.Subject, S.DateTag);
    if FORCE_REBUILD && isfile(outFile), delete(outFile); end
    done = false(height(CH), 1);
    if isfile(outFile)
        v = who('-file', outFile);
        if ismember('Done', v), fprintf('[SKIP] complete\n'); nTodoS = nTodoS - 1; continue; end
        done = ismember(cellstr(CH.VarName), v);
    end
    nBlk = S.nEpochs * C.EPOCH_SEC / 2;
    mo = matfile(outFile, 'Writable', true);
    todo = find(~done); tS = tic; nRun = 0;
    fprintf('\n  %d channels (%d done before), %.1f h, %d windows\n', height(CH), sum(done), S.DurationH, nBlk);
    for b0 = 1:BATCH:numel(todo)
        idx = todo(b0:min(b0 + BATCH - 1, numel(todo)));
        vn = cellstr(CH.VarName(idx)); lab = CH.Label(idx); nB = numel(idx); Wn = cell(nB, 1);
        if hasPCT
            q = parallel.pool.DataQueue; afterEach(q, @(m) fprintf('%s', m));
            parfor r = 1:nB
                Sx = load(sigFile, vn{r}); t0 = tic;
                Wn{r} = fProc(Sx.(vn{r}), C, F, nBlk);
                send(q, sprintf('    %-26s %6.1f s\n', lab(r), toc(t0)));
            end
        else
            for r = 1:nB
                Sx = load(sigFile, vn{r}); t0 = tic;
                Wn{r} = process_channel_causal(Sx.(vn{r}), C, F, nBlk);
                fprintf('    %-26s %6.1f s\n', lab(r), toc(t0));
            end
        end
        for r = 1:nB, mo.(vn{r}) = Wn{r}; end
        nRun = nRun + nB; el = toc(tS);
        fprintf('  written %d/%d channels | %s elapsed | ETA session %s\n', sum(done) + nRun, height(CH), fmt_dur(el), ...
            fmt_dur(el / nRun * (numel(todo) - nRun)));
    end
    mo.FeatNames = FeatNames; mo.Channels = CH; mo.nBlk = nBlk; mo.WinEndSec = (1:nBlk)' * 2;
    mo.PARAMS = struct('FILTER', 'causal sosfilt (1-h segments, 60-s warm-up)', 'WIN_SEC', 10, 'STEP_SEC', 2, 'BANDS', C.BANDS);
    mo.Done = true; clear mo
    nDoneS = nDoneS + 1;
    fprintf('  session complete (%s) | sessions %d/%d | ETA all %s\n', fmt_dur(toc(tS)), nDoneS, nTodoS, ...
        fmt_dur(toc(tAll) / nDoneS * (nTodoS - nDoneS)));
end
fprintf('Causal window features complete.\n');

%% ============================ LOCAL FUNCTIONS ============================
function out = ifelse(c, a, b)
if c, out = a; else, out = b; end
end

function W = process_channel_causal(x, C, F, nBlk)
% x: single column (whole recording). Returns [nBlk x 56] single, window b = blocks b-4..b.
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
    ea = max(1, a - wu); eb = min(nS, b + 2);                 % past warm-up; 2 samples close the last ordinal pattern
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
A = agg_windows(BS, C);
Wm = stats_to_features(A, C.WIN_BLOCKS * B, C.WIN_BLOCKS, C, F);
Wm(:, 1:C.WIN_BLOCKS-1) = NaN;
W = single(Wm)';
end

function A = agg_windows(BS, C)
f = @(M) movsum(M, [C.WIN_BLOCKS-1 0], 2);                    % causal: blocks b-4..b
fn = {'PSD','LZC','HFD','BandP','BandSd2','BandSdd2','BandPE'};
for i = 1:numel(fn), A.(fn{i}) = f(BS.(fn{i})); end
bb = fieldnames(BS.BB);
for i = 1:numel(bb), A.BB.(bb{i}) = f(BS.BB.(bb{i})); end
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

function s = time_breakdown(T)
s = sprintf('(SS %.0f | LZC %.0f | HFD %.0f | filt %.0f | mom %.0f | PSD %.0f s)', T.ss, T.lzc, T.hfd, T.filt, T.mom, T.psd);
end

function T = mean_timing(Tc)
fn = fieldnames(Tc{1});
for i = 1:numel(fn), T.(fn{i}) = mean(cellfun(@(t) t.(fn{i}), Tc)); end
end

function s = fmt_dur(sec)
if ~isfinite(sec), s = '--'; return; end
h = floor(sec / 3600); m = floor(mod(sec, 3600) / 60);
s = sprintf('%dh%02dm', h, m);
end

