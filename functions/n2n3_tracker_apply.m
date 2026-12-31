function OUT = n2n3_tracker_apply(MODEL, WF, CH, ArtOnline)
%N2N3_TRACKER_APPLY  Run the released scalp tracker (S11) on causal window features.
%   OUT = n2n3_tracker_apply(MODEL, WF, CH)
%   OUT = n2n3_tracker_apply(MODEL, WF, CH, ArtOnline)
%   MODEL     : struct saved by S11 (ANPHY_Scalp_N2N3_Tracker_<Ref>.mat)
%   WF        : struct with one [nBlk x 56] matrix per channel; row b is the
%               10-s window ending at 2*b s, columns in MODEL.FeatNames56 order,
%               computed with the S07 feature engine (256 Hz, MODEL.Reference
%               reference, electrodes from MODEL.Electrodes)
%   CH        : table with VarName (field name in WF) and ScalpRegion (one of
%               MODEL.ScalpRegions) for every channel
%   ArtOnline : optional [nBlk x nCh] logical online artifact / gap flags (S07);
%               flagged windows do not update the running normalization and
%               the channel is left out of the montage average
%   OUT.TEnd   window end times (s)
%   OUT.Post   confidence-weighted montage posterior [nBlk x 5] (W N1 N2 N3 REM)
%   OUT.HMM    online forward-HMM posterior
%   OUT.GRU    GRU stage probabilities, one cell per MODEL.HorizonsEpochs
%   OUT.pN2N3  current-epoch N2+N3 probability (GRU, k = 0)
%   OUT.On     simulated control-rule state (MODEL.ControlRule)
%   The first MODEL.Normalization.CalibMin minutes initialise the running
%   normalization and should not be used for decisions.
C = MODEL.FeatureEngine; K = numel(MODEL.StageCodes);
vn = cellstr(string(CH.VarName)); nC = numel(vn);
nBlk = size(WF.(vn{1}), 1);
if nargin < 4 || isempty(ArtOnline), ArtOnline = false(nBlk, nC); end
TEnd = (1:nBlk)' * C.BLOCK_SEC;
calibN = round(MODEL.Normalization.CalibMin * 60 / C.BLOCK_SEC);
ok = (1:nBlk)' >= C.WIN_BLOCKS;
col = cellfun(@(b) find(strcmp(MODEL.FeatNames56, ['SP_logBP_' b]), 1), C.BAND_NAMES);
[ia, ib] = find(triu(true(numel(col)), 1));
sWP = zeros(nBlk, K); sW = zeros(nBlk, 1);
for c = 1:nC
    X = double(WF.(vn{c})); X = [X, X(:, col(ia)) - X(:, col(ib))];   % 56 features + 28 band ratios
    Z = causal_norm(X, ok & ~ArtOnline(:, c), calibN, C);
    ind = single(string(CH.ScalpRegion(c)) == string(MODEL.ScalpRegions));
    [~, p] = predict(MODEL.Forest, [Z, repmat(ind, nBlk, 1)]);
    p = double(single(p));
    w = (1 - (-sum(p .* log(max(p, 1e-12)), 2) / log(K)) + 1e-3) .* double(~ArtOnline(:, c));
    sWP = sWP + p .* w; sW = sW + w;
end
Post = sWP ./ sW; Post(sW <= 0, :) = 1 / K;
Post = double(single(Post));
OUT.TEnd = TEnd; OUT.Post = Post;
OUT.HMM = hmm_forward(Post, MODEL.A2, MODEL.Prior);
eW = ceil(TEnd / C.EPOCH_SEC); phase = TEnd - (eW - 1) * C.EPOCH_SEC;
Xg = [Post'; phase' / C.EPOCH_SEC; TEnd' / 36000];
OUT.GRU = cell(1, numel(MODEL.HorizonsEpochs));
for h = 1:numel(MODEL.HorizonsEpochs), OUT.GRU{h} = gru_predict(MODEL.GRU{h}, Xg, K); end
tg = ismember(MODEL.StageCodes, MODEL.TargetN2N3);
OUT.pN2N3 = sum(OUT.GRU{MODEL.HorizonsEpochs == 0}(:, tg), 2);
R = MODEL.ControlRule;
OUT.On = gate(OUT.pN2N3, R.On, R.Off, R.ConsecutiveUpdates);
end

function P = gru_predict(net, X, K)
Y = predict(net, {X});
P = Y{1};
if size(P, 1) ~= K, P = P'; end
P = double(P');                               % T x K
end

%% ---- verbatim from S08 ----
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

function alpha = hmm_forward(E, A, p0)
[T, K] = size(E); E(~all(isfinite(E), 2), :) = 1;
alpha = zeros(T, K); a = p0(:)' .* E(1, :); a = a / sum(a); alpha(1, :) = a;
for t = 2:T
    a = (a * A) .* E(t, :); s = sum(a);
    if s <= 0, a = ones(1, K) / K; else, a = a / s; end
    alpha(t, :) = a;
end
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
