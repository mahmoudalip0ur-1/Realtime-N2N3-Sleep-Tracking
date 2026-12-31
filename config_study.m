function CFG = config_study()
%CONFIG_STUDY  Folders used by S01-S11.
%   Reads config_local.m (not tracked by git). Create it once by copying
%   config_local_TEMPLATE.m to config_local.m and setting your own folders.
assert(exist('config_local', 'file') == 2, ...
    'config_local.m not found: copy config_local_TEMPLATE.m to config_local.m and set your folders.');
L = config_local();
CFG.PREP_DIR      = L.PREP_DIR;                         % preprocessed patient data: Index/, Bipolar_256Hz/
CFG.OUT_DIR       = L.OUT_DIR;                          % all results
CFG.ANPHY_DIR     = L.ANPHY_DIR;                        % ANPHY-Sleep, converted to 256-Hz .mat files
CFG.ANPHY_OUT_DIR = fullfile(L.OUT_DIR, 'ANPHY_External');
CFG.FUNC_DIR      = fullfile(fileparts(mfilename('fullpath')), 'functions');
end
