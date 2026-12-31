function L = config_local()
%CONFIG_LOCAL  Local folders. Copy this file to config_local.m and edit the
%   paths below; config_local.m is listed in .gitignore and stays on your machine.
L.PREP_DIR  = fullfile('path', 'to', 'preprocessed_patient_data');   % contains Index/ and Bipolar_256Hz/
L.OUT_DIR   = fullfile('path', 'to', 'results');
L.ANPHY_DIR = fullfile('path', 'to', 'ANPHY_256Hz');                 % one folder per participant
end
