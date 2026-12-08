clc; clear; close all;

%% 0. 唤醒 EEGLAB 环境 (确保 CleanLine 路径已加载)
% 如果您的 MATLAB 路径中已经长期配置好 eeglab，可注释掉此行
try
    eeglab nogui; 
catch
    warning('未检测到 EEGLAB。请确保 EEGLAB 和 CleanLine 插件已安装并添加到路径。');
end

%% 1. 设置路径
RawDir = './project_root\双极分析\on';
SaveDir = fullfile(RawDir, 'Processed_Step1_AutoCleaned'); 
if ~exist(SaveDir, 'dir'), mkdir(SaveDir); end
DirList = dir(fullfile(RawDir, '*.mat'));
FileNames = {DirList.name};

%% 2. 参数设置
target_srate = 250;   
crop_sec     = 5;     
winsor_uv    = 5000;  
hp_freq      = 1;     
% notch_freq 被移除，替换为 CleanLine 参数
fallback_srate = 1000; 

%% 3. 循环处理
for m = 1:length(FileNames)
    fullPath = fullfile(RawDir, FileNames{m});
    fprintf('正在处理 %d/%d: %s ... \n', m, length(FileNames), FileNames{m});
    
    load(fullPath, 'data');
    rawdata = double(data{1,1}); 
    if size(rawdata, 1) > size(rawdata, 2), rawdata = rawdata'; end
    
    % ========================================================
    % 提取采样率
    % ========================================================
    srate_orig = [];
    if length(data) >= 5
        srate_str = data{1,5};
        if ischar(srate_str)
            srate_orig = str2double(regexp(srate_str, '[\d\.]+', 'match', 'once'));
        elseif isnumeric(srate_str)
            srate_orig = double(srate_str);
        end
    end
    
    if isempty(srate_orig) || isnan(srate_orig) || srate_orig <= 0
        srate_orig = fallback_srate; 
        fprintf('  [警告] 无法读取采样率，强制使用备用值 %d Hz\n', srate_orig);
    else
        fprintf('  [信息] 成功读取原始采样率: %d Hz\n', srate_orig);
    end
    
    % ========================================================
    % 【步骤 0】: 填补 NaN 
    % ========================================================
    if any(isnan(rawdata(:)))
        nan_count = sum(isnan(rawdata(:)));
        rawdata = fillmissing(rawdata, 'linear', 2);
        rawdata(isnan(rawdata)) = 0;
        fprintf('  [修复] 填补了 %d 个 NaN.\n', nan_count);
    end
    
    % ========================================================
    % 【步骤 1】: 1Hz 高通去直流 (使用 SOS 防崩溃结构)
    % ========================================================
    Wn_hp = hp_freq / (srate_orig / 2);
    if Wn_hp <= 0, Wn_hp = 1e-4; end
    [z_hp, p_hp, k_hp] = butter(4, Wn_hp, 'high');
    [sos_hp, g_hp] = zp2sos(z_hp, p_hp, k_hp);
    fprintf('  [预处理] 执行 1Hz SOS高通滤波 (修正基线)...\n');
    rawdata = filtfilt(sos_hp, g_hp, rawdata')'; 
    
    % ========================================================
    % 【步骤 2】: 极值缩尾处理 (Winsorizing)
    % ========================================================
    rawdata(rawdata > winsor_uv) = winsor_uv;
    rawdata(rawdata < -winsor_uv) = -winsor_uv;
    fprintf('  [去极值] 已将异常尖峰限制在 ±%d uV 内\n', winsor_uv);
    
    % ========================================================
    % 【步骤 3】: 95Hz 抗混叠低通滤波
    % ========================================================
    if srate_orig > 220 
        Wn_lp = 95 / (srate_orig / 2);
        if Wn_lp >= 1, Wn_lp = 0.99; end 
        [z_lp, p_lp, k_lp] = butter(6, Wn_lp, 'low');
        [sos_lp, g_lp] = zp2sos(z_lp, p_lp, k_lp);
        fprintf('  [防混叠] 执行 95Hz SOS低通滤波 (阻断高频伪迹)...\n');
        rawdata = filtfilt(sos_lp, g_lp, rawdata')'; 
    end

    % ========================================================
    % 【步骤 3.5】: 心电伪迹模板减法 (交互式)
    % ========================================================
    % fprintf('  [ECG] 启动心电伪迹模板减法 (自动模式, 无弹窗)...\n');
    % rawdata = ecg_template_removal(rawdata, srate_orig, FileNames{m}, true);
    % fprintf('  [ECG] 心电伪迹处理完成.\n');

    % ========================================================
    % 【步骤 4】: 安全降采样 (Resample)
    % ========================================================
    if abs(srate_orig - target_srate) > 1
        [P, Q] = rat(target_srate / srate_orig);
        data_resampled = resample(rawdata', P, Q)';
        srate = target_srate;
        fprintf('  -> 降采样: %d Hz -> %d Hz\n', srate_orig, srate);
    else
        data_resampled = rawdata;
        srate = srate_orig;
    end
    
    % ========================================================
    % 【步骤 5】: 裁剪开头
    % ========================================================
    cut_pnts = round(crop_sec * srate);
    if size(data_resampled, 2) > cut_pnts
        data_cropped = data_resampled(:, cut_pnts+1:end);
    else
        data_cropped = data_resampled;
    end
    fprintf('  -> 已裁剪开头 %d 秒数据\n', crop_sec);
    
    % ========================================================
    % 【步骤 6】: 调用 EEGLAB CleanLine 进行自适应工频去除
    % ========================================================
    fprintf('  [CleanLine] 正在执行多锥形窗自适应 50Hz/100Hz 伪影拔除...\n');
    
    % 1. 构建临时的 EEGLAB 数据结构
    EEG = eeg_emptyset;
    EEG.data   = data_cropped;
    EEG.srate  = srate;
    EEG.nbchan = size(data_cropped, 1);
    EEG.pnts   = size(data_cropped, 2);
    EEG.trials = 1;
    EEG.xmax   = EEG.pnts / EEG.srate;
    EEG = eeg_checkset(EEG);
    
    % 2. 执行 pop_cleanline
    % 由于 target_srate = 250Hz，Nyquist = 125Hz，仅清除 50 和 100Hz。
    % 屏蔽了大量图形输出以实现无缝静默批处理。
    EEG = pop_cleanline(EEG, ...
        'bandwidth', 2, ...
        'chanlist', 1:EEG.nbchan, ...
        'computepower', 0, ...
        'linefreqs', [50 100], ... 
        'normSpectrum', 0, ...
        'p', 0.01, ...
        'pad', 2, ...
        'plotfigures', 0, ...
        'scanforlines', 1, ...
        'sigtype', 'Channels', ...
        'tau', 100, ...
        'verb', 0, ...       % 关闭大部分控制台冗长输出
        'winsize', 4, ...
        'winstep', 1);
        
    data_filtered = EEG.data;
    fprintf('  -> CleanLine 执行完毕\n');
    
    %% 保存结果
    data_new = data;
    data_new{1,1} = data_filtered;
    data_new{1,5} = srate; 
    save(fullfile(SaveDir, FileNames{m}), 'data_new');
end

fprintf('------------------------------------------------\n');
fprintf('重构流水线预处理 (CleanLine 进阶版) 已全部完成！\n');














clc; clear; close all;

%% 0. 唤醒 EEGLAB 环境 (确保 CleanLine 路径已加载)
% 如果您的 MATLAB 路径中已经长期配置好 eeglab，可注释掉此行
try
    eeglab nogui; 
catch
    warning('未检测到 EEGLAB。请确保 EEGLAB 和 CleanLine 插件已安装并添加到路径。');
end

%% 1. 设置路径
RawDir = './project_root\双极分析\off';
SaveDir = fullfile(RawDir, 'Processed_Step1_AutoCleaned'); 
if ~exist(SaveDir, 'dir'), mkdir(SaveDir); end
DirList = dir(fullfile(RawDir, '*.mat'));
FileNames = {DirList.name};

%% 2. 参数设置
target_srate = 250;   
crop_sec     = 5;     
winsor_uv    = 5000;  
hp_freq      = 1;     
% notch_freq 被移除，替换为 CleanLine 参数
fallback_srate = 1000; 

%% 3. 循环处理
for m = 1:length(FileNames)
    fullPath = fullfile(RawDir, FileNames{m});
    fprintf('正在处理 %d/%d: %s ... \n', m, length(FileNames), FileNames{m});
    
    load(fullPath, 'data');
    rawdata = double(data{1,1}); 
    if size(rawdata, 1) > size(rawdata, 2), rawdata = rawdata'; end
    
    % ========================================================
    % 提取采样率
    % ========================================================
    srate_orig = [];
    if length(data) >= 5
        srate_str = data{1,5};
        if ischar(srate_str)
            srate_orig = str2double(regexp(srate_str, '[\d\.]+', 'match', 'once'));
        elseif isnumeric(srate_str)
            srate_orig = double(srate_str);
        end
    end
    
    if isempty(srate_orig) || isnan(srate_orig) || srate_orig <= 0
        srate_orig = fallback_srate; 
        fprintf('  [警告] 无法读取采样率，强制使用备用值 %d Hz\n', srate_orig);
    else
        fprintf('  [信息] 成功读取原始采样率: %d Hz\n', srate_orig);
    end
    
    % ========================================================
    % 【步骤 0】: 填补 NaN 
    % ========================================================
    if any(isnan(rawdata(:)))
        nan_count = sum(isnan(rawdata(:)));
        rawdata = fillmissing(rawdata, 'linear', 2);
        rawdata(isnan(rawdata)) = 0;
        fprintf('  [修复] 填补了 %d 个 NaN.\n', nan_count);
    end
    
    % ========================================================
    % 【步骤 1】: 1Hz 高通去直流 (使用 SOS 防崩溃结构)
    % ========================================================
    Wn_hp = hp_freq / (srate_orig / 2);
    if Wn_hp <= 0, Wn_hp = 1e-4; end
    [z_hp, p_hp, k_hp] = butter(4, Wn_hp, 'high');
    [sos_hp, g_hp] = zp2sos(z_hp, p_hp, k_hp);
    fprintf('  [预处理] 执行 1Hz SOS高通滤波 (修正基线)...\n');
    rawdata = filtfilt(sos_hp, g_hp, rawdata')'; 
    
    % ========================================================
    % 【步骤 2】: 极值缩尾处理 (Winsorizing)
    % ========================================================
    rawdata(rawdata > winsor_uv) = winsor_uv;
    rawdata(rawdata < -winsor_uv) = -winsor_uv;
    fprintf('  [去极值] 已将异常尖峰限制在 ±%d uV 内\n', winsor_uv);
    
    % ========================================================
    % 【步骤 3】: 95Hz 抗混叠低通滤波
    % ========================================================
    if srate_orig > 220 
        Wn_lp = 95 / (srate_orig / 2);
        if Wn_lp >= 1, Wn_lp = 0.99; end 
        [z_lp, p_lp, k_lp] = butter(6, Wn_lp, 'low');
        [sos_lp, g_lp] = zp2sos(z_lp, p_lp, k_lp);
        fprintf('  [防混叠] 执行 95Hz SOS低通滤波 (阻断高频伪迹)...\n');
        rawdata = filtfilt(sos_lp, g_lp, rawdata')'; 
    end

    % ========================================================
    % 【步骤 3.5】: 心电伪迹模板减法 (交互式)
    % ========================================================
    % fprintf('  [ECG] 启动心电伪迹模板减法 (自动模式, 无弹窗)...\n');
    % rawdata = ecg_template_removal(rawdata, srate_orig, FileNames{m}, true);
    % fprintf('  [ECG] 心电伪迹处理完成.\n');

    % ========================================================
    % 【步骤 4】: 安全降采样 (Resample)
    % ========================================================
    if abs(srate_orig - target_srate) > 1
        [P, Q] = rat(target_srate / srate_orig);
        data_resampled = resample(rawdata', P, Q)';
        srate = target_srate;
        fprintf('  -> 降采样: %d Hz -> %d Hz\n', srate_orig, srate);
    else
        data_resampled = rawdata;
        srate = srate_orig;
    end
    
    % ========================================================
    % 【步骤 5】: 裁剪开头
    % ========================================================
    cut_pnts = round(crop_sec * srate);
    if size(data_resampled, 2) > cut_pnts
        data_cropped = data_resampled(:, cut_pnts+1:end);
    else
        data_cropped = data_resampled;
    end
    fprintf('  -> 已裁剪开头 %d 秒数据\n', crop_sec);
    
    % ========================================================
    % 【步骤 6】: 调用 EEGLAB CleanLine 进行自适应工频去除
    % ========================================================
    fprintf('  [CleanLine] 正在执行多锥形窗自适应 50Hz/100Hz 伪影拔除...\n');
    
    % 1. 构建临时的 EEGLAB 数据结构
    EEG = eeg_emptyset;
    EEG.data   = data_cropped;
    EEG.srate  = srate;
    EEG.nbchan = size(data_cropped, 1);
    EEG.pnts   = size(data_cropped, 2);
    EEG.trials = 1;
    EEG.xmax   = EEG.pnts / EEG.srate;
    EEG = eeg_checkset(EEG);
    
    % 2. 执行 pop_cleanline
    % 由于 target_srate = 250Hz，Nyquist = 125Hz，仅清除 50 和 100Hz。
    % 屏蔽了大量图形输出以实现无缝静默批处理。
    EEG = pop_cleanline(EEG, ...
        'bandwidth', 2, ...
        'chanlist', 1:EEG.nbchan, ...
        'computepower', 0, ...
        'linefreqs', [50 100], ... 
        'normSpectrum', 0, ...
        'p', 0.01, ...
        'pad', 2, ...
        'plotfigures', 0, ...
        'scanforlines', 1, ...
        'sigtype', 'Channels', ...
        'tau', 100, ...
        'verb', 0, ...       % 关闭大部分控制台冗长输出
        'winsize', 4, ...
        'winstep', 1);
        
    data_filtered = EEG.data;
    fprintf('  -> CleanLine 执行完毕\n');
    
    %% 保存结果
    data_new = data;
    data_new{1,1} = data_filtered;
    data_new{1,5} = srate; 
    save(fullfile(SaveDir, FileNames{m}), 'data_new');
end

fprintf('------------------------------------------------\n');
fprintf('重构流水线预处理 (CleanLine 进阶版) 已全部完成！\n');
























clc; clear; close all;

%% 0. 唤醒 EEGLAB 环境 (确保 CleanLine 路径已加载)
% 如果您的 MATLAB 路径中已经长期配置好 eeglab，可注释掉此行
try
    eeglab nogui; 
catch
    warning('未检测到 EEGLAB。请确保 EEGLAB 和 CleanLine 插件已安装并添加到路径。');
end

%% 1. 设置路径
RawDir = './project_root\单极分析\on';
SaveDir = fullfile(RawDir, 'Processed_Step1_AutoCleaned'); 
if ~exist(SaveDir, 'dir'), mkdir(SaveDir); end
DirList = dir(fullfile(RawDir, '*.mat'));
FileNames = {DirList.name};

%% 2. 参数设置
target_srate = 250;   
crop_sec     = 5;     
winsor_uv    = 5000;  
hp_freq      = 1;     
% notch_freq 被移除，替换为 CleanLine 参数
fallback_srate = 1000; 

%% 3. 循环处理
for m = 1:length(FileNames)
    fullPath = fullfile(RawDir, FileNames{m});
    fprintf('正在处理 %d/%d: %s ... \n', m, length(FileNames), FileNames{m});
    
    load(fullPath, 'data');
    rawdata = double(data{1,1}); 
    if size(rawdata, 1) > size(rawdata, 2), rawdata = rawdata'; end
    
    % ========================================================
    % 提取采样率
    % ========================================================
    srate_orig = [];
    if length(data) >= 5
        srate_str = data{1,5};
        if ischar(srate_str)
            srate_orig = str2double(regexp(srate_str, '[\d\.]+', 'match', 'once'));
        elseif isnumeric(srate_str)
            srate_orig = double(srate_str);
        end
    end
    
    if isempty(srate_orig) || isnan(srate_orig) || srate_orig <= 0
        srate_orig = fallback_srate; 
        fprintf('  [警告] 无法读取采样率，强制使用备用值 %d Hz\n', srate_orig);
    else
        fprintf('  [信息] 成功读取原始采样率: %d Hz\n', srate_orig);
    end
    
    % ========================================================
    % 【步骤 0】: 填补 NaN 
    % ========================================================
    if any(isnan(rawdata(:)))
        nan_count = sum(isnan(rawdata(:)));
        rawdata = fillmissing(rawdata, 'linear', 2);
        rawdata(isnan(rawdata)) = 0;
        fprintf('  [修复] 填补了 %d 个 NaN.\n', nan_count);
    end
    
    % ========================================================
    % 【步骤 1】: 1Hz 高通去直流 (使用 SOS 防崩溃结构)
    % ========================================================
    Wn_hp = hp_freq / (srate_orig / 2);
    if Wn_hp <= 0, Wn_hp = 1e-4; end
    [z_hp, p_hp, k_hp] = butter(4, Wn_hp, 'high');
    [sos_hp, g_hp] = zp2sos(z_hp, p_hp, k_hp);
    fprintf('  [预处理] 执行 1Hz SOS高通滤波 (修正基线)...\n');
    rawdata = filtfilt(sos_hp, g_hp, rawdata')'; 
    
    % ========================================================
    % 【步骤 2】: 极值缩尾处理 (Winsorizing)
    % ========================================================
    rawdata(rawdata > winsor_uv) = winsor_uv;
    rawdata(rawdata < -winsor_uv) = -winsor_uv;
    fprintf('  [去极值] 已将异常尖峰限制在 ±%d uV 内\n', winsor_uv);
    
    % ========================================================
    % 【步骤 3】: 95Hz 抗混叠低通滤波
    % ========================================================
    if srate_orig > 220 
        Wn_lp = 95 / (srate_orig / 2);
        if Wn_lp >= 1, Wn_lp = 0.99; end 
        [z_lp, p_lp, k_lp] = butter(6, Wn_lp, 'low');
        [sos_lp, g_lp] = zp2sos(z_lp, p_lp, k_lp);
        fprintf('  [防混叠] 执行 95Hz SOS低通滤波 (阻断高频伪迹)...\n');
        rawdata = filtfilt(sos_lp, g_lp, rawdata')'; 
    end

    % ========================================================
    % 【步骤 3.5】: 心电伪迹模板减法 (交互式)
    % ========================================================
    % fprintf('  [ECG] 启动心电伪迹模板减法 (自动模式, 无弹窗)...\n');
    % rawdata = ecg_template_removal(rawdata, srate_orig, FileNames{m}, true);
    % fprintf('  [ECG] 心电伪迹处理完成.\n');

    % ========================================================
    % 【步骤 4】: 安全降采样 (Resample)
    % ========================================================
    if abs(srate_orig - target_srate) > 1
        [P, Q] = rat(target_srate / srate_orig);
        data_resampled = resample(rawdata', P, Q)';
        srate = target_srate;
        fprintf('  -> 降采样: %d Hz -> %d Hz\n', srate_orig, srate);
    else
        data_resampled = rawdata;
        srate = srate_orig;
    end
    
    % ========================================================
    % 【步骤 5】: 裁剪开头
    % ========================================================
    cut_pnts = round(crop_sec * srate);
    if size(data_resampled, 2) > cut_pnts
        data_cropped = data_resampled(:, cut_pnts+1:end);
    else
        data_cropped = data_resampled;
    end
    fprintf('  -> 已裁剪开头 %d 秒数据\n', crop_sec);
    
    % ========================================================
    % 【步骤 6】: 调用 EEGLAB CleanLine 进行自适应工频去除
    % ========================================================
    fprintf('  [CleanLine] 正在执行多锥形窗自适应 50Hz/100Hz 伪影拔除...\n');
    
    % 1. 构建临时的 EEGLAB 数据结构
    EEG = eeg_emptyset;
    EEG.data   = data_cropped;
    EEG.srate  = srate;
    EEG.nbchan = size(data_cropped, 1);
    EEG.pnts   = size(data_cropped, 2);
    EEG.trials = 1;
    EEG.xmax   = EEG.pnts / EEG.srate;
    EEG = eeg_checkset(EEG);
    
    % 2. 执行 pop_cleanline
    % 由于 target_srate = 250Hz，Nyquist = 125Hz，仅清除 50 和 100Hz。
    % 屏蔽了大量图形输出以实现无缝静默批处理。
    EEG = pop_cleanline(EEG, ...
        'bandwidth', 2, ...
        'chanlist', 1:EEG.nbchan, ...
        'computepower', 0, ...
        'linefreqs', [50 100], ... 
        'normSpectrum', 0, ...
        'p', 0.01, ...
        'pad', 2, ...
        'plotfigures', 0, ...
        'scanforlines', 1, ...
        'sigtype', 'Channels', ...
        'tau', 100, ...
        'verb', 0, ...       % 关闭大部分控制台冗长输出
        'winsize', 4, ...
        'winstep', 1);
        
    data_filtered = EEG.data;
    fprintf('  -> CleanLine 执行完毕\n');
    
    %% 保存结果
    data_new = data;
    data_new{1,1} = data_filtered;
    data_new{1,5} = srate; 
    save(fullfile(SaveDir, FileNames{m}), 'data_new');
end

fprintf('------------------------------------------------\n');
fprintf('重构流水线预处理 (CleanLine 进阶版) 已全部完成！\n');


























clc; clear; close all;

%% 0. 唤醒 EEGLAB 环境 (确保 CleanLine 路径已加载)
% 如果您的 MATLAB 路径中已经长期配置好 eeglab，可注释掉此行
try
    eeglab nogui; 
catch
    warning('未检测到 EEGLAB。请确保 EEGLAB 和 CleanLine 插件已安装并添加到路径。');
end

%% 1. 设置路径
RawDir = './project_root\单极分析\off';
SaveDir = fullfile(RawDir, 'Processed_Step1_AutoCleaned'); 
if ~exist(SaveDir, 'dir'), mkdir(SaveDir); end
DirList = dir(fullfile(RawDir, '*.mat'));
FileNames = {DirList.name};

%% 2. 参数设置
target_srate = 250;   
crop_sec     = 5;     
winsor_uv    = 5000;  
hp_freq      = 1;     
% notch_freq 被移除，替换为 CleanLine 参数
fallback_srate = 1000; 

%% 3. 循环处理
for m = 1:length(FileNames)
    fullPath = fullfile(RawDir, FileNames{m});
    fprintf('正在处理 %d/%d: %s ... \n', m, length(FileNames), FileNames{m});
    
    load(fullPath, 'data');
    rawdata = double(data{1,2}); 
    if size(rawdata, 1) > size(rawdata, 2), rawdata = rawdata'; end
    
    % ========================================================
    % 提取采样率
    % ========================================================
    srate_orig = [];
    if length(data) >= 5
        srate_str = data{1,5};
        if ischar(srate_str)
            srate_orig = str2double(regexp(srate_str, '[\d\.]+', 'match', 'once'));
        elseif isnumeric(srate_str)
            srate_orig = double(srate_str);
        end
    end
    
    if isempty(srate_orig) || isnan(srate_orig) || srate_orig <= 0
        srate_orig = fallback_srate; 
        fprintf('  [警告] 无法读取采样率，强制使用备用值 %d Hz\n', srate_orig);
    else
        fprintf('  [信息] 成功读取原始采样率: %d Hz\n', srate_orig);
    end
    
    % ========================================================
    % 【步骤 0】: 填补 NaN 
    % ========================================================
    if any(isnan(rawdata(:)))
        nan_count = sum(isnan(rawdata(:)));
        rawdata = fillmissing(rawdata, 'linear', 2);
        rawdata(isnan(rawdata)) = 0;
        fprintf('  [修复] 填补了 %d 个 NaN.\n', nan_count);
    end
    
    % ========================================================
    % % 【步骤 1】: 1Hz 高通去直流 (使用 SOS 防崩溃结构)
    % % ========================================================
    Wn_hp = hp_freq / (srate_orig / 2);
    if Wn_hp <= 0, Wn_hp = 1e-4; end
    [z_hp, p_hp, k_hp] = butter(4, Wn_hp, 'high');
    [sos_hp, g_hp] = zp2sos(z_hp, p_hp, k_hp);
    fprintf('  [预处理] 执行 1Hz SOS高通滤波 (修正基线)...\n');
    rawdata = filtfilt(sos_hp, g_hp, rawdata')'; 

    % ========================================================
    % 【步骤 2】: 极值缩尾处理 (Winsorizing)
    % ========================================================
    rawdata(rawdata > winsor_uv) = winsor_uv;
    rawdata(rawdata < -winsor_uv) = -winsor_uv;
    fprintf('  [去极值] 已将异常尖峰限制在 ±%d uV 内\n', winsor_uv);
    
    % % ========================================================
    % % 【步骤 3】: 95Hz 抗混叠低通滤波
    % % ========================================================
    if srate_orig > 220 
        Wn_lp = 95 / (srate_orig / 2);
        if Wn_lp >= 1, Wn_lp = 0.99; end 
        [z_lp, p_lp, k_lp] = butter(6, Wn_lp, 'low');
        [sos_lp, g_lp] = zp2sos(z_lp, p_lp, k_lp);
        fprintf('  [防混叠] 执行 95Hz SOS低通滤波 (阻断高频伪迹)...\n');
        rawdata = filtfilt(sos_lp, g_lp, rawdata')'; 
    end

    % % ========================================================
    % % 【步骤 3.5】: 心电伪迹模板减法 (交互式)
    % % ========================================================
    % fprintf('  [ECG] 启动心电伪迹模板减法 (自动模式, 无弹窗)...\n');
    % rawdata = ecg_template_removal(rawdata, srate_orig, FileNames{m}, true);
    % fprintf('  [ECG] 心电伪迹处理完成.\n');

    % ========================================================
    % 【步骤 4】: 安全降采样 (Resample)
    % ========================================================
    if abs(srate_orig - target_srate) > 1
        [P, Q] = rat(target_srate / srate_orig);
        data_resampled = resample(rawdata', P, Q)';
        srate = target_srate;
        fprintf('  -> 降采样: %d Hz -> %d Hz\n', srate_orig, srate);
    else
        data_resampled = rawdata;
        srate = srate_orig;
    end
    
    % ========================================================
    % 【步骤 5】: 裁剪开头
    % ========================================================
    cut_pnts = round(crop_sec * srate);
    if size(data_resampled, 2) > cut_pnts
        data_cropped = data_resampled(:, cut_pnts+1:end);
    else
        data_cropped = data_resampled;
    end
    fprintf('  -> 已裁剪开头 %d 秒数据\n', crop_sec);
    
    % ========================================================
    % 【步骤 6】: 调用 EEGLAB CleanLine 进行自适应工频去除
    % ========================================================
    fprintf('  [CleanLine] 正在执行多锥形窗自适应 50Hz/100Hz 伪影拔除...\n');
    
    % 1. 构建临时的 EEGLAB 数据结构
    EEG = eeg_emptyset;
    EEG.data   = data_cropped;
    EEG.srate  = srate;
    EEG.nbchan = size(data_cropped, 1);
    EEG.pnts   = size(data_cropped, 2);
    EEG.trials = 1;
    EEG.xmax   = EEG.pnts / EEG.srate;
    EEG = eeg_checkset(EEG);
    
    % 2. 执行 pop_cleanline
    % 由于 target_srate = 250Hz，Nyquist = 125Hz，仅清除 50 和 100Hz。
    % 屏蔽了大量图形输出以实现无缝静默批处理。
    EEG = pop_cleanline(EEG, ...
        'bandwidth', 2, ...
        'chanlist', 1:EEG.nbchan, ...
        'computepower', 0, ...
        'linefreqs', [50 100], ... 
        'normSpectrum', 0, ...
        'p', 0.01, ...
        'pad', 2, ...
        'plotfigures', 0, ...
        'scanforlines', 1, ...
        'sigtype', 'Channels', ...
        'tau', 100, ...
        'verb', 0, ...       % 关闭大部分控制台冗长输出
        'winsize', 4, ...
        'winstep', 1);
        
    data_filtered = EEG.data;
    fprintf('  -> CleanLine 执行完毕\n');
    
    %% 保存结果
    data_new = data;
    data_new{1,1} = data_filtered;
    data_new{1,5} = srate; 
    save(fullfile(SaveDir, FileNames{m}), 'data_new');
end

fprintf('------------------------------------------------\n');
fprintf('重构流水线预处理 (CleanLine 进阶版) 已全部完成！\n');
