% LASSO-based prediction of cool executive function (EF)
%
% Data_input.mat (discovery sample, N = 95):
%   Behav_data: 95 x 35 matrix of behavioral variables. Columns 5-9
%     correspond to the five BRIEF-2 subscales used to calculate cool EF
%     scores by summation.
%   FC_data: 95 x 30135 matrix of Fisher z-transformed resting-state
%     functional connectivity values (246 brain regions; unique edges).
%   Reg_data: 95 x 5 covariate matrix. Columns, in order, represent sex,
%     age, mean framewise displacement (FD), IQ, and medication status.
%
% Additional inputs:
%   node2net.mat: node-to-network assignments for the 246 brain regions.
%   FC_matrix_HBN_validation.mat: FCvcts, the HBN validation FC matrix
%     (60 x 30135), with the same edge ordering as FC_data.

% Required MATLAB helper functions: Rsquared.m and jVecToSymmetricMat.m.
% Place the required MAT files and helper functions in the current working
% directory or on the MATLAB path.

%% Step1. Main LASSO Regression
clc;
clear;
% Set the random seed for reproducible cross-validation.
rng(2026);
% Load discovery-set data
load("Data_input.mat");
FCvcts = FC_data;
Regressor = Reg_data;
nSub = size(Behav_data,1);
% Define cool EF and model parameters
behav = sum(Behav_data(:,5:9),2);
lambda_num = [1,0.9,0.8,0.7,0.6,0.5,0.4,0.3,0.2,0.1,0.05,0.01,0.005,0.001,0.0005,0.0001,0.00005,0.00001,0.000005,0.000001,0.0000005,0.0000001];
p_value = [0.05,0.01,0.005,0.001];
k_size = 5;
repeat = 100;
nLambda = length(lambda_num);
nP = length(p_value);
Predicted_true_final = nan(nLambda,nP,nSub);
acc_corr_original = nan(nLambda,nP);
p_value_corr_original = nan(nLambda,nP);
R2_original = nan(nLambda,nP);
R_va_all = nan(nLambda,nP,repeat);
P_va_all = nan(nLambda,nP,repeat);
B_all = cell(nLambda,nP,repeat);
FitInfo_all = cell(nLambda,nP,repeat);
mask_all = cell(nLambda,nP,repeat);
for li = 1:nLambda
    lambda = lambda_num(li);
    for pi = 1:nP
        thresh = p_value(pi);
        fprintf('\nLambda = %g, p = %g\n',lambda,thresh);
        predicted_true = nan(nSub,repeat);
        for rp = 1:repeat
            fprintf('Repetition %d/%d\n',rp,repeat);
            indices = crossvalind('Kfold',nSub,k_size);
            attributes_pred = nan(nSub,1);
            B_repeat = cell(1,k_size);
            FitInfo_repeat = cell(1,k_size);
            mask_repeat = cell(1,k_size);
            for ki = 1:k_size
                testInd = indices == ki;
                trainInd = ~testInd;
                train_vcts = FCvcts(trainInd,:);
                train_behav = behav(trainInd);
                train_covariates = Regressor(trainInd,:);
                test_vct = FCvcts(testInd,:);
                % Select features using Spearman partial correlation
                [~,p_mat] = partialcorr(train_vcts,train_behav,train_covariates,'Type','Spearman');
                mask = find(p_mat <= thresh);
                if isempty(mask)
                    y_pred_test = mean(train_behav)*ones(sum(testInd),1);
                    B = [];
                    FitInfo = [];
                else
                    X_train = train_vcts(:,mask);
                    X_test = test_vct(:,mask);
                    [B,FitInfo] = lasso(X_train,train_behav,'Lambda',lambda);
                    y_pred_test = X_test*B+FitInfo.Intercept;
                end
                attributes_pred(testInd) = y_pred_test;
                B_repeat{ki} = B;
                FitInfo_repeat{ki} = FitInfo;
                mask_repeat{ki} = mask;
            end
            predicted_true(:,rp) = attributes_pred;
            [R_va_all(li,pi,rp),P_va_all(li,pi,rp)] = corr(attributes_pred,behav,'Type','Pearson');
            B_all{li,pi,rp} = B_repeat;
            FitInfo_all{li,pi,rp} = FitInfo_repeat;
            mask_all{li,pi,rp} = mask_repeat;
        end
        mean_predicted = mean(predicted_true,2);
        Predicted_true_final(li,pi,:) = reshape(mean_predicted,1,1,nSub);
        [acc_corr_original(li,pi),p_value_corr_original(li,pi)] = corr(mean_predicted,behav,'Type','Pearson');
        % Rsquared function cited from:
        % Zhao et al(2023).  https://doi.org/10.1038/s41380-023-01958-8
        R2_original(li,pi) = Rsquared(mean_predicted,behav);
    end
end
% Select the parameter combination with the highest Pearson correlation
valid_R = acc_corr_original;
valid_R(~isfinite(valid_R)) = -Inf;
[best_r,best_idx] = max(valid_R(:));
if isinf(best_r)
    error('No valid parameter combination was obtained.');
end
[best_lambda_idx,best_p_idx] = ind2sub(size(acc_corr_original),best_idx);
best_lambda = lambda_num(best_lambda_idx);
best_p = p_value(best_p_idx);
final_mean = reshape(Predicted_true_final(best_lambda_idx,best_p_idx,:),nSub,1);
[final_corr,final_p] = corr(final_mean,behav,'Type','Pearson');
final_R2 = Rsquared(final_mean,behav);
% Save the best model results for subsequent analyses
predicted_true_final = final_mean;
mask_final = reshape( ...
    mask_all(best_lambda_idx,best_p_idx,:),1,[]);
FitInfo_all_final = reshape( ...
    FitInfo_all(best_lambda_idx,best_p_idx,:),1,[]);
B_all_final = reshape( ...
    B_all(best_lambda_idx,best_p_idx,:),1,[]);
save('Parameter_coolEF_1.mat','predicted_true_final','mask_final','FitInfo_all_final','B_all_final','final_mean','final_corr','final_p','final_R2','best_lambda','best_p','best_r','acc_corr_original','p_value_corr_original','R2_original','R_va_all','P_va_all');

%% Step2. Permutation test
% Residual-based permutation test following the Freedman-Lane approach.
% The hyperparameters selected in Step 1 are held fixed; feature selection,
% LASSO fitting, and repeated cross-validation are rerun for each permutation.
% The resulting permutation p-values do not adjust for hyperparameter selection.
clc
clear
load("Data_input.mat");
load("Parameter_coolEF_1.mat","best_lambda","best_p","final_corr","final_p");
FCvcts = FC_data;
Regressor = Reg_data;
nSub = size(Behav_data,1);
behav = sum(Behav_data(:,5:9),2);
lambda = best_lambda;
thresh = best_p;
k_size = 5;
repeat_perm = 100;
n_perm = 5000;
r_original = final_corr;
p_original = final_p;
rng(2026);
% Fit the reduced model containing the nuisance covariates
C = [ones(nSub,1),Regressor];
beta_nuisance = C\behav;
fitted_nuisance = C*beta_nuisance;
residuals = behav-fitted_nuisance;
r_perm = nan(n_perm,1);
p_perm_each = nan(n_perm,1);
Predicted_perm_all = nan(nSub,n_perm);
for perm_i = 1:n_perm
    fprintf('Permutation %d/%d\n',perm_i,n_perm);
    behav_perm = fitted_nuisance+residuals(randperm(nSub));
    predicted_repeat = nan(nSub,repeat_perm);
    for rp = 1:repeat_perm
        indices = crossvalind('Kfold',nSub,k_size);
        attributes_pred = nan(nSub,1);
        for ki = 1:k_size
            testInd = indices == ki;
            trainInd = ~testInd;
            train_vcts = FCvcts(trainInd,:);
            test_vct = FCvcts(testInd,:);
            train_behav = behav_perm(trainInd);
            train_covariates = Regressor(trainInd,:);
            % Repeat feature selection and LASSO fitting within each training fold
            [~,p_mat] = partialcorr(train_vcts,train_behav,train_covariates,'Type','Spearman');
            mask = find(p_mat <= thresh);
            if isempty(mask)
                y_pred_test = mean(train_behav)*ones(sum(testInd),1);
            else
                X_train = train_vcts(:,mask);
                X_test = test_vct(:,mask);
                [B,FitInfo] = lasso(X_train,train_behav,'Lambda',lambda);
                y_pred_test = X_test*B+FitInfo.Intercept;
            end
            attributes_pred(testInd) = y_pred_test;
        end
        predicted_repeat(:,rp) = attributes_pred;
    end
    predicted_mean = mean(predicted_repeat,2);
    Predicted_perm_all(:,perm_i) = predicted_mean;
    [r_perm(perm_i),p_perm_each(perm_i)] = corr(predicted_mean,behav_perm,'Type','Pearson');
end
% Calculate empirical permutation p-values
valid_r = r_perm(isfinite(r_perm));
if isempty(valid_r)
    error('No valid permutation results were obtained.');
end
if numel(valid_r) < n_perm
    warning('%d of %d permutations produced non-finite correlations.', ...
        n_perm-numel(valid_r),n_perm);
end
perm_p_two_tail = (sum(abs(valid_r) >= abs(r_original))+1)/(length(valid_r)+1);
perm_p_one_tail = (sum(valid_r >= r_original)+1)/(length(valid_r)+1);
fprintf('\nOriginal Pearson r = %.4f\n',r_original);
fprintf('Original p = %.4e\n',p_original);
fprintf('Two-tailed permutation p = %.6f\n',perm_p_two_tail);
fprintf('One-tailed permutation p = %.6f\n',perm_p_one_tail);
save('Permutation_5000_results_coolEF.mat','r_perm','p_perm_each','Predicted_perm_all','r_original','p_original','perm_p_two_tail','perm_p_one_tail','n_perm','repeat_perm','lambda','thresh','fitted_nuisance','residuals');

%% Step3. Calculate stable FC mask and network-level connectivity weights
% Identify stable connections from the best discovery-set model
clc
clear
load("Parameter_coolEF_1.mat","mask_final","B_all_final");
load("node2net.mat");
nIterations = numel(B_all_final);
nFolds = numel(B_all_final{1});
assert(nIterations == 100 && nFolds == 5, ...
    'Step 3 requires the 500 model results (100 repetitions x 5 folds) from Step 1.');
nNodes = 246;
nConnections = nNodes*(nNodes-1)/2;
threshold = 0.90;
totalModels = nIterations*nFolds;
minModels = ceil(threshold*totalModels);
occurrence_count = zeros(nConnections,1);
weight_sum = zeros(nConnections,1);
% Confirm that B and mask have matching structures
assert(numel(mask_final) == nIterations);

for iter = 1:nIterations
    assert(numel(B_all_final{iter}) == nFolds);
    assert(numel(mask_final{iter}) == nFolds);
    for fold = 1:nFolds
        % Original FC indices and corresponding LASSO coefficients
        conn_list = mask_final{iter}{fold};
        weight_list = B_all_final{iter}{fold};
        conn_list = conn_list(:);
        weight_list = weight_list(:);
        assert(numel(conn_list) == numel(weight_list), ...
            'Connection indices and weights must have equal lengths.');
        assert(all(isfinite(weight_list)), ...
            'LASSO coefficients contain NaN or Inf.');
        % Retain only connections with nonzero LASSO coefficients
        nonzero_idx = weight_list ~= 0;
        conn_list = conn_list(nonzero_idx);
        weight_list = weight_list(nonzero_idx);
        if isempty(conn_list)
            continue;
        end
        % Count nonzero coefficient occurrences
        occurrence_count = occurrence_count + ...
            accumarray(conn_list,1,[nConnections,1]);
        % Sum nonzero LASSO coefficients
        weight_sum = weight_sum + ...
            accumarray(conn_list,weight_list,[nConnections,1]);
    end
end

% Calculate selection frequency
proportion = occurrence_count/totalModels;
significant_conns = find(occurrence_count >= minModels);
average_weights = weight_sum(significant_conns) ./ ...
                  occurrence_count(significant_conns);
matrix = zeros(nConnections,1);
matrix(significant_conns) = average_weights;
% Convert the signed connection weights to a symmetric matrix.
% jVecToSymmetricMat function cited from:
% Kebets et al(2019). https://doi.org/10.1016/j.biopsych.2019.06.013
net_significant = jVecToSymmetricMat(matrix,nNodes,1);
% Reorder nodes by network membership
net_labels = node2net(:,2);
unique_nets = unique(net_labels);
nNets = numel(unique_nets);
new_order = [];
for i = 1:nNets
    new_order = [new_order;find(net_labels == unique_nets(i))];
end
net_reordered = net_significant(new_order,new_order);
net_ranges = zeros(nNets,2);
current_start = 1;
for i = 1:nNets
    net_size = sum(net_labels == unique_nets(i));
    net_ranges(i,:) = [current_start,current_start+net_size-1];
    current_start = current_start+net_size;
end
% Sum signed LASSO weights within and between networks.
% Count each undirected edge once per network pair.
net_matrix = zeros(nNets,nNets);
for i = 1:nNets
    for j = i:nNets
        row_range = net_ranges(i,1):net_ranges(i,2);
        col_range = net_ranges(j,1):net_ranges(j,2);
        submatrix = net_reordered(row_range,col_range);
        if i == j
            lower_triangle = tril(true(numel(row_range)),-1);
            values = submatrix(lower_triangle);
        else
            values = submatrix(:);
        end
        net_matrix(i,j) = sum(values);
        % Mirror between-network weights for the symmetric visualization.
        net_matrix(j,i) = net_matrix(i,j);
    end
end
% Save the stable FC mask and total signed network-level weights
save('cool_EF_mask_1.mat','significant_conns','occurrence_count','proportion', ...
    'average_weights','net_significant','net_matrix','net_reordered', ...
    'net_labels','unique_nets');

%% Step4. Calculate individual-level connectivity scores
% Apply discovery-set masks to discovery participants.
% These are discovery-sample signature scores, not out-of-fold predictions.
% Divide the sum over the symmetric matrix by two to count each edge once.
clc
clear
load("cool_EF_mask_1.mat","net_significant");
load("Data_input.mat","FC_data","Behav_data");
nNodes = 246;
nConnections = nNodes*(nNodes-1)/2;
assert(size(FC_data,2) == nConnections,'Discovery FC data must contain 30135 connections per participant.');
nSub = size(FC_data,1);
net_scores = zeros(nSub,1);
for i = 1:nSub
    fc_matrix = jVecToSymmetricMat(FC_data(i,:),nNodes,1);
    net_scores(i) = sum(fc_matrix.*net_significant,'all')/2;
end
% Save discovery-set individual scores
save('cool_EF_individual_scores.mat','net_scores','Behav_data');

%% Step5. Apply discovery-set FC masks to HBN validation data
% Apply the fixed discovery-set masks and weights without refitting.
% Divide the sum over the symmetric matrix by two to count each edge once.
load("cool_EF_mask_1.mat","net_significant","significant_conns","proportion","average_weights");
load("FC_matrix_HBN_validation.mat","FCvcts");
FC_data = FCvcts;
nNodes = 246;
nConnections = nNodes*(nNodes-1)/2;
assert(size(FC_data,2) == nConnections,'HBN FC data must contain 30135 connections per participant.');
nSub = size(FC_data,1);
net_scores = zeros(nSub,1);
for i = 1:nSub
    fc_matrix = jVecToSymmetricMat(FC_data(i,:),nNodes,1);
    net_scores(i) = sum(fc_matrix.*net_significant,'all')/2;
end
% Save HBN validation scores
save('HBN_coolEF_validation_scores.mat','net_scores','significant_conns','proportion','average_weights');

% All remaining statistical analyses were performed using R.
