# LASSO-Based Prediction of Executive Function in Children with ADHD

## Overview

This repository provides MATLAB code for identifying resting-state functional connectivity (FC) patterns associated with executive function (EF) in children with attention-deficit/hyperactivity disorder (ADHD). The main script, 'LASSO_regression_EF_GitHub.m', uses cool EF as an example and implements LASSO regression, repeated cross-validation, permutation testing, identification of stable functional connections, and application of the discovery-derived FC signature to an independent validation sample from the Healthy Brain Network (HBN).

## Analysis workflow

1. LASSO-based prediction. Perform 100 repetitions of five-fold cross-validation. Within each training fold, select FC features using Spearman partial correlations controlling for sex, age, mean framewise displacement (FD), IQ, and medication status. Evaluate candidate combinations of the LASSO regularization parameter (lambda) and the feature-selection p-value threshold (0.05, 0.01, 0.005, and 0.001). Select the combination with the highest Pearson correlation between observed EF scores and averaged out-of-fold predictions.
2. Permutation testing. Perform 5,000 residual-based permutations following the Freedman–Lane approach. Repeat feature selection, LASSO fitting, and cross-validation for each permutation using the hyperparameters selected in Step 1. The permutation p-values do not account for the initial hyperparameter search.
3. Stable FC signature and network-level weights. Identify connections with nonzero LASSO coefficients in at least 90% of the 500 fitted models under the selected hyperparameter combination. Average the nonzero coefficients for each retained connection and aggregate the signed weights within and between functional networks.
4. Individual-level connectivity scores. Calculate a weighted FC signature score for each participant in the discovery sample using the stable connections and their corresponding weights. These signature scores are distinct from the out-of-fold predictions in Step 1.
5. Independent validation. Apply the fixed discovery-derived FC signature and weights to the HBN validation sample without refitting the model.

The remaining statistical analyses were performed using SPSS and R.

## Required data and software

The code requires MATLAB_R2021b with the Statistics and Machine Learning Toolbox, as well as the helper functions 'Rsquared.m' and 'jVecToSymmetricMat.m'.

The following input files are required:

| File | Variable | Description |
| --- | --- | --- |
| Data_input.mat | Behav_data| 95 × 35 matrix of behavioral variables. Cool EF scores are calculated by summing columns 5–9, corresponding to five BRIEF-2 subscales. |
| Data_input.mat| FC_data| 95 × 30,135 matrix of Fisher z-transformed resting-state FC values, representing unique connections among 246 brain regions. |
| Data_input.mat | Reg_data | 95 × 5 covariate matrix containing sex, age, mean FD, IQ, and medication status, in that order. |
| node2net.mat | node2net| Network membership assignments for the 246 brain regions. Network labels are stored in column 2. |
| FC_matrix_HBN_validation.mat | FCvcts | 60 × 30,135 FC matrix for the HBN validation sample, with the same connection ordering as the discovery sample. |

The input data must be obtained and used in accordance with applicable data-access and ethical requirements.

## Usage

Place the main script, required MAT files, and helper functions in the MATLAB working directory (or on the MATLAB path). Run the script sections in order. 

## Manuscript status

The manuscript associated with this repository is currently under review at Biological Psychiatry. The code is made available to facilitate transparency and reproducibility. We will update this repository in a timely manner as the manuscript progresses through peer review and further developments become available.
