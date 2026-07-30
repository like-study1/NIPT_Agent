# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a Chinese Mathematical Modeling Contest (数模国赛) project focused on prenatal genetic screening analysis. The repository contains solutions to 4 different problems with comprehensive statistical modeling, survival analysis, and machine learning approaches.

## Commands

### Running Solutions
```bash
python a1.py  # Problem 1: Statistical regression analysis
python a2.py  # Problem 2: Survival analysis and risk stratification  
python a3.py  # Problem 3: Advanced survival modeling with neural networks
python a4.py  # Problem 4: Classification and quality control
```

### Data Analysis
```bash
python read_excel_schema.py  # Analyze Excel data structure and generate schema.json
```

### Dependencies
No requirements.txt exists. Key dependencies include:
- **Core**: pandas, numpy, scipy, matplotlib, seaborn
- **ML/Stats**: sklearn, statsmodels, lifelines, torch
- **Data**: openpyxl

## Architecture

### Problem Structure
- **a1.py**: Y-chromosome concentration regression with mixed-effects models and ridge regression
- **a2.py**: Survival analysis using Cox models, Kaplan-Meier curves, and risk stratification
- **a3.py**: Advanced survival modeling with PyTorch neural networks and Weibull AFT models
- **a4.py**: Binary classification for quality control with gradient boosting and calibration

### Shared Components
- **viz.py**: Comprehensive visualization library (1,095 lines) with 50+ plotting functions
- **read_excel_schema.py**: Data schema analysis and type inference
- **schema.json**: Complete metadata for 31-column dataset

### Data Pipeline
1. **Source**: Single Excel file at `F:\python_train\math\附件.xlsx` with "男胎检测数据" sheet (1,083 rows × 31 columns)
2. **Preprocessing**: Gestational age parsing ("12w+3d" format), BMI categorization, feature engineering
3. **Analysis**: Problem-specific statistical/ML models
4. **Output**: Results saved to `q{n}_outputs/` directories with visualizations and CSV files

### Configuration Pattern
Each problem file uses consistent configuration at the top:
```python
PATH = r"F:\python_train\math\附件.xlsx"
SHEET = "男胎检测数据" 
OUT_DIR = "./q{n}_outputs"
# Extensive model parameters follow
```

### Chinese Localization
- Unicode display: `pd.set_option('display.unicode.east_asian_width', True)`
- Font setup: `plt.rcParams['font.sans-serif'] = ['SimHei']`
- Bilingual variable naming and Chinese output files

## Key Features

### Statistical Modeling
- Multi-level mixed effects with variance inflation factor analysis
- Ridge regression with cross-validation and residual diagnostics
- Bootstrap uncertainty estimation

### Survival Analysis
- Cox proportional hazards models with time-varying covariates
- Kaplan-Meier estimation and log-rank tests
- Custom neural survival networks with PyTorch
- Weibull AFT models with robust parameter estimation

### Machine Learning
- Gradient boosting with stratified cross-validation
- Probability calibration and uncertainty quantification
- ROC/PR curve analysis and threshold optimization
- Three-tier risk stratification systems

### Visualization System
The `viz.py` module provides specialized functions for:
- Statistical diagnostics (residual plots, Q-Q plots)
- Survival curves and hazard functions
- ROC curves and classification metrics
- Chinese-labeled publication-ready plots

## Output Structure
Each problem generates organized outputs:
- **q1_outputs/**: 10 statistical analysis plots
- **q2_outputs/**: 5 survival analysis plots + risk stratification CSV
- **q3_outputs/**: 8 advanced modeling plots + results CSV  
- **q4_outputs/**: 14 files including classification metrics and calibration plots

## Important Notes

- **Research Context**: Academic competition entry, not production software
- **Data Dependency**: All analysis depends on single Excel file with hardcoded path
- **No Testing**: No unit tests or validation framework
- **Direct Execution**: Run Python files directly, no build system
- **Chinese Output**: Plots and files use Chinese labels and filenames