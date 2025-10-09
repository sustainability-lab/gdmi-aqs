# Scalable Air-Quality Sensor Placement via Gradient-Based Mutual Information Maximization

This repository contains the official implementation for the paper:  
**"Scalable Air-Quality Sensor Placement via Gradient-Based Mutual Information Maximization"**

This work introduces a gradient-based optimization framework for the Optimal Sensor Placement (OSP) problem in air quality monitoring. By treating sensor coordinates as differentiable parameters, our method can efficiently find high-quality placements in large, continuous spatial domains, overcoming the *scalability* limitations of traditional information-theoretic methods like *Mutual Information*.

---

## Installation

To set up the environment and install the required dependencies, follow these steps:

### 1. Clone the Repository

### 2. Create a Conda Environment (Recommended)

```bash
conda create -n aqs_env python=3.10
conda activate aqs_env
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Dataset and Preprocessing

Experiments are conducted on the **monthly surface-level PM₂.₅ dataset** from **Washington University in St. Louis (WUSTL)**.

### Steps:

1. **Download Raw Data**  
   Download the raw dataset and place it inside the `raw_data/` directory from [here](https://wustl.app.box.com/s/f05u5x8fph3fw1gs5m8vaix0fheo36qa).

2. **Run Preprocessing Notebooks**  
   Execute the following notebooks in order (found in the `notebooks/` folder):

   - `01_preprocess_and_data_split.ipynb`:  
     Performs land masking (to isolate the Indian subcontinent) and interpolates missing values.

   - `04.5_data_split.ipynb`:  
     Chronologically splits data into training, validation, and test sets.

   - `04.7_generate_test_mask.ipynb`:  
     Creates a mask for existing CPCB sensor locations (initial context set).

   - `06_create_scale_dict.ipynb`:  
     Computes mean and std from the training set and saves them.

Processed files are saved in the `data/` directory.

---

## Usage

### 1. Train Surrogate Models

You can use `run.sh` to train models like TNP-D, GP, and ConvGNP.

#### Using `run.sh`

Modify `run.sh` to set the desired model (e.g., `model=tnpd`) and run:

```bash
bash run.sh
```

#### Using `run.py` directly

```bash
python run.py --mode train --exp_name default --model tnpd --train_batch_size 16 --lr 1e-3 --num_epochs 300 --eval_freq 10
```

Results and checkpoints are saved in:

```
results/<model_name>/<exp_name>/
```

---

### 2. Run Sensor Placement Experiments

- **Proposed Method (GD-MI):**  
  `al_proposed.ipynb` implements the GD-MI method for sensor placement.

- **Baselines (MaxVar, Random):**  
  - MaxVar: `al_var.ipynb`  
  - Random: `al_baseline.ipynb`

---

### 3. Reproduce Paper Figures

All figure-generating notebooks are in the root:

- **Case Study (Fig. 1):**  
  `case_study.ipynb`

- **Active Learning Curves (Fig. 2):**  
  `al_result_plots.ipynb`

- **Qualitative Maps (Fig. 3):**  
  `test_al.ipynb`

- **Scalability Plot:**  
  `time_comparison.ipynb`

---

# Rebuttal

## p44M_COVID

- **Data Period:** COVID-19 peak period (2020-2021)
- **Baseline row:** Only existing CPCB sensors
- **MaxVar:** Maximum variance (greedy) strategy
- **GD-MI:** Gradient descent with mutual information 
- **Random:** Random sensor placement 
- Values shown as mean ± standard deviation where applicable (over 10 fixed seeds)

### Performance Plots

#### RMSE Comparison
![RMSE Comparison](figures/al_corona_rmse.png)

#### Predictive Variance Comparison  
![Variance Comparison](figures/al_corona_variance.png)

### Performance Tables

#### RMSE (μg/m³)

| Strategy | 10 | 20 | 50 | 100 |
|----------|----|----|----|----|
| Baseline | 8.48 | 8.48 | 8.48 | 8.48 |
| MaxVar | 8.08 | 7.91 | 7.37 | 7.06 |
| Random | 8.29 ± 0.08 | 8.13 ± 0.06 | 7.71 ± 0.08 | 7.25 ± 0.07 |
| GD-MI | 8.14 ± 0.10 | 7.89 ± 0.07 | 7.29 ± 0.08 | 6.81 ± 0.07 |

#### Predictive Variance

| Strategy | 10 | 20 | 50 | 100 |
|----------|----|----|----|----|
| Baseline | 0.26 | 0.26 | 0.26 | 0.26 |
| MaxVar | 0.22 | 0.22 | 0.21 | 0.20 |
| Random | 0.25 ± 0.01 | 0.24 ± 0.01 | 0.23 ± 0.00 | 0.22 ± 0.00 |
| GD-MI | 0.24 ± 0.01 | 0.23 ± 0.01 | 0.20 ± 0.00 | 0.19 ± 0.00 |

## p44M_timings
The following figure shows computation times for each acqusition strategy overlaid on performance (RMSE) in case study setting.
![Computation Times](figures/case_study_MP_with_times.png)

## mbbU_mp_50
![](figures/00tmp.png)

## WVQT_GP

![](figures/delhi_region.png)
![](figures/00tmp_delhi_gp.png)

# Population-Weighted Sensor Placement Experiment (PopulationAwareModelling.ipynb)

## Experiment Overview
Tests 4 population-weighted sensor placement strategies for Bihar, India using TNPD neural process model.

## Strategies Tested
1. **Population-Weighted Maximum Variance** - Sequential greedy selection
2. **Population-Weighted Mutual Information** - Information gain optimization  
3. **Population-Weighted Gradient Descent** - Continuous coordinate optimization
4. **Population-Weighted Random** - Random baseline

## Setup
- **Region**: Bihar state
- **Sensors Added**: 30 per strategy
- **Evaluation**: Population-weighted RMSE
- **Population Data**: LandScan (99th percentile capped)

## Results

![Population-Weighted Results](figures/population_weighted_case_study_BIHAR.png)

## Key Files
- **Results**: `Experiment_results/population_weighted_case_study_results.json`
- **Figure**: `figures/population_weighted_case_study_BIHAR.png`
