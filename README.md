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

# Corona Dataset Performance Summary (2020-2023)

This table compares the performance of different sensor placement strategies on the Corona dataset covering the period from 2020 to 2023.

## RMSE (μg/m³)

| Strategy | 10 | 20 | 50 | 100 |
|----------|----|----|----|----|
| Baseline | 8.4878 | 8.4878 | 8.4878 | 8.4878 |
| MaxVar | 7.9901 | 7.7887 | 7.2768 | 6.9796 |
| GD-MI | 8.0669 ± 0.1270 | 7.8050 ± 0.0973 | 7.1983 ± 0.0671 | 6.6988 ± 0.0600 |
| Random | 8.2406 ± 0.0863 | 8.0546 ± 0.0575 | 7.6094 ± 0.0714 | 7.1265 ± 0.0757 |

## Predictive Variance

| Strategy | 10 | 20 | 50 | 100 |
|----------|----|----|----|----|
| Baseline | 0.262931 | 0.262931 | 0.262931 | 0.262931 |
| MaxVar | 0.228440 | 0.220537 | 0.209702 | 0.203515 |
| GD-MI | 0.244379 ± 0.005817 | 0.233775 ± 0.009451 | 0.208102 ± 0.005141 | 0.196065 ± 0.001759 |
| Random | 0.254855 ± 0.007144 | 0.249018 ± 0.007203 | 0.235146 ± 0.004660 | 0.225312 ± 0.001709 |

**Notes:**
- **Data Period:** Corona dataset covers 2020-2023 time frame
- **Baseline:** Only existing CPCB sensors
- **MaxVar:** Maximum variance (greedy) strategy
- **GD-MI:** Gradient descent with mutual information
- **Random:** Random sensor placement 
- Values shown as mean ± standard deviation where applicable
