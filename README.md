# Riemann Surfaces: Period Matrix Calculator

**A neural network approach to predicting period matrices of Riemann surfaces from hyperelliptic curve coefficients.**

This project is part of a series teaching neural networks about algebraic geometry. We train a transformer-based neural network to predict the period matrix of a Riemann surface from its underlying hyperelliptic curve. The period matrix is the defining object of a Riemann surface and carries its complex structure information. It traditionally requires sophisticated algebraic geometry methods and numerical integration to determine. This project trains a neural net to bypass this entire pipeline, computing period matrices directly via inference from polynomial coefficients alone.

**Caveats:** We currently consider only hyperelliptic surfaces with rational coefficients (for rapid groundtruth generation using 1000 samples). The groundtruth is determined by a Jupyter notebook using the Sage class `RiemannSurface` ([see documentation](https://msp.org/jsag/2024/14-1/jsag-v14-n1-x13-RiemannSurface.py)). There should be no conceptual issue with generalizing to general algebraic curves over ℂ.

## Overview

The network learns two tasks from hyperelliptic curve coefficients (y² = f(x)):

1. **Genus prediction**: The topological invariant describing the number of "holes" in the Riemann surface
2. **Period matrix prediction**: The complex g×g matrix τ encoding the integration of holomorphic differentials over homology cycles. This matrix must be symmetric with positive definite imaginary part.

While for smooth curves the genus follows from the polynomial degree via g = ⌊(deg(f) - 1) / 2⌋, we also consider non-smooth curves requiring normalization. The network learns to distinguish geometric from arithmetic genus and bypass the normalization step.

**Architecture flow:** Coefficients → Encoder → Embedding → Genus Classifier → Period Matrix Calculator (conditioned on genus)

**Variable-length handling:** The dataset has varying numbers of coefficients per sample. We handle this using padding to max length with masking, similar to NLP sequence processing.

## Installation

### Main Project Dependencies

Install the required Python packages:

```bash
pip install -r requirements.txt
```

**Requirements:**
- Python 3.8+
- PyTorch 2.0+
- NumPy 1.24+

### Data Generation (Optional)

The data generation notebook requires **SageMath**, which cannot be installed via pip.

#### Installing SageMath

**Option 1: Conda (Recommended)**
```bash
conda install -c conda-forge sage
```

**Option 2: System Package Manager**
- **Ubuntu/Debian**: `sudo apt-get install sagemath`
- **macOS**: `brew install --cask sage`
- **Windows**: Use WSL2 with Ubuntu

**Option 3: Docker**
```bash
docker pull sagemath/sagemath
docker run -it -p 8888:8888 sagemath/sagemath:latest sage-jupyter
```

## Project Structure

```
PeriodMatrix/
├── config.py                    # Configuration and hyperparameters
├── models.py                    # Neural network architectures
├── datasets.py                  # Data loading and preprocessing
├── utils.py                     # Loss functions and validation utilities
├── train.py                     # Training loop
├── evaluate.py                  # Evaluation and property checking
├── main.py                      # Main entry point
├── requirements.txt             # Python dependencies
├── README.md                    # This file
└── Hyperelliptic_curve_data/
    ├── GenerateHyperEllipticData.ipynb  # Data generation notebook
    ├── hyperelliptic_dataset.json       # Pre-generated training data
    └── README.md                         # Data generation documentation
```

## Model Architecture

### Components

1. **SetTransformerEncoder**: Permutation-invariant encoder for variable-length coefficient sequences
   - Projects coefficients to higher-dimensional space
   - Uses multi-head self-attention to capture relationships between coefficients
   - Aggregates information using learnable queries

2. **GenusPredictor**: Classification head for genus prediction
   - Multi-layer perceptron with dropout
   - Outputs logits for genus values 0 to MAX_GENUS

3. **PeriodMatrixPredictor**: Regression head for period matrix prediction
   - Incorporates genus information via embeddings
   - Outputs g×g×2 tensor (real and imaginary parts)
   - Applies masking to zero out entries beyond the predicted genus

### Key Features

- **Variable-length input handling**: Processes polynomials of different degrees
- **Masked loss computation**: Only penalizes errors in the valid g×g submatrix
- **Multi-task learning**: Joint optimization of genus classification and period matrix regression
- **Mathematical property validation**: Checks symmetry and positive-definiteness constraints

## Usage

### Training the Model

```bash
python main.py
```

The model will:
1. Load hyperelliptic curve data from `Hyperelliptic_curve_data/hyperelliptic_dataset.json`
2. Train a neural network to predict genus and period matrices
3. Evaluate mathematical properties of predictions

**Training objectives:**
- Genus classification loss (cross-entropy)
- Period matrix loss (masked MSE on complex entries)
- Joint loss (weighted combination)

### Configuration

Edit `config.py` to modify:
- Device (CPU/CUDA/MPS)
- Model hyperparameters (encoder_dim, hidden_dim, num_heads, num_layers)
- Training parameters (batch_size, learning_rate, num_epochs)
- Loss weights (genus_weight, period_weight)
- Data paths

### Regenerating the Dataset (Optional)

The pre-generated dataset (`hyperelliptic_dataset.json`) is included, so **SageMath is only needed if you want to regenerate or modify the dataset**.

#### Running the Data Generation Script

The `GenerateHyperEllipticData.ipynb` notebook generates random hyperelliptic curves of the form **y² = f(x)** and computes their period matrices using Riemann surface calculations.

**Method 1: Jupyter Notebook (Recommended)**
```bash
cd Hyperelliptic_curve_data
sage -n jupyter
# Then open GenerateHyperEllipticData.ipynb in the browser and run all cells
```

**Method 2: Command Line**
```bash
cd Hyperelliptic_curve_data
sage GenerateHyperEllipticData.ipynb
```

**Script Parameters:**

Modify these in the notebook:
- `NUM_SAMPLES = 1000` - Number of curves to generate
- `deg_range=(3, 12)` - Range of polynomial degrees (determines genus)
- `prec=100` - Numerical precision for period matrix computation

**What it does:**
1. Generates random hyperelliptic curves with rational coefficients
2. Computes the genus of each curve
3. Calculates the period matrix using Riemann surface methods
4. Saves results to `hyperelliptic_dataset.json`

**Expected runtime:** ~5-10 minutes for 1000 samples (machine-dependent)

**Troubleshooting:**
- If you get "RiemannSurface" errors, the curve might be singular - the script automatically skips these
- Failed samples are tracked and reported at the end
- Typical success rate: 90-95% of generated curves

**Data format:**
```json
[
  {
    "coefficients": [1.0, -2.5, 3.0, 0.5, -1.0],
    "genus": 2,
    "period_matrix": [
      [[1.234, 0.567], [0.891, 0.234]],
      [[0.891, 0.234], [2.345, 1.678]]
    ]
  }
]
```

## Evaluation

The model is evaluated on:

1. **Genus Classification Accuracy**: Percentage of correct genus predictions
2. **Period Matrix Loss**: Masked MSE on complex matrix entries
3. **Mathematical Properties** (on correctly classified samples):
   - **Symmetry**: τ ≈ τᵀ (within tolerance 0.1)
   - **Positive Definite Im(τ)**: All eigenvalues of Im(τ) > 0
   - **Reasonable Magnitude**: Entries in plausible numerical ranges

### Example Training Output

```
Epoch 1/1000 | Train Genus Loss: 2.1234, Period Loss: 0.012345, Acc: 0.3125 | Val Genus Loss: 2.0987, Period Loss: 0.011234, Acc: 0.3750
Epoch 50/1000 | Train Genus Loss: 0.5432, Period Loss: 0.003456, Acc: 0.8750 | Val Genus Loss: 0.5678, Period Loss: 0.003567, Acc: 0.8500
Epoch 100/1000 | Train Genus Loss: 0.2134, Period Loss: 0.001234, Acc: 0.9375 | Val Genus Loss: 0.2456, Period Loss: 0.001456, Acc: 0.9250
...
Epoch 1000/1000 | Train Genus Loss: 0.0234, Period Loss: 0.000123, Acc: 0.9875 | Val Genus Loss: 0.0567, Period Loss: 0.000234, Acc: 0.9500
```

### Example Evaluation Output

```
============================================================
MATHEMATICAL PROPERTY CHECK
(Only for samples with CORRECT genus prediction)
============================================================

Total samples with correct genus: 85

Symmetry:
  Symmetric (error < 0.1): 78/85 (91.8%)
  Average symmetry error: 0.023456
  Max symmetry error: 0.089123

Positive Definite Im(τ):
  Positive definite: 72/85 (84.7%)

Magnitude:
  Reasonable range: 81/85 (95.3%)
============================================================
```

## Results and Performance

The model's performance improves significantly with more data (clearly scalable). Architecture search has not been extensive.

**Typical results:**
- **Genus Classification**: 85-95% accuracy
- **Period Matrix Properties**: 80-95% of correctly classified samples satisfy mathematical constraints
- Performance is better on smooth curves than singular curves requiring normalization

## Future Ideas

It is well-known that any period integral satisfies a Picard-Fuchs equation. An alternative route would be to consider a Physics-Informed Neural Network (PINN) to solve for the aforementioned integrals. This is attractive because it's self-supervised.

## Notes

- The pre-generated dataset is included, so SageMath is optional (only for regenerating data)
- The main training code only requires PyTorch and NumPy
- SageMath runs in its own Python environment and is not compatible with pip
- Performance scales with dataset size - 1000 samples is just a starting point

## Citation

If you use this code or approach in research, please cite the relevant mathematical libraries:
- SageMath: https://www.sagemath.org
- Riemann surfaces in Sage: https://doc.sagemath.org/html/en/reference/riemann_surfaces/
- RiemannSurface implementation: https://msp.org/jsag/2024/14-1/jsag-v14-n1-x13-RiemannSurface.py

