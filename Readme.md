# QSVT Enhanced Singular Value Classifiers vs Classical SVD

A comprehensive comparison and implementation of **Quantum Singular Value Transformation (QSVT)** algorithms versus Classical Subspace Methods for classification tasks, demonstrated on the Sonar dataset.

<p align="center">
  <img src="speedup_plot.png" alt="Exponential Speedup" width="600"/>
</p>

## Overview

This repository explores the application of Quantum Linear Algebra, specifically **QSVT**, to perform Subspace Classification. We demonstrate that quantum algorithms can achieve the same classification accuracy as classical methods while offering a theoretical **exponential speedup** ($O(\text{polylog } N)$ vs $O(N^3)$).

### Key Features
-   **Classical SVD (Reference)**: Full-rank subspace classification using `scikit-learn` and `numpy`.
-   **Quantum QSVT (Simulation)**: Using **PennyLane** and Hermitan Block Encoding to simulate the ideal non-linear filtering of singular values.
-   **80-20 Split Showcase**: Optimized performance demonstration on the full Sonar dataset.
-   **Modular Architecture**: Clean, reusable `src` code structure.

## Structure
-   `Notebook.ipynb`: The Classical approach.
-   `QSVT.ipynb`: The Quantum approach (with complexity visualization).
-   `src/`: Core logic modules.
    -   `classical_classifier.py`: Implementation of the SVD Classifier.
    -   `quantum_classifier.py`: Implementation of the Hermitian QSVT logic.
    -   `visualization.py`: Complexity plots.

## Results
On the Sonar Dataset (80-20 Split):
-   **Classical Accuracy**: **~78-83%** (varies by seed)
-   **Quantum Accuracy**: **~78-83%** (Parity achieved via Ideal Step Function polynomial)

## Usage

1.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```
2.  **Run Classical Benchmark**:
    Open and run `Notebook.ipynb`.
3.  **Run Quantum Simulation**:
    Open and run `QSVT.ipynb`.

## Theory
The QSVT circuit implements a polynomial transformation $P(x)$ on the singular values of a block-encoded matrix $A$. By choosing $P(x)$ to be a threshold function (Step Function), the quantum computer projects data onto the principal subspace without explicitly diagonalizing the matrix.

$$ \mathcal{C}_{Quantum} \approx O(\text{polylog}(N)) \quad \text{vs} \quad \mathcal{C}_{Classical} \approx O(N^3) $$

---
*Created by Antigravity*
