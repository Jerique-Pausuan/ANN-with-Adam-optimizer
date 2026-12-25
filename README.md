# Training an ANN on a Medical Dataset using the Adam Optimizer

## 📌 Overview
This project explores training an **Artificial Neural Network (ANN)** on a medical dataset while taking a deep dive into the **Adam (Adaptive Moment Estimation)** optimizer. It highlights the internal architecture of Adam, its mathematical foundation, and why it has become the go-to optimization algorithm for deep learning—especially in complex domains like healthcare.

## 🏥 Why Adam for Medical Datasets?
Medical datasets often present unique challenges:
- **Noisy or sparse features:** Patient records may contain missing values, measurement errors, or rare symptoms.
- **High dimensionality:** Features can range from vitals and lab results to complex clinical indicators.
- **Non-stationary objectives & imbalanced classes:** Certain conditions are rare, making gradients tricky to navigate.

Adam handles these effectively by adapting the learning rate for each individual parameter, helping the network converge faster and more reliably.

---

## ⚙️ The Architecture of the Adam Optimizer

Adam combines the best properties of two other popular optimization algorithms:
1. **Momentum (SGD with Momentum):** Accelerates gradients vectors in the right directions by keeping an exponentially decaying average of past gradients (the **first moment**, or mean).
2. **RMSProp (Root Mean Square Propagation):** Adapts the learning rate for each parameter by scaling it inversely to the square root of the exponentially decaying average of past squared gradients (the **second moment**, or uncentered variance).

### Mathematical Formulation

At each time step $t$, given the gradient $g_t = \nabla_\theta J(\theta_t)$ of the loss function with respect to parameters $\theta$:

1. **Update biased first moment estimate (Mean / Momentum):**
   $$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t$$

2. **Update biased second raw moment estimate (Variance / RMSProp):**
   $$v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$$

3. **Compute bias-corrected estimates:**
   Because $m_0$ and $v_0$ are initialized as vectors of $0$'s, they are biased toward zero—especially during the initial time steps and when decay rates ($\beta_1, \beta_2$) are close to $1$. Adam corrects this bias:
   $$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}$$
   $$\hat{v}_t = \frac{v_t}{1 - \beta_2^t}$$

4. **Update parameters:**
   $$\theta_{t+1} = \theta_t - \frac{\alpha}{\sqrt{\hat{v}_t} + \epsilon} \hat{m}_t$$

### Typical Default Hyperparameters
| Hyperparameter | Default Value | Description |
| :--- | :--- | :--- |
| $\alpha$ (Learning Rate) | $0.001$ | Step size for updating weights. |
| $\beta_1$ | $0.9$ | Exponential decay rate for the first moment estimates. |
| $\beta_2$ | $0.999$ | Exponential decay rate for the second moment estimates. |
| $\epsilon$ | $10^{-8}$ | Small constant to prevent division by zero. |

---

## 🌟 Why is Adam So Good?
- **Per-Parameter Adaptive Learning Rates:** Parameters with frequent, large gradients get smaller updates, while parameters with rare, informative gradients (common in medical symptoms) get larger updates.
- **Bias Correction:** Ensures stable and accurate updates right from the very first epochs of training.
- **Resilience to Noise:** The moving averages smooth out noisy gradients, preventing the model from jumping erratically.
- **Low Memory & Computational Overhead:** It only needs to store two moving averages per parameter ($m_t$ and $v_t$), making it efficient for large networks.
- **Minimal Tuning Required:** Out-of-the-box default hyperparameters work remarkably well across a wide range of tasks.

---

## 🧠 ANN Architecture (Example Setup)
*Update this section with your specific layer sizes and dataset details.*

- **Input Layer:** Matches the number of features in the medical dataset.
- **Hidden Layers:** Dense (fully connected) layers with `ReLU` activation (and optional `Dropout` to prevent overfitting).
- **Output Layer:**
  - `Sigmoid` activation (1 neuron) for binary classification (e.g., Disease vs. No Disease).
  - `Softmax` activation ($N$ neurons) for multi-class classification.
- **Loss Function:** Binary Cross-Entropy (or Categorical Cross-Entropy).
- **Optimizer:** `Adam`

---

## 🚀 Getting Started

### Prerequisites
Make sure you have Python installed along with the required libraries:
```bash
pip install numpy pandas scikit-learn tensorflow matplotlib
```

### Usage
1. Clone the repository:
   ```bash
   git clone https://github.com/your-username/your-repo-name.git
   cd your-repo-name
   ```
2. Run the training script / Jupyter Notebook:
   ```bash
   python train.py
   ```

---

## 📊 Results & Evaluation
- Recall Score & Classification Report
<img width="1375" height="623" alt="Screenshot (260)" src="https://github.com/user-attachments/assets/48e68798-8668-4f2d-bd62-1b235b1ba5b2" />
-  Accuracy Score
<img width="1424" height="446" alt="Screenshot (259)" src="https://github.com/user-attachments/assets/9612956a-84bb-47e7-a6f4-464517f4b445" />
-  With Adam vs SGD
<p align="center">
  <img src="https://github.com/user-attachments/assets/69ce52c9-d4d5-4bd6-b687-2ae432b5345e" width="48%" alt="Training Loss Graph" />
  <img src="https://github.com/user-attachments/assets/560d38e6-ce44-4e21-a0e8-8bd5ef9cabbe" width="48%" alt="Validation Accuracy Graph" /> 
</p>








