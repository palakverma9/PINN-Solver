# Physics-Informed Neural Network (PINN) - 1D Heat Equation

An interactive full-stack solver demonstrating **Physics-Informed Neural Networks (PINNs)** to model 1D heat conduction over space and time. Built to demonstrate the convergence of deep learning and numerical physics simulation.

---

## 📌 Overview
This project solves the **1D Heat Diffusion Equation**:
$$\frac{\partial u}{\partial t} = \alpha \frac{\partial^2 u}{\partial x^2}$$

subject to:
- **Boundary Conditions (BC):** $u(0, t) = u(1, t) = 0$
- **Initial Condition (IC):** $u(x, 0) = \sin(\pi x)$

### Theoretical Solution
The analytical solution to this system is:
$$u(x, t) = e^{-\pi^2 \alpha t} \sin(\pi x)$$

Instead of using traditional numerical grids (like Finite Difference Method/CFD), a **Multi-Layer Perceptron (MLP)** is trained to approximate $u(x, t)$ using **automatic differentiation (PyTorch Autograd)** to compute the PDE residual directly in the loss function.

---

## 🛠️ Tech Stack
- **AI/ML Engine:** PyTorch, NumPy (custom PINN with automatic differentiation)
- **Backend API:** FastAPI, Uvicorn
- **Interactive UI:** Vanilla CSS, JavaScript, Chart.js (Dark Mode Glassmorphism)

---

## 📂 File Structure
- `pinn_model.py`: Core PyTorch PINN model, physics residual computation, and training loops.
- `app.py`: FastAPI server serving predictions, training endpoints, and static HTML files.
- `index.html`: Dashboard UI with real-time temperature profile plots comparing the PINN model vs. the analytical solution over time.

---

## 🚀 How to Run Locally

### 1. Install Dependencies
Make sure you have Python 3.8+ installed. Install the required Python packages:
```bash
pip install torch numpy fastapi uvicorn pydantic
```

### 2. Start the Server
Run the FastAPI application from the project root:
```bash
python app.py
```

### 3. Open the Dashboard
Navigate to `http://127.0.0.1:8000` in your web browser. 

You can:
- Observe the pre-trained PINN solution immediately.
- Use the **slider** to scrub through time $t \in [0, 1]$ and watch the temperature distribution decay.
- Change hyperparameters (like diffusivity $\alpha$, learning rate, epochs) and click **Train PINN Model** to trigger training on the backend.
- View real-time training telemetry and average approximation error.
