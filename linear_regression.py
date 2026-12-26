
# =====================================================
# LINEAR REGRESSION WITH ONE VARIABLE
# Dataset: Height vs Weight
# =====================================================

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import copy
import math

# 1. Load Dataset
data = pd.read_csv("height_weight.csv")

x_train = data["Height"].to_numpy()
y_train = data["Weight"].to_numpy()

# =====================================================
# 2. FEATURE SCALING
# =====================================================

x_mean = np.mean(x_train)
x_std = np.std(x_train)

x_norm = (x_train - x_mean) / x_std

# =====================================================
# 3. Compute Cost
# =====================================================

def compute_cost(x, y, w, b):
    m = x.shape[0]

    yp = np.dot(x, w) + b

    total_cost = (1 / (2 * m)) * np.sum((yp - y)**2)

    return total_cost

# =====================================================
# 4. Compute Gradient
# =====================================================

def compute_gradient(x, y, w, b):
    m = x.shape[0]

    yp = np.dot(x, w) + b

    dj_db = (1 / m) * np.sum(yp - y)

    dj_dw = (1 / m) * np.sum((yp - y) * x)

    return dj_dw, dj_db

# =====================================================
# 5. Batch Gradient Descent
# =====================================================

def gradient_descent(x, y, w_in, b_in,
                     cost_function, gradient_function,
                     alpha, num_iters):

    m = len(x)

    J_history = []
    w_history = []

    w = copy.deepcopy(w_in)
    b = b_in

    for i in range(num_iters):

        dj_dw, dj_db = gradient_function(x, y, w, b)

        w = w - alpha * dj_dw
        b = b - alpha * dj_db

        cost = cost_function(x, y, w, b)

        J_history.append(cost)
        w_history.append(w)

    return w, b, J_history, w_history

# =====================================================
# 6. Training the Model
# =====================================================

initial_w = 0.
initial_b = 0.

# Calculate Initial Cost
initial_cost = compute_cost(
    x_norm,
    y_train,
    initial_w,
    initial_b
)

print("\n========== INITIAL COST ==========")
print("Initial Cost:", initial_cost)

iterations = 5000
alpha = 0.01

w, b, J_history, w_history = gradient_descent(
    x_norm,
    y_train,
    initial_w,
    initial_b,
    compute_cost,
    compute_gradient,
    alpha,
    iterations
)

print("\n========== TRAINING RESULTS ==========")
print("Final w (Slope):", w)
print("Final b (Intercept):", b)
print("Final Cost:", J_history[-1])

# =====================================================
# 7. Regression Line Visualization
# =====================================================

plt.figure(figsize=(8, 6))

# Actual data points
plt.scatter(
    x_train,
    y_train,
    marker='x',
    c='r',
    label='Actual Data',
    s=50
)

x_line = np.linspace(min(x_train), max(x_train), 100)

x_line_norm = (x_line - x_mean) / x_std

y_line = w * x_line_norm + b

# Blue Regression line
plt.plot(
    x_line,
    y_line,
    c='b',
    linewidth=2,
    label='Regression Line'
)

plt.title("Linear Regression: Height vs Weight")
plt.xlabel("Height")
plt.ylabel("Weight")
plt.legend()
plt.grid(True, alpha=0.3)

plt.show()

# =====================================================
# 8. Prediction
# =====================================================

height_to_predict = 1.70

height_norm = (height_to_predict - x_mean) / x_std

predicted_weight = w * height_norm + b

print("\n========== PREDICTION ==========")

print(
    f"Height {height_to_predict} "
    f"Predicted Weight: {predicted_weight:.2f} kg"
)

