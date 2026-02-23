# ==========================================
# Kolmogorov–Arnold Network (KAN)
# for Aspheric Lens Inverse Design
# ==========================================

# --- Import Libraries ---
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, r2_score

# --- Step 1: Import and Prepare Dataset ---
data = pd.read_csv("lens_dataset.csv")

print("Dataset Preview:")
print(data.head())
print("\nColumns:", list(data.columns))

# Adjust these names if needed (check your CSV header)
R = data['radius'].values
k = data['conic'].values
d = data['thickness'].values
n = data['refractive_index'].values
f = data['focal_length'].values
sa = data['spherical_aberration'].values

# Prepare inputs and outputs
X = np.column_stack((R, k, d, n))
y = np.column_stack((f, sa))

# Normalize
X_norm = (X - X.mean(0)) / X.std(0)
y_norm = (y - y.mean(0)) / y.std(0)

X_tensor = torch.tensor(X_norm, dtype=torch.float32)
y_tensor = torch.tensor(y_norm, dtype=torch.float32)

# --- Step 2: Define KAN Architecture ---
class KANLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(in_dim, out_dim))
        self.coefs = nn.Parameter(torch.randn(in_dim * out_dim, 4) * 0.1)
        self.grid = torch.linspace(-1, 1, 5).view(1, -1).expand(in_dim * out_dim, -1)

    def forward(self, x):
        bs = x.shape[0]
        x_exp = x.unsqueeze(2).expand(bs, x.shape[1], 5)
        basis = torch.cat([torch.pow(x_exp - self.grid, k) for k in range(4)], dim=-1)
        y = (basis * self.coefs.unsqueeze(0)).sum(-1).view(bs, x.shape[1], -1)
        return y.sum(1) * self.scale.t()

class KAN(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = KANLayer(4, 5)
        self.layer2 = KANLayer(5, 2)

    def forward(self, x):
        x = self.layer1(x)
        return self.layer2(x)

# --- Step 3: Train the Model ---
model = KAN()
optimizer = optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.MSELoss()

print("\nTraining KAN model...")
for epoch in range(300):
    optimizer.zero_grad()
    pred = model(X_tensor)
    loss = loss_fn(pred, y_tensor)
    loss.backward()
    optimizer.step()
    if epoch % 100 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item():.5f}")

# --- Step 4: Evaluate Accuracy ---
pred_y = model(X_tensor).detach().numpy() * y.std(0) + y.mean(0)

mse_f = mean_squared_error(y[:,0], pred_y[:,0])
mse_sa = mean_squared_error(y[:,1], pred_y[:,1])
r2_f = r2_score(y[:,0], pred_y[:,0])
r2_sa = r2_score(y[:,1], pred_y[:,1])

print("\nModel Accuracy:")
print(f"Focal Length → MSE: {mse_f:.4f}, R²: {r2_f:.4f}")
print(f"Spherical Aberration → MSE: {mse_sa:.6f}, R²: {r2_sa:.4f}")

# --- Step 5: Inverse Design ---
target = torch.tensor([[50.0, 0.01]])  # desired focal length, SA
target_norm = (target - torch.tensor(y.mean(0))) / torch.tensor(y.std(0))

params_init = torch.randn(4, requires_grad=True)
opt_inv = optim.Adam([params_init], lr=0.01)
loss_fn_inv = nn.MSELoss()

print("\nRunning Inverse Design...")
for step in range(500):
    opt_inv.zero_grad()
    pred_norm = model(params_init.unsqueeze(0))
    loss_inv = loss_fn_inv(pred_norm, target_norm)
    loss_inv.backward()
    opt_inv.step()
    if step % 100 == 0:
        print(f"Step {step}, Inverse Loss: {loss_inv.item():.5f}")

params_norm = params_init.detach().numpy()
params = params_norm * X.std(0) + X.mean(0)

print("\nOptimized Lens Parameters:")
print(f"Radius (R): {params[0]:.3f} mm")
print(f"Conic Constant (k): {params[1]:.3f}")
print(f"Thickness (d): {params[2]:.3f} mm")
print(f"Refractive Index (n): {params[3]:.3f}")

# --- Step 6: Plot Predictions ---
plt.figure(figsize=(6,5))
plt.scatter(y[:,0], pred_y[:,0], label="Focal Length (mm)", alpha=0.7)
plt.scatter(y[:,1], pred_y[:,1], label="Spherical Aberration", alpha=0.7)
plt.xlabel("Actual Values")
plt.ylabel("Predicted Values")
plt.title("KAN Model Predictions")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("KAN_results_plot.png")  # Save plot
plt.show()

print("\n✅ Training, prediction, and inverse design completed successfully!")
print("Plot saved as: KAN_results_plot.png")
