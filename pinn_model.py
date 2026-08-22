import torch
import torch.nn as nn
import numpy as np

class PINN(nn.Module):
    """
    Physics-Informed Neural Network (PINN) for solving the 1D Heat Equation:
    du/dt = alpha * d^2u/dx^2
    
    Domain: x in [0, 1], t in [0, 1]
    Boundary Conditions: u(0, t) = u(1, t) = 0
    Initial Condition: u(x, 0) = sin(pi * x)
    
    Analytical Solution: u(x, t) = exp(-pi^2 * alpha * t) * sin(pi * x)
    """
    def __init__(self, hidden_dim=50, num_layers=4):
        super(PINN, self).__init__()
        
        layers = []
        # Input layer: takes (x, t)
        layers.append(nn.Linear(2, hidden_dim))
        layers.append(nn.Tanh())
        
        # Hidden layers
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.Tanh())
            
        # Output layer: predicts u(x, t)
        layers.append(nn.Linear(hidden_dim, 1))
        
        self.net = nn.Sequential(*layers)

    def forward(self, x, t):
        # Concatenate x and t into a single input tensor
        inputs = torch.cat([x, t], dim=1)
        return self.net(inputs)

def compute_pde_residual(model, x, t, alpha=0.01):
    """
    Computes the residual of the 1D Heat Equation:
    residual = du/dt - alpha * d^2u/dx^2
    """
    # Enable gradient tracking for inputs
    x.requires_grad_(True)
    t.requires_grad_(True)
    
    # Predict u(x, t)
    u = model(x, t)
    
    # First derivative with respect to x and t
    grads = torch.autograd.grad(
        u, [x, t], 
        grad_outputs=torch.ones_like(u), 
        create_graph=True, 
        retain_graph=True
    )
    du_dx = grads[0]
    du_dt = grads[1]
    
    # Second derivative with respect to x
    du_dx2 = torch.autograd.grad(
        du_dx, x, 
        grad_outputs=torch.ones_like(du_dx), 
        create_graph=True
    )[0]
    
    # Heat equation residual
    residual = du_dt - alpha * du_dx2
    return residual

def train_pinn(epochs=1500, lr=0.001, alpha=0.05, num_collocation=2000, num_boundary=200, num_initial=200):
    model = PINN()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    # 1. Collocation points (physics loss)
    # Random points in the domain x in [0, 1] and t in [0, 1]
    x_col = torch.rand(num_collocation, 1)
    t_col = torch.rand(num_collocation, 1)
    
    # 2. Boundary conditions (u(0, t) = 0, u(1, t) = 0)
    t_b = torch.rand(num_boundary, 1)
    x_b0 = torch.zeros(num_boundary, 1)
    x_b1 = torch.ones(num_boundary, 1)
    
    # 3. Initial conditions (u(x, 0) = sin(pi * x))
    x_init = torch.rand(num_initial, 1)
    t_init = torch.zeros(num_initial, 1)
    u_init_target = torch.sin(np.pi * x_init)
    
    for epoch in range(epochs):
        optimizer.zero_grad()
        
        # Physics loss
        residual = compute_pde_residual(model, x_col, t_col, alpha)
        loss_physics = torch.mean(residual ** 2)
        
        # Boundary loss
        u_b0 = model(x_b0, t_b)
        u_b1 = model(x_b1, t_b)
        loss_boundary = torch.mean(u_b0 ** 2) + torch.mean(u_b1 ** 2)
        
        # Initial loss
        u_init = model(x_init, t_init)
        loss_initial = torch.mean((u_init - u_init_target) ** 2)
        
        # Total loss
        total_loss = loss_physics + 1.0 * loss_boundary + 1.0 * loss_initial
        
        total_loss.backward()
        optimizer.step()
        
        if epoch % 300 == 0:
            print(f"Epoch {epoch}/{epochs} | Loss: {total_loss.item():.6f} (Physics: {loss_physics.item():.6f}, BC: {loss_boundary.item():.6f}, IC: {loss_initial.item():.6f})")
            
    return model

if __name__ == "__main__":
    print("Testing PINN training...")
    trained_model = train_pinn(epochs=1000, alpha=0.05)
    print("Training finished successfully!")
