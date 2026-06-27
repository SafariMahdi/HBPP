import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import math
import os
import datetime
from tqdm import trange
import matplotlib.pyplot as plt
import time


torch.manual_seed(42)
np.random.seed(42)


if torch.cuda.is_available():
    device = torch.device('cuda')
    torch.set_default_dtype(torch.float32)
    DTYPE = torch.float32
    NP_DTYPE = np.float32
    torch.backends.cudnn.benchmark = True
    print(f"Using CUDA device: {torch.cuda.get_device_name(0)}")
else:
    device = torch.device('mps')
    torch.set_default_dtype(torch.float32)
    DTYPE = torch.float32
    NP_DTYPE = np.float32
    print("Using mps")

print(f"Using device: {device}")
print(f"PyTorch version: {torch.__version__}")


class MLP(nn.Module):
    def __init__(self, layers, activation=nn.GELU()):
        super(MLP, self).__init__()
        self.layers = nn.ModuleList()
        self.activation = activation

        for i in range(len(layers) - 1):
            self.layers.append(nn.Linear(layers[i], layers[i+1]))
            nn.init.kaiming_normal_(self.layers[i].weight, nonlinearity='relu')
            nn.init.zeros_(self.layers[i].bias)

    def forward(self, x):
        for i, layer in enumerate(self.layers[:-1]):
            x = self.activation(layer(x))
        return self.layers[-1](x)

class ModifiedMLP(nn.Module):
    def __init__(self, layers, activation=nn.GELU()):
        super(ModifiedMLP, self).__init__()
        self.activation = activation

        self.U1 = nn.Linear(layers[0], layers[1])
        self.U2 = nn.Linear(layers[0], layers[1])

        self.layers = nn.ModuleList()
        for i in range(len(layers) - 1):
            self.layers.append(nn.Linear(layers[i], layers[i+1]))


        for layer in [self.U1, self.U2] + list(self.layers):
            nn.init.kaiming_normal_(layer.weight, nonlinearity='relu')
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        U = self.activation(self.U1(x))
        V = self.activation(self.U2(x))

        inputs = x
        for i, layer in enumerate(self.layers[:-1]):
            outputs = self.activation(layer(inputs))
            inputs = outputs * U + (1 - outputs) * V

        return self.layers[-1](inputs)

class SimpleFourierNet(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()

        self.B = nn.Parameter(torch.randn(input_dim, hidden_dim) * 5.0, requires_grad=True)

        layers = [nn.Linear(2 * hidden_dim, hidden_dim), nn.GELU()]
        for _ in range(num_layers - 2):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.GELU()])
        layers.append(nn.Linear(hidden_dim, output_dim))

        self.net = nn.Sequential(*layers)

        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x_proj = torch.matmul(x, self.B)
        x_fourier = torch.cat([torch.cos(x_proj), torch.sin(x_proj)], dim=-1)
        return self.net(x_fourier)

class TrainableBasisFunction(nn.Module):
    """A trainable basis function that ensures oscillatory output"""
    def __init__(self, hidden_dim_range=(16, 64), num_layers_range=(2, 6), basis_idx=0, n_total_basis=50):
        super().__init__()

        torch.manual_seed(basis_idx * 1000 + 42)

        self.num_layers = torch.randint(num_layers_range[0], num_layers_range[1] + 1, (1,)).item()
        self.layers = nn.ModuleList()


        def sincos_activation(x):
            return 0.7 * torch.sin(x) + 0.3 * torch.cos(x * 2)


        dims = [1]  # Input
        for i in range(self.num_layers - 1):
            # hidden_dim = torch.randint(hidden_dim_range[0], hidden_dim_range[1] + 1, (1,)).item()
            hidden_dim = 32 # we just use fixed dimensions
            self.layer_norms = nn.ModuleList([
                nn.LayerNorm(hidden_dim) for _ in range(self.num_layers - 2)
            ])
            dims.append(hidden_dim)
        dims.append(2)  # Output TWO values (amplitude and phase modulation)

        # Create layers
        for i in range(self.num_layers):
            self.layers.append(nn.Linear(dims[i], dims[i+1]))

        # Target frequency for this basis
        freq_min = 0.5
        freq_max = 4.0
        self.base_freq = freq_min + (basis_idx / n_total_basis) * (freq_max - freq_min)
        self.phase = torch.rand(1).item() * 2 * np.pi

        # Initialize weights
        with torch.no_grad():
            # First layer - frequency encoding
            if len(self.layers) > 0:
                nn.init.normal_(self.layers[0].weight, 0, self.base_freq)
                nn.init.uniform_(self.layers[0].bias, -np.pi, np.pi)

            # Hidden layers
            for i in range(1, self.num_layers - 1):
                nn.init.xavier_uniform_(self.layers[i].weight, gain=0.5)
                nn.init.zeros_(self.layers[i].bias)

            # Output layer - small weights
            if self.num_layers > 0:
                nn.init.uniform_(self.layers[-1].weight, -0.1, 0.1)
                nn.init.zeros_(self.layers[-1].bias)

        # Choose activation
        self.activation = torch.nn.Tanh()
        self.output_activation = sincos_activation  # Force oscillatory output



    def forward(self, t):
        x = t

        for i in range(self.num_layers - 1): 
            identity = x
            x = self.layers[i](x)
            x = self.activation(x)

            # Add residual connection if dimensions match
            if identity.shape == x.shape:
                x = x + identity

        # Apply the FINAL layer to get the two outputs for modulation
        x = self.layers[-1](x)

        # Now, use the two outputs to construct the oscillatory signal.

        amplitude = torch.sigmoid(x[..., 0:1]) * 2  
        phase_mod = torch.tanh(x[..., 1:2]) * 0.5  

        # Generate the final oscillatory output for this basis function
        output = amplitude * torch.sin(self.base_freq * t + self.phase + phase_mod)

        return output

class HBPP(nn.Module):
    """HBPP with learnable basis functions for the harmonic oscillator."""
    def __init__(self, n_basis, branch_layers, trunk_layers, t_sensors):
        super().__init__()

        # Trainable basis functions
        self.basis_functions = nn.ModuleList([
            TrainableBasisFunction(
                hidden_dim_range=(128, 256), 
                num_layers_range=(8, 10),     
                basis_idx=i,
                n_total_basis=n_basis
            ) for i in range(n_basis)
        ])

        self.register_buffer('t_sensors', torch.tensor(t_sensors, dtype=DTYPE))
        self.n_basis = n_basis
        self.basis_dropout = nn.Dropout(p=0.2)  # 20% dropout
        self.active_basis = 1  # curriculum starts with a single basis function
        self.max_basis = n_basis
        self.m = len(t_sensors)
        self.hidden_dim = branch_layers[-1]

        # branch takes all basis function values at sensors
        # So input dimension is n_basis * m
        branch_input_dim = n_basis * self.m
        branch_layers_full = [branch_input_dim] + branch_layers[1:]

        # Networks
        self.branch_net = ModifiedMLP(branch_layers_full)
        # Trunk net takes only time t as input (1D for harmonic oscillator)
        self.trunk_net = SimpleFourierNet(1, trunk_layers[1], self.hidden_dim, len(trunk_layers)-1)


        self.scaling_net = ModifiedMLP([2*self.hidden_dim, 32, 32, 2])
        self.trans_net = ModifiedMLP([self.hidden_dim+self.n_basis, 128, 128, 128, self.hidden_dim])

        self.out_proj = nn.Linear(self.hidden_dim, 1)
        self.bias = nn.Parameter(torch.zeros(1))




        self.time_embed_dim = 32

        self.to(device)  


        self.register_buffer('embed_freqs', 
                            torch.exp(torch.arange(self.time_embed_dim//2, device=device, dtype=DTYPE) * 
                                     -(np.log(10.0) / (self.time_embed_dim//2))))

    def embed_time(self, t):
        """Add sinusoidal features to time"""
        half_dim = self.time_embed_dim // 2
        angles = t * self.embed_freqs.unsqueeze(0)

        sin_embed = torch.sin(angles)
        cos_embed = torch.cos(angles)
        time_embed = torch.cat([sin_embed, cos_embed], dim=-1)

        # Concatenate with original time
        return torch.cat([t, time_embed], dim=-1)




    def set_active_basis(self, n_active):
        """Sets the number of active basis functions for curriculum learning."""
        self.active_basis = min(n_active, self.max_basis)


    def get_basis_at_sensors(self):
        """Evaluate ACTIVE basis functions and manually zero out a percentage for training."""
        t_sensors_input = self.t_sensors.unsqueeze(1)
        basis_vals = []

        # loop over active basis functions
        for i in range(self.active_basis):
            vals = self.basis_functions[i](t_sensors_input).squeeze()
            basis_vals.append(vals)

        # Pad with zeros to keep tensor shape constant
        for _ in range(self.active_basis, self.n_basis):
            basis_vals.append(torch.zeros(self.m, device=self.t_sensors.device))

        basis_tensor = torch.stack(basis_vals) # Shape: (n_basis, m)


        if self.training and self.active_basis > 0:
            p = 0.2 # The percentage of basis functions to zero-out
            # Create a mask for the active functions. Shape: (active_basis, 1)
            # This ensures we zero-out the entire function output, not just some points
            mask = (torch.rand(self.active_basis, 1, device=basis_tensor.device) > p).float()

            # Apply the mask to the active part of the tensor
            basis_tensor[:self.active_basis, :] *= mask


        return basis_tensor.flatten()

    def forward(self, t):
        """Forward pass for a single IC (represented by basis functions)"""
        batch_size = t.shape[0]


        if not t.requires_grad:
            t = t.requires_grad_(True)

        # Get basis representation of the IC
        basis_at_sensors = self.get_basis_at_sensors()  # (n_basis * m,)


        branch_out = self.branch_net(basis_at_sensors.unsqueeze(0))  # (1, hidden_dim)
        B = branch_out.expand(batch_size, -1)  # (batch_size, hidden_dim)


        t_embedded = self.embed_time(t)  # (batch_size, 1 + time_embed_dim)
        T = self.trunk_net(t_embedded[:, :1])

        # Query from trunk, Key from branch
        query = T.unsqueeze(1)  # (batch, 1, hidden_dim)
        key = B.unsqueeze(1)    # (batch, 1, hidden_dim)

        # Scaling network
        concat_features = torch.cat([B, T], dim=-1)
        scaling_output = self.scaling_net(concat_features)
        mean = torch.tanh(scaling_output[:, 0:1]) * 0.1
        var = torch.sigmoid(scaling_output[:, 1:2]) * 0.8 + 0.6

        # Scale time coordinate
        t_scaled = (t - mean) / var


        basis_at_t = []
        for i in range(self.active_basis):
            vals = self.basis_functions[i](t_scaled).squeeze(-1)
            basis_at_t.append(vals)
        for _ in range(self.active_basis, self.n_basis):
            basis_at_t.append(torch.zeros(t.shape[0], device=t.device))

        basis_at_t = torch.stack(basis_at_t, dim=1)

        # --- Manual zero-out logic ---
        if self.training and self.active_basis > 0:
            p = 0.2 # The percentage of basis functions to zero-out
            # Create a mask. Shape: (1, active_basis) to broadcast across the batch
            mask = (torch.rand(1, self.active_basis, device=t.device) > p).float()

            # Apply the mask to only the active part of the tensor
            basis_at_t[:, :self.active_basis] *= mask

        # Transform to value
        value_input = torch.cat([T, basis_at_t], dim=1)
        value_transformed = self.trans_net(value_input)
        value = value_transformed.unsqueeze(1)  # (batch, 1, hidden_dim)

        # Attention
        scale_factor = math.sqrt(self.hidden_dim)
        attn_scores = torch.matmul(query, key.transpose(-2, -1)) / scale_factor
        attn_gate = torch.sigmoid(attn_scores)
        context = attn_gate * value

        # Output
        output = self.out_proj(context.squeeze(1))
        # output = torch.tanh(output + self.bias) * 1.5
        output = output + self.bias

        return output


    def compute_residual(self, t, m, mu, k):
        """Compute ODE residual for harmonic oscillator"""
        x = self.forward(t)

        # First derivative dx/dt
        x_t = torch.autograd.grad(x.sum(), t, create_graph=True)[0]
        # Second derivative d^2x/dt^2
        x_tt = torch.autograd.grad(x_t.sum(), t, create_graph=True)[0]

        # Harmonic oscillator equation: m*x_tt + mu*x_t + k*x = 0
        residual = m * x_tt + mu * x_t + k * x

        return residual

    def basis_orthogonality_loss(self):
        """Encourage orthogonal basis functions"""
        t_test = torch.linspace(0, 5, 100, device=device).unsqueeze(1)
        basis_vals = []

        for basis_func in self.basis_functions:
            vals = basis_func(t_test).squeeze()
            basis_vals.append(vals / (torch.norm(vals) + 1e-8))  # Normalize

        basis_matrix = torch.stack(basis_vals)  # (n_basis, 100)
        gram = torch.matmul(basis_matrix, basis_matrix.T)  # (n_basis, n_basis)

        # Penalty for non-orthogonal basis
        eye = torch.eye(self.n_basis, device=device)
        ortho_loss = torch.mean((gram - eye)**2)

        return ortho_loss * 0.01





    def loss_fn(self, t_ic, x0, v0, t_r, m, mu, k, iteration):
        """Compute loss for harmonic oscillator with a smooth weighting schedule."""
        # IC loss at t=0
        x_ic_pred = self.forward(t_ic)
        x_ic_true = torch.full_like(x_ic_pred, x0)
        loss_ic_x = torch.mean((x_ic_pred - x_ic_true)**2)

        # Initial velocity loss
        x_t = torch.autograd.grad(x_ic_pred.sum(), t_ic, create_graph=True, allow_unused=True)[0]
        # Handle case where gradient is None if t_ic is not used in the graph for some reason
        if x_t is None:
            x_t = torch.zeros_like(x_ic_pred)

        v_ic_true = torch.full_like(x_t, v0)
        loss_ic_v = torch.mean((x_t - v_ic_true)**2)

        # Physics loss
        res = self.compute_residual(t_r, m, mu, k)
        loss_res = torch.mean(res**2)

        ic_weight_end = 10.0
        ic_weight_start = 100.0

        # Sigmoid function to smoothly transition from 1 to 0 over ~5000 iterations
        annealing_factor = 1.0 - torch.sigmoid((torch.tensor(iteration, device=device) - 2500.0) / 500.0) 

        w_ic = ic_weight_end + (ic_weight_start - ic_weight_end) * annealing_factor
        w_physics = 1.0 + 14.0 * (1.0 - annealing_factor) # Goes from 1.0 to 15.0

        total = w_ic * (loss_ic_x + loss_ic_v) + w_physics * loss_res

        # Add orthogonality loss later in training
        if iteration > 2000:
            ortho_loss = self.basis_orthogonality_loss()
            total = total + ortho_loss * 0.1 # Use a smaller, fixed weight for regularization

        return total, loss_ic_x.item(), loss_ic_v.item(), loss_res.item()

def exact_solution(t, x0, v0, m, mu, k):
    """Exact solution for underdamped harmonic oscillator"""
    delta = mu / (2 * m)
    omega0 = np.sqrt(k / m)

    if delta < omega0:  # Underdamped
        omega = np.sqrt(omega0**2 - delta**2)
        A = x0
        B = (v0 + delta * x0) / omega
        x = np.exp(-delta * t) * (A * np.cos(omega * t) + B * np.sin(omega * t))
    elif delta == omega0:  # Critically damped
        x = np.exp(-delta * t) * (x0 + (v0 + delta * x0) * t)
    else:  # Overdamped
        r1 = -delta + np.sqrt(delta**2 - omega0**2)
        r2 = -delta - np.sqrt(delta**2 - omega0**2)
        A = (v0 - r2 * x0) / (r1 - r2)
        B = x0 - A
        x = A * np.exp(r1 * t) + B * np.exp(r2 * t)

    return x

def train_model(model, n_iter, batch_size, lr, output_folder, m, mu, k, x0, v0):
    """Train the model"""

    os.makedirs(output_folder, exist_ok=True)
    log_file = open(os.path.join(output_folder, 'training_log.txt'), 'w')
    losses = {'total': [], 'ic_x': [], 'ic_v': [], 'res': []}

    pbar = trange(n_iter)
    best_loss = float('inf')
    start_time = time.time()

    optimizer = optim.AdamW(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_iter, eta_min=1e-6)

    for it in pbar:
        if it > 0 and it % 300 == 0:
            new_basis_count = min(model.active_basis + 1, model.max_basis)
            if new_basis_count > model.active_basis:
                model.set_active_basis(new_basis_count)
                print(f"\nIteration {it}: Activating basis functions up to {model.active_basis}")



        # time sampling
        t_ic = torch.zeros(batch_size // 4, 1, device=device).requires_grad_(True)

        # Sample half the points randomly
        n_random = batch_size - (batch_size // 4)
        t_r_random = torch.rand(n_random, 1, device=device) * 5.0 # Domain [0, 5]

        # Combine them for the residual points
        t_r = t_r_random.requires_grad_(True)

            # Compute loss
        optimizer.zero_grad()
        loss, l_ic_x, l_ic_v, l_res = model.loss_fn(t_ic, x0, v0, t_r, m, mu, k, it)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        if it % 100 == 0:
            elapsed = time.time() - start_time
            it_per_sec = (it + 1) / elapsed

            losses['total'].append(loss.item())
            losses['ic_x'].append(l_ic_x)
            losses['ic_v'].append(l_ic_v)
            losses['res'].append(l_res)

            log_str = f"It: {it}, Loss: {loss.item():.2e}, IC_x: {l_ic_x:.2e}, IC_v: {l_ic_v:.2e}, Res: {l_res:.2e}, It/s: {it_per_sec:.1f}"
            pbar.set_description(log_str)
            log_file.write(log_str + '\n')

            if loss.item() < best_loss:
                best_loss = loss.item()
                torch.save(model.state_dict(), os.path.join(output_folder, 'best_model.pth'))

    log_file.close()

    # Plot training
    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    plt.semilogy(losses['total'])
    plt.title('Total Loss')
    plt.xlabel('Iteration (x100)')
    plt.grid(True)

    plt.subplot(1, 3, 2)
    plt.semilogy(losses['ic_x'], label='IC position')
    plt.semilogy(losses['ic_v'], label='IC velocity')
    plt.semilogy(losses['res'], label='Residual')
    plt.legend()
    plt.title('Loss Components')
    plt.xlabel('Iteration (x100)')
    plt.grid(True)

    plt.subplot(1, 3, 3)
    # Plot basis functions
    t_plot = torch.linspace(0, 5, 200, device=device).unsqueeze(1)
    with torch.no_grad():
        for i, basis in enumerate(model.basis_functions):
            if i < 10:  # Plot first 10
                y = basis(t_plot).cpu()
                plt.plot(t_plot.cpu(), y, alpha=0.7, label=f'Basis {i}')
    plt.xlabel('t')
    plt.ylabel('Basis value')
    plt.title('Learned Basis Functions')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, 'training.png'))
    plt.close()

    print(f"\nTraining completed in {elapsed:.1f}s")
    print(f"Best loss: {best_loss:.2e}")

def evaluate_model(model, output_folder, m, mu, k, x0, v0):
    """Evaluate the trained model"""
    model.load_state_dict(torch.load(os.path.join(output_folder, 'best_model.pth')))
    model.eval()

    # Create time grid
    t_np = np.linspace(0, 5, 1000)
    t = torch.tensor(t_np, dtype=DTYPE, device=device).unsqueeze(1)

    # Predict solution
    print("Predicting solution...")
    with torch.no_grad():
        x_pred = model.forward(t).cpu().numpy().squeeze()

    # Compute exact solution
    x_exact = exact_solution(t_np, x0, v0, m, mu, k)

    # Visualize
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # Solution comparison
    axes[0, 0].plot(t_np, x_exact, 'r-', linewidth=2, label='Exact')
    axes[0, 0].plot(t_np, x_pred, 'b--', linewidth=2, label='Predicted')
    axes[0, 0].set_title('Harmonic Oscillator Solution')
    axes[0, 0].set_xlabel('Time t')
    axes[0, 0].set_ylabel('Displacement x(t)')
    axes[0, 0].legend()
    axes[0, 0].grid(True)

    # Absolute error
    error = np.abs(x_pred - x_exact)
    axes[0, 1].plot(t_np, error)
    axes[0, 1].set_title('Absolute Error')
    axes[0, 1].set_xlabel('Time t')
    axes[0, 1].set_ylabel('|x_pred - x_exact|')
    axes[0, 1].grid(True)
    axes[0, 1].set_yscale('log')

    # Phase portrait
    # Compute velocity
    t_phase = torch.tensor(t_np, dtype=DTYPE, device=device).unsqueeze(1).requires_grad_(True)
    x_phase = model.forward(t_phase)
    v_phase = torch.autograd.grad(x_phase.sum(), t_phase, create_graph=False)[0]

    x_phase_np = x_phase.detach().cpu().numpy().squeeze()
    v_phase_np = v_phase.detach().cpu().numpy().squeeze()

    # Exact velocity
    v_exact = np.gradient(x_exact, t_np)

    axes[0, 2].plot(x_exact, v_exact, 'r-', linewidth=2, label='Exact')
    axes[0, 2].plot(x_phase_np, v_phase_np, 'b--', linewidth=2, label='Predicted')
    axes[0, 2].set_title('Phase Portrait')
    axes[0, 2].set_xlabel('Position x')
    axes[0, 2].set_ylabel('Velocity v')
    axes[0, 2].legend()
    axes[0, 2].grid(True)

    # Energy conservation
    E_kinetic = 0.5 * m * v_phase_np**2
    E_potential = 0.5 * k * x_phase_np**2
    E_total = E_kinetic + E_potential

    E_kinetic_exact = 0.5 * m * v_exact**2
    E_potential_exact = 0.5 * k * x_exact**2
    E_total_exact = E_kinetic_exact + E_potential_exact

    axes[1, 0].plot(t_np, E_total_exact, 'r-', linewidth=2, label='Exact Total Energy')
    axes[1, 0].plot(t_np, E_total, 'b--', linewidth=2, label='Predicted Total Energy')
    axes[1, 0].set_title('Energy Conservation')
    axes[1, 0].set_xlabel('Time t')
    axes[1, 0].set_ylabel('Total Energy')
    axes[1, 0].legend()
    axes[1, 0].grid(True)

    # Basis functions representation
    axes[1, 1].set_title('Basis Functions at Sensors')
    basis_vals = model.get_basis_at_sensors().cpu().detach().numpy()
    basis_vals = basis_vals.reshape(model.n_basis, model.m)
    im = axes[1, 1].imshow(basis_vals, aspect='auto', cmap='RdBu')
    axes[1, 1].set_xlabel('Sensor index')
    axes[1, 1].set_ylabel('Basis function')
    plt.colorbar(im, ax=axes[1, 1])

    # check physics residual
    print("\nChecking physics residual...")
    with torch.enable_grad():
        n_test = 1000
        t_test = torch.rand(n_test, 1, device=device) * 5
        t_test.requires_grad_(True)

        res = model.compute_residual(t_test, m, mu, k)
        res_np = res.detach().cpu().numpy()

        axes[1, 2].hist(res_np, bins=50, density=True)
        axes[1, 2].set_title('Physics Residual Distribution')
        axes[1, 2].set_xlabel('Residual value')
        axes[1, 2].set_ylabel('Density')
        axes[1, 2].grid(True)

        print(f"Residual stats:")
        print(f"  Mean: {np.mean(res_np):.2e}")
        print(f"  Std: {np.std(res_np):.2e}")
        print(f"  Max: {np.max(np.abs(res_np)):.2e}")

    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, 'evaluation.png'))
    plt.close()

    # Calculate metrics
    l2_error = np.sqrt(np.mean((x_pred - x_exact)**2))
    rel_l2_error = l2_error / np.sqrt(np.mean(x_exact**2))
    print(f"\nL2 Error: {l2_error:.2e}")
    print(f"Relative L2 Error: {rel_l2_error:.2e}")

    # Save metrics
    with open(os.path.join(output_folder, 'metrics.txt'), 'w') as f:
        f.write(f"L2 Error: {l2_error:.2e}\n")
        f.write(f"Relative L2 Error: {rel_l2_error:.2e}\n")
        f.write(f"Mean Residual: {np.mean(res_np):.2e}\n")
        f.write(f"Max Residual: {np.max(np.abs(res_np)):.2e}\n")

if __name__ == "__main__":
    timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    output_folder = f"harmonic_oscillator_{timestamp}"
    os.makedirs(output_folder, exist_ok=True)
    print(f"Output folder: {output_folder}")


    m = 1.0      # mass
    mu = 0.4     # damping coefficient
    k = 4.0      # spring constant
    x0 = 1.0     # initial position
    v0 = 0.0     # initial velocity

    # Hyperparameters
    n_basis = 32  # Number of basis functions
    m_sensors = 30  # Number of sensors

    # Architecture
    branch_layers = [n_basis * m_sensors, 128, 128, 128] 
    trunk_layers = [1, 128, 128, 128]

    # Create model
    t_sensors = np.linspace(0, 5, m_sensors)  # Time sensors
    model = HBPP(n_basis, branch_layers, trunk_layers, t_sensors)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Print physical parameters
    print(f"\nPhysical parameters:")
    print(f"  Mass (m): {m}")
    print(f"  Damping (mu): {mu}")
    print(f"  Spring constant (k): {k}")
    print(f"  Initial position (x0): {x0}")
    print(f"  Initial velocity (v0): {v0}")

    delta = mu / (2 * m)
    omega0 = np.sqrt(k / m)
    print(f"  delta = mu/(2m) = {delta:.2f}")
    print(f"  omega0 = sqrt(k/m) = {omega0:.2f}")
    if delta < omega0:
        print(f"  System is UNDERDAMPED (delta < omega0)")
    elif delta == omega0:
        print(f"  System is CRITICALLY DAMPED (delta = omega0)")
    else:
        print(f"  System is OVERDAMPED (delta > omega0)")

    # Train
    print("\nTraining...")
    train_model(model, n_iter=10000, batch_size=4096, lr=5e-4, 
                output_folder=output_folder, m=m, mu=mu, k=k, x0=x0, v0=v0)

    # Evaluate
    print("\nEvaluating...")
    evaluate_model(model, output_folder, m, mu, k, x0, v0)

    print(f"\nDone! Results in {output_folder}/")