import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import math
from tqdm import trange
import matplotlib.pyplot as plt
from scipy.interpolate import griddata
from functools import partial
import itertools
import os
from datetime import datetime


torch.manual_seed(1234)
np.random.seed(1234)



# creating output folder for logs and plots
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
output_folder = f"deeponet_kdvburgers_{timestamp}"
os.makedirs(output_folder, exist_ok=True)
print(f"Output folder created: {output_folder}")


log_file = open(os.path.join(output_folder, "training_log.txt"), "w")

def log_print(message):
    """Print to both console and log file"""
    print(message)
    log_file.write(message + "\n")
    log_file.flush()






if torch.cuda.is_available():
    device = torch.device('cuda')
    torch.set_default_dtype(torch.float32)
    DTYPE = torch.float32
    NP_DTYPE = np.float32
    log_print(f"Using CUDA device: {torch.cuda.get_device_name(0)}")
elif torch.backends.mps.is_available():
    device = torch.device('cpu')  
    torch.set_default_dtype(torch.float32)
    DTYPE = torch.float32
    NP_DTYPE = np.float32
    log_print("MPS available but using CPU for better performance")
else:
    device = torch.device('cpu')
    torch.set_default_dtype(torch.float64)
    DTYPE = torch.float64
    NP_DTYPE = np.float64
    log_print("Using CPU with float64")

log_print(f"Using device: {device}")
log_print(f"PyTorch version: {torch.__version__}")





class MLP(nn.Module):
    """Vanilla MLP with improved initialization"""
    def __init__(self, layers, activation=nn.Tanh):
        super(MLP, self).__init__()
        self.layers = nn.ModuleList()
        self.activation = activation()

        for i in range(len(layers) - 1):
            self.layers.append(nn.Linear(layers[i], layers[i+1]))


        for i, layer in enumerate(self.layers):
            if i < len(self.layers) - 1:
                nn.init.xavier_normal_(layer.weight, gain=5.0/3.0)  # Gain for tanh
            else:
                nn.init.xavier_normal_(layer.weight, gain=1.0)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        for i, layer in enumerate(self.layers[:-1]):
            x = self.activation(layer(x))
        x = self.layers[-1](x)
        return x


class ModifiedMLP(nn.Module):
    """Modified MLP architecture with residual connections"""
    def __init__(self, layers, activation=nn.Tanh):
        super(ModifiedMLP, self).__init__()
        self.activation = activation()


        self.U1 = nn.Linear(layers[0], layers[1])
        self.U2 = nn.Linear(layers[0], layers[1])


        self.layers = nn.ModuleList()
        for i in range(len(layers) - 1):
            self.layers.append(nn.Linear(layers[i], layers[i+1]))


        for layer in [self.U1, self.U2]:
            nn.init.xavier_normal_(layer.weight, gain=5.0/3.0)
            nn.init.zeros_(layer.bias)

        for i, layer in enumerate(self.layers):
            if i < len(self.layers) - 1:
                nn.init.xavier_normal_(layer.weight, gain=5.0/3.0)
            else:
                nn.init.xavier_normal_(layer.weight, gain=1.0)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        U = self.activation(self.U1(x))
        V = self.activation(self.U2(x))

        inputs = x
        for i, layer in enumerate(self.layers[:-1]):
            outputs = self.activation(layer(inputs))
            inputs = outputs * U + (1 - outputs) * V

        outputs = self.layers[-1](inputs)
        return outputs


class FourierFeatureNet(nn.Module):
    """Network with random Fourier features for better high-frequency learning"""
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers, sigma=10.0):
        super(FourierFeatureNet, self).__init__()

        # Random Fourier feature mapping
        self.B = nn.Parameter(torch.randn(input_dim, hidden_dim) * sigma, requires_grad=False)

        # Building network
        layers = []
        layers.append(nn.Linear(2 * hidden_dim, hidden_dim))
        layers.append(nn.Tanh())

        for _ in range(num_layers - 2):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.Tanh())

        layers.append(nn.Linear(hidden_dim, output_dim))

        self.net = nn.Sequential(*layers)

        # Initialize
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        # Apply Fourier features
        x_proj = torch.matmul(x, self.B)
        x_fourier = torch.cat([torch.cos(x_proj), torch.sin(x_proj)], dim=-1)
        return self.net(x_fourier)


class ValueMLPs(nn.Module):
    """Multiple small MLPs with different activation functions to replace U_transform"""
    def __init__(self, input_dim, output_dim, num_mlps=4):
        super(ValueMLPs, self).__init__()
        self.num_mlps = num_mlps

        # different activation functions for diversity
        activations = [nn.Tanh(), nn.ReLU(), nn.GELU(), nn.Sigmoid()]

        self.mlps = nn.ModuleList()
        for i in range(num_mlps):
            layers = []
            # Small 2-layer MLPs
            layers.append(nn.Linear(input_dim, 20))
            layers.append(activations[i % len(activations)])
            layers.append(nn.Linear(20, output_dim))

            mlp = nn.Sequential(*layers)
            # Initialize with small weights
            for layer in mlp:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_normal_(layer.weight, gain=0.5)
                    nn.init.zeros_(layer.bias)

            self.mlps.append(mlp)

        # Learnable weights for combining MLPs
        self.combination_weights = nn.Parameter(torch.ones(num_mlps) / num_mlps)

    def forward(self, x):
        """Forward pass combining outputs from multiple MLPs"""
        outputs = []
        for i, mlp in enumerate(self.mlps):
            outputs.append(mlp(x))

        # Stack and combine with learnable weights
        stacked = torch.stack(outputs, dim=0)  # (num_mlps, batch, output_dim)
        weights = torch.softmax(self.combination_weights, dim=0)

        # Weighted combination
        combined = torch.sum(stacked * weights.view(-1, 1, 1), dim=0)

        return combined




class DataGenerator(Dataset):
    def __init__(self, coords, batch_size=64, device='cpu', normalize=True):
        """
        Simplified data generator that only stores coordinates
        coords: tuple of coordinate arrays
        """
        self.device = device
        self.batch_size = batch_size

        # Store coordinates
        if len(coords) == 1:  # IC case (just x)
            self.x = torch.tensor(coords[0], dtype=DTYPE, device=device)
            self.t = torch.zeros_like(self.x)
        elif len(coords) == 2:  # BC or residual case (x, t)
            self.x = torch.tensor(coords[0], dtype=DTYPE, device=device)
            self.t = torch.tensor(coords[1], dtype=DTYPE, device=device)

        self.N = len(self.x)

        # Normalize coordinates
        if normalize:
            self.x_mean = self.x.mean()
            self.x_std = self.x.std() + 1e-8
            self.x_norm = (self.x - self.x_mean) / self.x_std

            self.t_mean = self.t.mean()
            self.t_std = self.t.std() + 1e-8
            self.t_norm = (self.t - self.t_mean) / self.t_std
        else:
            self.x_norm = self.x
            self.t_norm = self.t

    def __len__(self):
        return self.N // self.batch_size

    def __getitem__(self, idx):
        indices = torch.randperm(self.N, device=self.device)[:self.batch_size]
        return self.x[indices], self.t[indices]



class HBPP(nn.Module):
    def __init__(self, branch_layers, trunk_layers, input_transform_layers, scaling_layers, 
                 x_sensors, modified_mlp=True, use_fourier=False):
        super(HBPP, self).__init__()

        # Store x_sensors for U_transform
        self.register_buffer('x_sensors', torch.tensor(x_sensors, dtype=DTYPE))
        # Store the function values
        self.register_buffer('u_funcs_flat', None)  # will be set later

        # Get the output dimension from branch and trunk networks
        self.branch_output_dim = branch_layers[-1]
        self.trunk_output_dim = trunk_layers[-1]

        # Ensure branch and trunk have same output dimension for attention
        assert self.branch_output_dim == self.trunk_output_dim, "Branch and trunk must have same output dimension"

        self.hidden_dim = self.branch_output_dim
        self.scale_factor = math.sqrt(self.hidden_dim)

        # Output projection to scalar
        self.out_proj = nn.Linear(self.hidden_dim, 1)

        # Choose network type
        if use_fourier:
            self.branch_net = ModifiedMLP(branch_layers, activation=nn.Tanh)
            self.trunk_net = FourierFeatureNet(
                input_dim=2,  # x, t
                hidden_dim=trunk_layers[1],
                output_dim=trunk_layers[-1],
                num_layers=len(trunk_layers)-1,
                sigma=1.0  # small sigma keeps the trunk gradients in check
            )
            self.scaling_net = ModifiedMLP(scaling_layers, activation=nn.Tanh)
            self.trans_net = ModifiedMLP(input_transform_layers, activation=nn.Tanh)
        elif modified_mlp:
            self.branch_net = ModifiedMLP(branch_layers, activation=nn.Tanh)
            self.trunk_net = ModifiedMLP(trunk_layers, activation=nn.Tanh)
            self.scaling_net = ModifiedMLP(scaling_layers, activation=nn.Tanh)
            self.trans_net = ModifiedMLP(input_transform_layers, activation=nn.Tanh)
        else:
            self.branch_net = MLP(branch_layers, activation=nn.Tanh)
            self.trunk_net = MLP(trunk_layers, activation=nn.Tanh)
            self.scaling_net = MLP(scaling_layers, activation=nn.Tanh)
            self.trans_net = MLP(input_transform_layers, activation=nn.Tanh)


        for i, layer in enumerate(self.trans_net.layers):
            if isinstance(layer, nn.Linear):
                if i == len(self.trans_net.layers) - 1:
                    # last layer kept small
                    nn.init.xavier_uniform_(layer.weight, gain=0.1)
                else:
                    nn.init.xavier_uniform_(layer.weight, gain=1.0)
                nn.init.zeros_(layer.bias)


        self.use_value_mlps = False 
        if self.use_value_mlps:
            # Input: scaled coordinates (2) + branch features (hidden_dim) + trunk features (hidden_dim)
            value_input_dim = 2 + 2 * self.hidden_dim
            self.value_mlps = ValueMLPs(value_input_dim, self.hidden_dim, num_mlps=4)
            log_print("Using ValueMLPs instead of U_transform")
        else:
            log_print("Using U_transform with gradient flow")

        # Add bias parameter
        self.bias = nn.Parameter(torch.zeros(1, dtype=DTYPE))

        # learnable weight on the U_transform contribution, start it small
        self.u_transform_weight = nn.Parameter(torch.ones(1, dtype=DTYPE) * 0.01)


        self.register_buffer('u_transform_mean', torch.zeros(1, dtype=DTYPE))
        self.register_buffer('u_transform_std', torch.ones(1, dtype=DTYPE))

        # Add learnable MLPs to the function set
        self.num_learnable_funcs = 20  # More learnable functions
        self.learnable_funcs = nn.ModuleList()
        for i in range(self.num_learnable_funcs):
            # Different architectures for diversity
            if i < 5:
                # Shallow but wide
                mlp = nn.Sequential(
                    nn.Linear(1, 64),
                    nn.Tanh() if i % 2 == 0 else nn.GELU(),
                    nn.Linear(64, 1)
                )
            else:
                # Deep and narrow
                activations = [nn.Tanh(), nn.GELU(), nn.Sigmoid(), nn.SiLU(), nn.Softplus()]
                mlp = nn.Sequential(
                    nn.Linear(1, 32),
                    activations[i % len(activations)],
                    nn.Linear(32, 32),
                    activations[i % len(activations)],
                    nn.Linear(32, 32),
                    activations[i % len(activations)],
                    nn.Linear(32, 1)
                )
            # Initialize with small weights
            for layer in mlp:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight, gain=0.1)
                    nn.init.zeros_(layer.bias)
            self.learnable_funcs.append(mlp)
        # Add specialized functions for sharp profiles
        for i in range(10, 15):  # 5 sharp profile specialists
            mlp = nn.Sequential(
                nn.Linear(1, 32),
                nn.Tanh(),
                nn.Linear(32, 64),
                nn.Tanh(),
                nn.Linear(64, 32),
                nn.Tanh(),
                nn.Linear(32, 1)
            )
            # Initialize with smaller weights for sharper features
            for layer in mlp:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight, gain=0.05)  # Smaller gain
                    nn.init.zeros_(layer.bias)
            self.learnable_funcs.append(mlp)



        # Move to device
        self.device = device
        self.to(self.device)

        # Loggers
        self.loss_log = []
        self.loss_ic_log = []
        self.loss_bc_log = []
        self.loss_res_log = []

        # Store rand_pars for U_transform
        self.rand_pars = None

        # Set current iteration for dynamic weight scheduling
        self.current_iteration = 0


    def set_u_funcs(self, u_funcs):
        """Set the function values that will be used for all forward passes"""
        u_funcs_flat = torch.tensor(u_funcs.flatten(), dtype=DTYPE, device=self.device)
        self.register_buffer('u_funcs_flat', u_funcs_flat)
    def set_rand_pars(self, rand_pars):
        """Set the random parameters for U_transform"""
        self.rand_pars = rand_pars

        # Pre-compute U_transform statistics for normalization
        log_print("Computing U_transform statistics for normalization...")
        with torch.no_grad():
            # Sample many points to estimate statistics
            n_samples = 2000
            x_samples = torch.linspace(-15, 15, n_samples, device=self.device, dtype=DTYPE)
            t_samples = torch.zeros_like(x_samples)

            all_u_values = []
            # Use all functions including learnable ones
            total_funcs = len(rand_pars) + self.num_learnable_funcs
            for i in range(min(total_funcs, 100)):  # Sample up to 100 functions
                y_samples = torch.stack([x_samples, t_samples], dim=1)
                batch_indices = torch.full((n_samples,), i, device=self.device)
                u_vals = self.U_transform(y_samples, batch_indices)
                all_u_values.append(u_vals)

            all_u_values = torch.cat(all_u_values)

            # Use robust statistics (percentiles) to handle outliers
            sorted_vals, _ = torch.sort(all_u_values.flatten())
            n = sorted_vals.shape[0]

            # Use 10th and 90th percentiles for robust estimation
            p10 = sorted_vals[int(n * 0.05)]
            p90 = sorted_vals[int(n * 0.95)]

            # Robust mean and std
            self.u_transform_mean = (p10 + p90) / 2
            self.u_transform_std = (p90 - p10) / 3.29  # Approximately 1 std for normal distribution

            # Ensure std is not too small
            self.u_transform_std = torch.maximum(self.u_transform_std, torch.tensor(0.1, device=self.device, dtype=DTYPE))



            log_print(f"  U_transform robust mean: {self.u_transform_mean.item():.4f}")
            log_print(f"  U_transform robust std: {self.u_transform_std.item():.4f}")
            log_print(f"  U_transform actual mean: {all_u_values.mean().item():.4f}")
            log_print(f"  U_transform actual std: {all_u_values.std().item():.4f}")





    def U_transform(self, y_scaled, batch_indices):
        """
        Generate ALL functions at given points
        y_scaled: scaled coordinates (batch, 2) 
        batch_indices: which training samples these correspond to (not used anymore)
        Returns: (batch, N_total_funcs) - value of each function at each point
        """
        batch_size = y_scaled.shape[0]
        N_total_funcs = len(self.rand_pars) + self.num_learnable_funcs
        m = self.x_sensors.shape[0]

        # Extract x coordinate
        x_points = y_scaled[:, 0]  # (batch,)

        # Initialize output tensor - now (batch, N_total_funcs)
        u_values = torch.zeros(batch_size, N_total_funcs, device=self.device, dtype=DTYPE)

        # Compute ALL functions for ALL points
        for func_idx in range(N_total_funcs):
            if func_idx >= len(self.rand_pars):
                # Learnable function
                mlp_idx = func_idx - len(self.rand_pars)
                # Vectorized computation for all batch points
                x_norm = x_points / 15.0  # Normalize for MLPs
                x_batch = x_norm.unsqueeze(1)
                u_values[:, func_idx] = self.learnable_funcs[mlp_idx](x_batch).squeeze(1)
            else:
                # Random function
                func_type, params = self.rand_pars[func_idx]

                if func_type == 'grf':
                    # Gaussian Random Field
                    length_scale, random_vec = params
                    length_scale_t = torch.tensor(length_scale, device=self.device, dtype=DTYPE)
                    random_vec_t = torch.tensor(random_vec, device=self.device, dtype=DTYPE)

                    # Vectorized RBF kernel computation
                    x_sensors_t = self.x_sensors
                    diffs = x_points.unsqueeze(1) - x_sensors_t.unsqueeze(0)  # (batch, m)
                    K_points = torch.exp(-0.5 * diffs**2 / length_scale_t**2)  # (batch, m)

                    # Precompute kernel matrix and alpha (could cache this)
                    diffs_sensors = x_sensors_t.unsqueeze(0) - x_sensors_t.unsqueeze(1)
                    K_sensors = torch.exp(-0.5 * diffs_sensors**2 / length_scale_t**2)
                    K_sensors = K_sensors + 1e-6 * torch.eye(m, device=self.device, dtype=DTYPE)
                    alpha = torch.linalg.solve(K_sensors, random_vec_t)

                    # Compute for all points at once
                    u_values[:, func_idx] = torch.matmul(K_points, alpha)

                elif func_type == 'fourier':
                    # Fourier function
                    n_modes, freq, phase, amplitude = params
                    freq_t = torch.tensor(freq, device=self.device, dtype=DTYPE)
                    phase_t = torch.tensor(phase, device=self.device, dtype=DTYPE)
                    amplitude_t = torch.tensor(amplitude, device=self.device, dtype=DTYPE)

                    u_values[:, func_idx] = amplitude_t * torch.sin(2 * np.pi * freq_t * x_points + phase_t)

                elif func_type == 'polynomial':
                    # Polynomial
                    degree, coeffs = params
                    coeffs_t = torch.tensor(coeffs, device=self.device, dtype=DTYPE)

                    # Normalize x
                    x_norm = x_points / 15.0

                    # Vectorized Horner's method
                    result = torch.full_like(x_points, coeffs_t[0])
                    for j in range(1, len(coeffs_t)):
                        result = result * x_norm + coeffs_t[j]
                    u_values[:, func_idx] = result

                elif func_type == 'wavelet':
                    # Wavelet function
                    center, width, amplitude = params
                    center_t = torch.tensor(center, device=self.device, dtype=DTYPE)
                    width_t = torch.tensor(width, device=self.device, dtype=DTYPE)
                    amplitude_t = torch.tensor(amplitude, device=self.device, dtype=DTYPE)

                    exp_term = torch.exp(-(x_points - center_t)**2 / (2 * width_t**2))
                    cos_term = torch.cos(2 * np.pi * (x_points - center_t) / width_t)
                    u_values[:, func_idx] = amplitude_t * exp_term * cos_term

                elif func_type == 'initial_condition':
                    # It's exp(-x^2)
                    u_values[:, func_idx] = torch.exp(-x_points**2)

                elif func_type == 'gaussian_modes':
                    # Gaussian modes
                    n_modes, mode_params, x_min, x_max = params

                    result = torch.zeros_like(x_points)
                    for A, x0, sigma in mode_params:
                        A_t = torch.tensor(A, device=self.device, dtype=DTYPE)
                        x0_t = torch.tensor(x0, device=self.device, dtype=DTYPE)
                        sigma_t = torch.tensor(sigma, device=self.device, dtype=DTYPE)
                        x_min_t = torch.tensor(x_min, device=self.device, dtype=DTYPE)
                        x_max_t = torch.tensor(x_max, device=self.device, dtype=DTYPE)

                        # Gaussian mode
                        mode = A_t * torch.exp(-((x_points - x0_t)**2) / (2 * sigma_t**2))

                        # Boundary decay
                        left_decay = torch.exp(-0.1 * (x_points - x_min_t)**2)
                        right_decay = torch.exp(-0.1 * (x_max_t - x_points)**2)
                        mode = mode * left_decay * right_decay

                        result = result + mode

                    u_values[:, func_idx] = result
                else:
                    # Unknown type
                    u_values[:, func_idx] = 0.0

        return u_values  # (batch, N_total_funcs)

    def operator_net(self, u, x, t, batch_indices=None):
        """
        DeepONet forward pass with transformer-like architecture
        u: branch input, shape (batch, m)
        x, t: trunk inputs, shape (batch,)
        batch_indices: indices indicating which training samples these correspond to
        """
        batch_size = x.shape[0]

        # Use stored functions for all points
        u = self.u_funcs_flat.unsqueeze(0).expand(batch_size, -1)

        # If batch_indices not provided, create default ones
        if batch_indices is None:
            batch_indices = torch.arange(batch_size, device=self.device)

        # Ensure x and t require gradients if needed
        if not x.requires_grad:
            x = x.detach().requires_grad_(True)
        if not t.requires_grad:
            t = t.detach().requires_grad_(True)

        # Normalize coordinates to help with gradient stability
        x_norm = x / 15.0  # Domain is [-15, 15]
        t_norm = t / 20.0  # Domain is [0, 20]

        # Stack normalized coordinates for trunk input
        y = torch.stack([x_norm, t_norm], dim=1)  # (batch, 2)

        # Get trunk output (query) - this depends on x, t
        T = self.trunk_net(y)  # (batch, hidden_dim)
        query = T.unsqueeze(1)  # (batch, 1, hidden_dim)

        # Get branch output (key) - this depends on u only
        B = self.branch_net(u)  # (batch, hidden_dim)
        key = B.unsqueeze(1)  # (batch, 1, hidden_dim)


        concat_features = torch.cat([B, T], dim=-1)  # (batch, 2*hidden_dim)
        scaling_output = self.scaling_net(concat_features)  # (batch, 4)
        mean_x = torch.tanh(scaling_output[:, 0:1]) * 0.1
        var_x = torch.sigmoid(scaling_output[:, 1:2]) * 0.5 + 0.5  # variance in [0.5, 1.0]

        mean_t = torch.tanh(scaling_output[:, 2:3]) * 0.1
        var_t = torch.sigmoid(scaling_output[:, 3:4]) * 0.5 + 0.5  # variance in [0.5, 1.0]


        y_scaled = torch.stack([
            (y[:, 0] - mean_x.squeeze()) / var_x.squeeze(),
            (y[:, 1] - mean_t.squeeze()) / var_t.squeeze()
        ], dim=1)


        # Scale back to original domain for U_transform
        x_scaled_original = y_scaled[:, 0] * 15.0

        y_for_u_transform = torch.stack([x_scaled_original, y_scaled[:, 1]*20], dim=1)




        u_transform_values = self.U_transform(y_for_u_transform, batch_indices)  # (batch, N_total_funcs)


        u_transform_scaled = u_transform_values / 10.0  # Simple scaling



        # Concatenate with trunk features as in your design
        u_transform_normalized = torch.cat([T, u_transform_scaled * self.u_transform_weight], dim=1)


        # Debug U_transform contribution
        if not hasattr(self, '_u_transform_debug'):
            self._u_transform_debug = True
            log_print(f"\nU_transform debug:")
            log_print(f"  u_transform_values mean: {u_transform_values.mean().item():.6f}")
            log_print(f"  u_transform_values std: {u_transform_values.std().item():.6f}")
            log_print(f"  u_transform_normalized mean: {u_transform_normalized.mean().item():.6f}")
            log_print(f"  u_transform_normalized std: {u_transform_normalized.std().item():.6f}")
            log_print(f"  u_transform_weight: {self.u_transform_weight.item():.6f}")

        # Raw U_transform contribution
        u_transform_raw = u_transform_normalized


        # Add residual connection from T for gradient flow
        value_input = u_transform_raw

        # Transform through trans_net with skip connection
        value_transformed_temp = self.trans_net(value_input)
        # Add skip connection with learnable weight
        skip_weight = 0.1  # Start with small skip
        value_transformed = value_transformed_temp + skip_weight * value_input[:, :self.hidden_dim]

        value = value_transformed.unsqueeze(1)  # (batch, 1, hidden_dim)


        # Attention mechanism
        attn_scores = torch.matmul(query, key.transpose(-2, -1)) / self.scale_factor  # (batch, 1, 1)
        attn_weights = torch.softmax(attn_scores, dim=-1)  # (batch, 1, 1)

        # Apply attention to values
        context = torch.matmul(attn_weights, value)  # (batch, 1, hidden_dim)

        # Final projection to scalar
        attn_output = self.out_proj(context.squeeze(1))  # (batch, 1)

        # Add bias
        outputs = attn_output + self.bias

        return outputs


    def residual_net(self, u, x, t, batch_indices=None):
        """
        Compute PDE residual for KdV-Burgers equation:
        u_t + epsilon u u_x - alpha u_xx + beta u_xxx = 0
        """
        # Ensure we have fresh tensors with gradient tracking
        x = x.detach().requires_grad_(True)
        t = t.detach().requires_grad_(True)

        # Compute s
        s = self.operator_net(u, x, t, batch_indices)

        # Debug: Check if s requires grad
        if not hasattr(self, '_debug_printed'):
            self._debug_printed = True
            log_print(f"Debug residual_net:")
            log_print(f"  x requires_grad: {x.requires_grad}")
            log_print(f"  t requires_grad: {t.requires_grad}")
            log_print(f"  s shape: {s.shape}")
            log_print(f"  s requires_grad: {s.requires_grad}")
            log_print(f"  s has grad_fn: {s.grad_fn is not None}")

        # Check if we can compute gradients
        if s.grad_fn is None:
            log_print("WARNING: s has no grad_fn - returning zeros")
            return torch.zeros_like(s)

        # Compute first derivatives
        try:
            # Sum s to ensure we have a scalar for gradient computation
            s_sum = s.sum()
            grads = torch.autograd.grad(outputs=s_sum, inputs=[x, t], 
                                      create_graph=True, retain_graph=True)
            s_x = grads[0]
            s_t = grads[1]

            # Compute second derivative
            s_x_sum = s_x.sum()
            s_xx = torch.autograd.grad(outputs=s_x_sum, inputs=x,
                                       create_graph=True, retain_graph=True)[0]

            # Compute third derivative
            s_xx_sum = s_xx.sum()
            s_xxx = torch.autograd.grad(outputs=s_xx_sum, inputs=x,
                                        create_graph=True, retain_graph=True)[0]

            # KdV-Burgers equation residual with epsilon=1, alpha=0, beta=0.001
            epsilon = 1.0
            alpha = 0.0
            beta = 0.001

            # Ensure all tensors have the same shape
            s = s.view(-1, 1)
            s_t = s_t.view(-1, 1)
            s_x = s_x.view(-1, 1)
            s_xx = s_xx.view(-1, 1)
            s_xxx = s_xxx.view(-1, 1)


            s_xxx = torch.clamp(s_xxx, min=-100, max=100)  


            res = s_t + epsilon * s * s_x - alpha * s_xx + beta * s_xxx


            if not hasattr(self, '_debug_res_printed'):
                self._debug_res_printed = True
                log_print(f"  s_x mean: {s_x.mean().item():.6f}, std: {s_x.std().item():.6f}")
                log_print(f"  s_t mean: {s_t.mean().item():.6f}, std: {s_t.std().item():.6f}")
                log_print(f"  s_xx mean: {s_xx.mean().item():.6f}, std: {s_xx.std().item():.6f}")
                log_print(f"  s_xxx mean: {s_xxx.mean().item():.6f}, std: {s_xxx.std().item():.6f}")
                log_print(f"  res mean: {res.mean().item():.6f}, std: {res.std().item():.6f}")

            return res

        except Exception as e:
            log_print(f"Error computing gradients: {e}")
            import traceback
            traceback.print_exc()
            return torch.zeros_like(s)

    # In loss_ics, add a scaling factor to make IC loss more important
    def loss_ics(self, u, x_ic, batch_indices=None):
        """Initial condition loss with better weighting for exponential decay"""
        t_ic = torch.zeros_like(x_ic)
        s_pred = self.operator_net(u, x_ic, t_ic, batch_indices)
        s_exact = torch.exp(-x_ic**2).unsqueeze(1)

        # Use weighted loss that emphasizes the peak at x=0
        weight = torch.exp(-0.1 * x_ic**2)  # Higher weight near x=0
        loss = 10.0 * torch.mean(weight.unsqueeze(1) * (s_pred - s_exact)**2)
        return loss

    def loss_bcs(self, u, t_bc, batch_indices=None):
        """Aggressive boundary condition enforcement"""
        # Left boundary: x = -15
        x_left = torch.full_like(t_bc, -15.0)
        s_left = self.operator_net(u, x_left, t_bc, batch_indices)

        # Right boundary: x = 15
        x_right = torch.full_like(t_bc, 15.0)
        s_right = self.operator_net(u, x_right, t_bc, batch_indices)

        # Use both L2 and L4 norms for stronger enforcement
        loss_l2 = torch.mean(s_left**2) + torch.mean(s_right**2)
        loss_l4 = torch.mean(s_left**4) + torch.mean(s_right**4)

        # Also check near-boundary regions
        x_near_left = torch.full_like(t_bc, -14.5)
        x_near_right = torch.full_like(t_bc, 14.5)
        s_near_left = self.operator_net(u, x_near_left, t_bc, batch_indices)
        s_near_right = self.operator_net(u, x_near_right, t_bc, batch_indices)

        # Near boundaries should also be very small
        loss_near = 0.1 * (torch.mean(s_near_left**2) + torch.mean(s_near_right**2))

        return loss_l2 + 0.5 * loss_l4 + loss_near

    def loss_physics(self, u, x_r, t_r, batch_indices=None):
        """Stabilized physics loss"""
        # Enable gradient computation
        x_r = x_r.detach().requires_grad_(True)
        t_r = t_r.detach().requires_grad_(True)

        # Get solution
        s = self.operator_net(u, x_r, t_r, batch_indices)

        # Compute PDE residual
        res = self.residual_net(u, x_r, t_r, batch_indices)

        # Use Huber loss instead of L2 to handle outliers
        huber_delta = 1.0
        abs_res = torch.abs(res)
        huber_mask = abs_res <= huber_delta

        # Huber loss: L2 for small residuals, L1 for large ones
        loss_small = 0.5 * res**2
        loss_large = huber_delta * (abs_res - 0.5 * huber_delta)

        residual_loss = torch.where(huber_mask, loss_small, loss_large)

        # Simple time weighting without gradient-based weighting
        time_weight = 1.0 + t_r / 20.0
        weighted_loss = residual_loss * time_weight.unsqueeze(1)

        physics_loss = torch.mean(weighted_loss)

        # Add smoothness regularization
        if s.requires_grad:
            s_sum = s.sum()
            s_x = torch.autograd.grad(s_sum, x_r, create_graph=True, retain_graph=True)[0]

            # Penalize large gradients except near the peak
            x_abs = torch.abs(x_r)
            away_from_center = torch.sigmoid((x_abs - 3.0) * 2.0)  # Weight for regions away from center
            gradient_penalty = away_from_center * s_x**2

            smoothness_loss = 0.001 * torch.mean(gradient_penalty)
            total_loss = physics_loss + smoothness_loss
        else:
            total_loss = physics_loss

        return total_loss

    def loss_anti_oscillation(self, u, x_ao, t_ao, batch_indices=None):
        """Prevent high-frequency oscillations"""
        # Sample points densely
        n_points = x_ao.shape[0]

        # Evaluate at current points
        s = self.operator_net(u, x_ao, t_ao, batch_indices)

        # Evaluate at slightly shifted points
        dx = 0.1  # Small spatial shift
        x_shifted = x_ao + dx
        s_shifted = self.operator_net(u, x_shifted, t_ao, batch_indices)

        # Finite difference approximation of derivative
        s_x_approx = (s_shifted - s) / dx

        # In flat regions (away from peak), derivatives should be very small
        x_abs = torch.abs(x_ao)
        flat_region = torch.sigmoid((x_abs - 5.0) * 2.0)

        # Penalize large derivatives in flat regions
        oscillation_penalty = flat_region.unsqueeze(1) * s_x_approx**2

        return torch.mean(oscillation_penalty)

    def loss_temporal_consistency(self, u, x_tc, t_tc, dt=0.1, batch_indices=None):
        """Ensure temporal consistency by checking solution continuity"""
        # Evaluate at current time
        s_t = self.operator_net(u, x_tc, t_tc, batch_indices)

        # Evaluate at slightly later time
        t_next = t_tc + dt
        s_next = self.operator_net(u, x_tc, t_next, batch_indices)

        # The change should be smooth and small
        delta_s = (s_next - s_t) / dt

        # Penalize large changes
        consistency_loss = torch.mean(delta_s**2)

        return consistency_loss



    def loss_sharpness(self, u, x_s, t_s, batch_indices=None):
        """Selectively enforce flat regions without creating oscillations"""
        # Evaluate solution
        s = self.operator_net(u, x_s, t_s, batch_indices)

        # Only enforce flatness, don't try to create sharpness
        x_abs = torch.abs(x_s)

        # For regions far from origin, solution should decay smoothly to zero
        # We use exponential weight to smoothly transition
        flat_weight = torch.exp((x_abs - 8.0) * 0.3)  # Smooth exponential transition
        flat_weight = torch.clamp(flat_weight, 0.0, 10.0)

        # Penalize any non-zero values in flat regions
        flat_loss = torch.mean(flat_weight.unsqueeze(1) * torch.abs(s))

        # Also penalize oscillations by checking second derivatives in flat regions
        if s.requires_grad and t_s.mean() > 5.0:
            x_s_grad = x_s.detach().requires_grad_(True)
            s_check = self.operator_net(u, x_s_grad, t_s, batch_indices)
            if s_check.requires_grad:
                s_sum = s_check.sum()
                s_x = torch.autograd.grad(s_sum, x_s_grad, create_graph=True, retain_graph=True)[0]
                s_x_sum = s_x.sum()
                s_xx = torch.autograd.grad(s_x_sum, x_s_grad, create_graph=True)[0]

                # In flat regions, second derivative should also be near zero
                oscillation_penalty = flat_weight.unsqueeze(1) * s_xx**2
                oscillation_loss = 0.01 * torch.mean(oscillation_penalty)
            else:
                oscillation_loss = 0.0
        else:
            oscillation_loss = 0.0

        return flat_loss + oscillation_loss



    def loss(self, ics_batch, bcs_batch, res_batch, weights, batch_indices=None):
        """Total loss with adaptive weighting"""
        u_ic, x_ic = ics_batch
        u_bc, t_bc = bcs_batch
        u_r, (x_r, t_r) = res_batch

        # Create batch indices if not provided
        if batch_indices is None:
            batch_indices_ic = torch.arange(x_ic.shape[0], device=self.device) % len(self.rand_pars)
            batch_indices_bc = torch.arange(t_bc.shape[0], device=self.device) % len(self.rand_pars)
            batch_indices_r = torch.arange(x_r.shape[0], device=self.device) % len(self.rand_pars)
        else:
            batch_indices_ic, batch_indices_bc, batch_indices_r = batch_indices

        # Computing losses
        loss_ic = self.loss_ics(u_ic, x_ic, batch_indices_ic)
        loss_bc = self.loss_bcs(u_bc, t_bc, batch_indices_bc)
        loss_res = self.loss_physics(u_r, x_r, t_r, batch_indices_r)

        # Adding temporal consistency loss using a subset of residual points for efficiency
        n_tc = min(500, x_r.shape[0])
        idx_tc = torch.randperm(x_r.shape[0])[:n_tc]
        loss_tc = self.loss_temporal_consistency(
            u_r, x_r[idx_tc], t_r[idx_tc], dt=0.5, batch_indices=batch_indices_r[idx_tc]
        )




        # Add sharpness loss for later times
        if t_r.mean() > 5.0:  # Only apply for later times
            n_sharp = min(300, x_r.shape[0])
            idx_sharp = torch.randperm(x_r.shape[0])[:n_sharp]
            # Focus on later times
            mask_late = t_r[idx_sharp] > 10.0
            if mask_late.sum() > 0:
                loss_sharp = self.loss_sharpness(
                    u_r, 
                    x_r[idx_sharp][mask_late], 
                    t_r[idx_sharp][mask_late],
                    batch_indices=batch_indices_r[idx_sharp][mask_late] if batch_indices else None
                )
            else:
                loss_sharp = torch.tensor(0.0, device=self.device)
        else:
            loss_sharp = torch.tensor(0.0, device=self.device)


        # Add anti-oscillation loss
        n_ao = min(200, x_r.shape[0])
        idx_ao = torch.randperm(x_r.shape[0])[:n_ao]
        loss_ao = self.loss_anti_oscillation(
            u_r, x_r[idx_ao], t_r[idx_ao], 
            batch_indices=batch_indices_r[idx_ao] if batch_indices else None
        )

        if hasattr(self, 'current_iteration'):
            it = self.current_iteration
            # Faster ramp-up for physics since IC is good
            # More conservative physics multiplier
            if it < 200:
                physics_mult = 0.1
            elif it < 300:
                physics_mult = 0.3
            elif it < 500:
                physics_mult = 0.5
            else:
                physics_mult = 1.0  # Cap at 1.0 to prevent explosion

            # Adaptive IC weight - reduce once IC is good
            if it < 500:
                ic_weight = weights[0] * 5.0
            else:
                ic_weight = weights[0] * 2.0  # Reduce to focus on physics

            bc_weight = weights[1] * 2.0

            # temporal consistency weight
            tc_weight = 0.1 if it < 1000 else 0.5


            sharp_weight = 0.0 if it < 2000 else (0.1 if it < 4000 else 0.3)  # Much lower weight

            # Anti-oscillation weight
            ao_weight = 0.1 if it < 2000 else 1.0

            total_loss = (ic_weight * loss_ic + 
                         bc_weight * loss_bc + 
                         weights[2] * loss_res * physics_mult + 
                         tc_weight * loss_tc +
                         sharp_weight * loss_sharp +
                         ao_weight * loss_ao)

        return total_loss, loss_ic, loss_bc, loss_res



def generate_random_function(key, m, x_sensors, func_type='mixed'):
    """Generate diverse random input functions"""
    np.random.seed(key)

    if key == 0:
        # First function is always the exact IC
        u = np.exp(-x_sensors**2)
        return u, 'initial_condition', None

    # For other functions, use original mixed approach plus new types
    if func_type == 'grf':
        # Gaussian Random Field with RBF kernel
        length_scale = np.random.uniform(1.0, 5.0)
        def rbf_kernel(x1, x2, length_scale):
            x1 = x1.reshape(-1, 1)
            x2 = x2.reshape(-1, 1)
            diffs = x1 - x2.T
            return np.exp(-0.5 * diffs**2 / length_scale**2)

        K = rbf_kernel(x_sensors, x_sensors, length_scale)
        K += 1e-6 * np.eye(m)
        L = np.linalg.cholesky(K)
        random_vec = np.random.normal(0, 1, m)
        u = L @ random_vec
        params = (length_scale, random_vec)

    elif func_type == 'fourier':
        n_modes = np.random.randint(1, 5)
        u = np.zeros(m)
        freq = np.random.uniform(0.05, 0.3)
        phase = np.random.uniform(0, 2*np.pi)
        amplitude = np.random.uniform(0.5, 2.0)
        u = amplitude * np.sin(2 * np.pi * freq * x_sensors + phase)
        params = (n_modes, freq, phase, amplitude)

    elif func_type == 'polynomial':
        degree = np.random.randint(2, 8)
        coeffs = np.random.randn(degree + 1) * 0.1
        u = np.polyval(coeffs, x_sensors / 15.0)
        params = (degree, coeffs)

    elif func_type == 'wavelet':
        center = np.random.uniform(-10, 10)
        width = np.random.uniform(1, 5)
        amplitude = np.random.uniform(0.5, 2.0)
        u = amplitude * np.exp(-(x_sensors - center)**2 / (2 * width**2)) * \
            np.cos(2 * np.pi * (x_sensors - center) / width)
        params = (center, width, amplitude)

    elif func_type == 'gaussian_modes':
        # Your new gaussian modes type
        x_min, x_max = x_sensors[0], x_sensors[-1]
        n_modes = np.random.randint(1, 4)
        u = np.zeros_like(x_sensors)

        mode_params = []
        for _ in range(n_modes):
            # Amplitude
            A = np.random.uniform(0.1, 1.0)
            # Center location
            x0 = np.random.uniform(-5, 5)
            # Width
            sigma = np.random.uniform(0.5, 2.0)

            # Add Gaussian-like mode
            mode = A * np.exp(-((x_sensors - x0)**2) / (2 * sigma**2))

            # Ensure it decays at boundaries
            left_decay = np.exp(-0.1 * (x_sensors - x_min)**2)
            right_decay = np.exp(-0.1 * (x_max - x_sensors)**2)
            mode = mode * left_decay * right_decay

            u += mode
            mode_params.append((A, x0, sigma))

        params = (n_modes, mode_params, x_min, x_max)

    elif func_type == 'initial_condition':
        # Can use IC as a regular function type too
        u = np.exp(-x_sensors**2)
        params = None

    elif func_type == 'time_decay':
        # Functions that naturally decay with time
        decay_rate = np.random.uniform(0.01, 0.1)
        amplitude = np.random.uniform(0.5, 2.0)
        u = amplitude * np.exp(-x_sensors**2) * np.exp(-decay_rate * 0)  # at t=0
        params = (decay_rate, amplitude)

    elif func_type == 'traveling_wave':
        # Traveling wave solutions
        speed = np.random.uniform(-2.0, 2.0)  # Wave speed
        width = np.random.uniform(0.5, 3.0)   # Wave width
        amplitude = np.random.uniform(0.5, 2.0)
        center = np.random.uniform(-5, 5)

        # Sech-squared profile (common for solitons)
        u = amplitude / np.cosh((x_sensors - center) / width)**2
        params = (speed, width, amplitude, center)

    elif func_type == 'sharp_gaussian':
        # Very sharp Gaussian profiles
        center = np.random.uniform(-10, 10)
        width = np.random.uniform(0.1, 1.0)  # Much narrower
        amplitude = np.random.uniform(0.5, 2.0)
        u = amplitude * np.exp(-(x_sensors - center)**2 / (2 * width**2))
        params = (center, width, amplitude)
    elif func_type == 'mixed':
        # Include all types in the mix
        choice = np.random.choice(['grf','fourier', 'polynomial', 'wavelet', 'gaussian_modes', 'initial_condition', 'time_decay', 'traveling_wave', 'sharp_gaussian'])
        return generate_random_function(key, m, x_sensors, choice)

    # # Add small random noise
    # u += 0.05 * np.random.normal(0, 1, m)

    # # Normalize to reasonable range
    # u = u / (np.max(np.abs(u)) + 1e-8) * 2.0

    return u, func_type, params


def generate_training_data(N_train, m, P_ic, P_bc, Q, device='cpu'):
    """Generate diverse training data for physics-informed DeepONet"""
    # Domain
    x_min, x_max = -15.0, 15.0
    t_min, t_max = 0.0, 20.0

    # Fixed sensor locations
    x_sensors = np.cos(np.linspace(0, np.pi, m)) * 15
    x_sensors = np.sort(x_sensors)

    # Generate diverse random input functions
    u_funcs = []
    rand_pars = []
    for i in range(N_train):
        u, func_type, params = generate_random_function(i, m, x_sensors, func_type='mixed')
        u_funcs.append(u)
        rand_pars.append((func_type, params))
    u_funcs = np.array(u_funcs)  # Shape: (N_train, m)

    # Just generate coordinates - NO FUNCTION DUPLICATION
    x_ic_train = []
    x_bc_train = []
    t_bc_train = []
    x_r_train = []
    t_r_train = []

    for i in range(N_train):
        # IC points
        n_uniform = P_ic // 2
        n_gaussian = P_ic - n_uniform
        x_uniform = np.random.uniform(x_min, x_max, n_uniform)
        x_gaussian = np.random.normal(0, 5, n_gaussian)
        x_gaussian = np.clip(x_gaussian, x_min, x_max)
        x_ic = np.concatenate([x_uniform, x_gaussian])
        x_ic_train.extend(x_ic)

        # BC points
        t_early = np.random.uniform(t_min, 5.0, P_bc // 2)
        t_late = np.random.uniform(5.0, t_max, P_bc // 2)
        t_bc = np.concatenate([t_early, t_late])
        x_bc = np.zeros(P_bc)  # Not used but needed for consistency
        x_bc_train.extend(x_bc)
        t_bc_train.extend(t_bc)

        # Residual points
        n_center = int(0.5 * Q)
        n_uniform = Q - n_center
        x_center = np.random.normal(0, 3, n_center)
        x_center = np.clip(x_center, x_min, x_max)
        x_uniform = np.random.uniform(x_min, x_max, n_uniform)
        x_r = np.concatenate([x_center, x_uniform])

        n_early = int(0.2 * Q)
        n_middle = int(0.3 * Q)
        n_late = Q - n_early - n_middle
        t_early = np.random.uniform(0, 5, n_early)
        t_middle = np.random.uniform(5, 15, n_middle)
        t_late = np.random.uniform(15, 20, n_late)
        t_r = np.concatenate([t_early, t_middle, t_late])
        np.random.shuffle(t_r)

        x_r_train.extend(x_r)
        t_r_train.extend(t_r)

    x_ic_train = torch.tensor(x_ic_train, )
    x_bc_train = torch.tensor(x_bc_train, )
    t_bc_train = torch.tensor(t_bc_train, )
    x_r_train = torch.tensor(x_r_train, )
    t_r_train = torch.tensor(t_r_train, )

    return (x_ic_train, t_bc_train, x_r_train, t_r_train), rand_pars, u_funcs




class LossWeightAnnealing:
    def __init__(self, alpha=0.9, initial_weights=None):
        self.alpha = alpha
        self.weights = initial_weights if initial_weights is not None else [1.0, 1.0, 1.0]
        self.loss_history = {'ic': [], 'bc': [], 'res': []}

    def update(self, loss_ic, loss_bc, loss_res):
        self.loss_history['ic'].append(loss_ic)
        self.loss_history['bc'].append(loss_bc)
        self.loss_history['res'].append(loss_res)

        if len(self.loss_history['ic']) > 10:
            grad_ic = np.abs(np.mean(self.loss_history['ic'][-10:]) - np.mean(self.loss_history['ic'][-20:-10]))
            grad_bc = np.abs(np.mean(self.loss_history['bc'][-10:]) - np.mean(self.loss_history['bc'][-20:-10]))
            grad_res = np.abs(np.mean(self.loss_history['res'][-10:]) - np.mean(self.loss_history['res'][-20:-10]))

            grads = [grad_ic, grad_bc, grad_res]
            max_grad = max(grads) + 1e-8

            for i in range(3):
                self.weights[i] = self.alpha * self.weights[i] + (1 - self.alpha) * (max_grad / (grads[i] + 1e-8))

            total_weight = sum(self.weights)
            self.weights = [w / total_weight * 3.0 for w in self.weights]

        return self.weights




def train_model(model, coords_data, nIter=10000, learning_rate=1e-3, 
                batch_size=5000, lr_decay_rate=0.95, lr_decay_steps=1000):
    """Train the physics-informed DeepONet with improved techniques"""
    # Unpack coordinates
    x_ic, t_bc, x_r, t_r = coords_data

    # Create simple datasets with just coordinates
    ics_dataset = DataGenerator((x_ic,), batch_size, device=model.device, normalize=True)
    bcs_dataset = DataGenerator((torch.zeros_like(t_bc), t_bc), batch_size, device=model.device, normalize=True)
    res_dataset = DataGenerator((x_r, t_r), batch_size, device=model.device, normalize=True)

    # Optimizer
    optimizer = optim.Adam([
        {'params': model.branch_net.parameters(), 'lr': learning_rate},
        {'params': model.trunk_net.parameters(), 'lr': learning_rate},
        {'params': model.scaling_net.parameters(), 'lr': learning_rate * 0.5},
        {'params': model.trans_net.parameters(), 'lr': learning_rate * 0.1, 'weight_decay': 1e-3},
        {'params': model.u_transform_weight, 'lr': learning_rate * 2},
        {'params': model.learnable_funcs.parameters(), 'lr': learning_rate * 0.5},
        {'params': [model.bias, model.out_proj.weight, model.out_proj.bias], 'lr': learning_rate}
    ], betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-5)

    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=lr_decay_steps, gamma=lr_decay_rate)

    # Initialize adaptive weights
    weight_annealer = LossWeightAnnealing(alpha=0.9, initial_weights=[1.0, 1.0, 1.0])

    # Setup mixed precision training if available
    use_amp = False  # torch.cuda.is_available() and hasattr(torch.cuda.amp, 'autocast')
    scaler = None
    log_print("Mixed precision training disabled for stability")

    # Training loop
    pbar = trange(nIter)
    best_loss = float('inf')

    for it in pbar:
        model.current_iteration = it

        # Get batches - now just coordinates
        x_ic_batch, t_ic_batch = ics_dataset[0]
        x_bc_batch, t_bc_batch = bcs_dataset[0]
        x_r_batch, t_r_batch = res_dataset[0]

        # Denormalize coordinates
        x_ic_batch_denorm = x_ic_batch * ics_dataset.x_std + ics_dataset.x_mean
        t_bc_batch_denorm = t_bc_batch * bcs_dataset.t_std + bcs_dataset.t_mean
        x_r_batch_denorm = x_r_batch * res_dataset.x_std + res_dataset.x_mean
        t_r_batch_denorm = t_r_batch * res_dataset.t_std + res_dataset.t_mean

        # Enable gradients for residual computation
        x_r_batch_denorm = x_r_batch_denorm.requires_grad_(True)
        t_r_batch_denorm = t_r_batch_denorm.requires_grad_(True)

        # Forward pass
        optimizer.zero_grad(set_to_none=True)

        weights = weight_annealer.weights

        # Mixed precision context
        if use_amp:
            with torch.cuda.amp.autocast():
                # Pass None for u since model uses stored functions
                loss, loss_ic, loss_bc, loss_res = model.loss(
                    (None, x_ic_batch_denorm),
                    (None, t_bc_batch_denorm),
                    (None, (x_r_batch_denorm, t_r_batch_denorm)),
                    weights=weights
                )
        else:
            loss, loss_ic, loss_bc, loss_res = model.loss(
                (None, x_ic_batch_denorm),
                (None, t_bc_batch_denorm),
                (None, (x_r_batch_denorm, t_r_batch_denorm)),
                weights=weights
            )

        # Check for NaN
        if torch.isnan(loss):
            log_print(f"\nNaN detected at iteration {it}")
            break

        # Backward pass
        if use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            if it < 1000:
                clip_value = 1.0
            else:
                clip_value = 5.0
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_value)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if it < 1000:
                clip_value = 1.0
            else:
                clip_value = 5.0
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_value)
            optimizer.step()

        scheduler.step()

        # Update adaptive weights
        if it % 100 == 0 and it > 0:
            weights = weight_annealer.update(
                loss_ic.item(), 
                loss_bc.item(), 
                loss_res.item()
            )

        # Logging
        if it % 100 == 0:
            model.loss_log.append(loss.item())
            model.loss_ic_log.append(loss_ic.item())
            model.loss_bc_log.append(loss_bc.item())
            model.loss_res_log.append(loss_res.item())

            pbar.set_postfix({
                'Loss': f'{loss.item():.2e}',
                'IC': f'{loss_ic.item():.2e}',
                'BC': f'{loss_bc.item():.2e}',
                'Res': f'{loss_res.item():.2e}',
                'LR': f'{scheduler.get_last_lr()[0]:.2e}'
            })

            if loss.item() < best_loss:
                best_loss = loss.item()

            if loss.item() < 1e-6:
                log_print(f"\nConverged at iteration {it}!")
                break





def predict_solution(model, u_all_funcs, x_grid, t_grid, dataset_normalizers=None):
    """Predict solution for a given input function on a grid
    u_all_funcs: ALL training functions flattened, shape (N_train * m,)
    """
    model.eval()

    # Preparaition and normalization of input
    u_input = torch.tensor(u_all_funcs, dtype=DTYPE).unsqueeze(0).to(model.device)
    if dataset_normalizers:
        u_mean, u_std = dataset_normalizers
        u_input = (u_input - u_mean) / u_std

    # Flatten grid
    X, T = np.meshgrid(x_grid, t_grid)
    x_flat = X.flatten()
    t_flat = T.flatten()

    # Predict in batches
    batch_size = 5000
    predictions = []

    with torch.no_grad():
        for i in range(0, len(x_flat), batch_size):
            x_batch = torch.tensor(x_flat[i:i+batch_size], dtype=DTYPE).to(model.device)
            t_batch = torch.tensor(t_flat[i:i+batch_size], dtype=DTYPE).to(model.device)
            u_batch = u_input.repeat(len(x_batch), 1)

            pred = model.operator_net(u_batch, x_batch, t_batch)
            predictions.append(pred.cpu().numpy())

    predictions = np.concatenate(predictions)
    return predictions.reshape(X.shape)



if __name__ == "__main__":
    N_train = 200  # Number of training functions
    m = 256  # Number of sensors
    P_ic = 100  # IC points per sample
    P_bc = 100  # BC points per sample
    Q = 256  # Collocation points per sample
    N_total_funcs = N_train + 20 

    # Network architecture
    hidden_dim = 128
    branch_layers = [N_train * m, 128, 128, 128, hidden_dim]
    trunk_layers = [2, 64, 128, 64, hidden_dim]
    scaling_layers = [2 * hidden_dim, 64, 64, 64, 4]
    input_transform_layers = [N_total_funcs + hidden_dim, 128, 128, hidden_dim]

    # Generate training data
    log_print("Generating training data...")
    x_sensors = np.cos(np.linspace(-1, np.pi, m)) * 15
    x_sensors = np.sort(x_sensors)

    coords_data, rand_pars, u_funcs = generate_training_data(
        N_train, m, P_ic, P_bc, Q, device)

    log_print(f"Branch network input dimension: {N_train * m}")
    log_print(f"Number of training functions: {N_train}")
    log_print(f"Number of sensors per function: {m}")
    log_print(f"Memory usage for function storage: {u_funcs.nbytes / 1024 / 1024:.2f} MB")


    model = HBPP(branch_layers, trunk_layers, input_transform_layers, 
                        scaling_layers, x_sensors, modified_mlp=True, use_fourier=True)


    model.set_rand_pars(rand_pars)
    model.set_u_funcs(u_funcs)

    log_print(f"Model initialized on {model.device}")
    log_print(f"Total parameters: {sum(p.numel() for p in model.parameters())}")


    log_print("\nTraining model...")
    train_model(model, coords_data, 
                nIter=1500,
                learning_rate=6e-4,
                batch_size=1000,
                lr_decay_rate=0.85,
                lr_decay_steps=150)

    # Plot training history
    if len(model.loss_log) > 0:
        plt.figure(figsize=(15, 5))

        plt.subplot(1, 3, 1)
        plt.semilogy(model.loss_log, label='Total Loss', linewidth=2)
        plt.xlabel('Iteration (x100)')
        plt.ylabel('Loss')
        plt.title('Total Loss')
        plt.grid(True, alpha=0.3)
        plt.legend()

        plt.subplot(1, 3, 2)
        plt.semilogy(model.loss_ic_log, label='IC Loss', linewidth=2)
        plt.semilogy(model.loss_bc_log, label='BC Loss', linewidth=2)
        plt.semilogy(model.loss_res_log, label='Residual Loss', linewidth=2)
        plt.xlabel('Iteration (x100)')
        plt.ylabel('Loss')
        plt.title('Individual Losses')
        plt.legend()
        plt.grid(True, alpha=0.3)

        plt.subplot(1, 3, 3)
        ic_ratio = np.array(model.loss_ic_log) / (np.array(model.loss_log) + 1e-10)
        bc_ratio = np.array(model.loss_bc_log) / (np.array(model.loss_log) + 1e-10)
        res_ratio = np.array(model.loss_res_log) / (np.array(model.loss_log) + 1e-10)

        plt.plot(ic_ratio, label='IC/Total', linewidth=2)
        plt.plot(bc_ratio, label='BC/Total', linewidth=2)
        plt.plot(res_ratio, label='Res/Total', linewidth=2)
        plt.xlabel('Iteration (x100)')
        plt.ylabel('Loss Ratio')
        plt.title('Loss Ratios')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.ylim(0, 1)

        plt.tight_layout()
        plt.savefig(os.path.join(output_folder, 'training_history.png'), dpi=150)
        plt.close()
        log_print("Training history plot saved.")

    # Generate test case
    log_print("\nGenerating test solution...")
    x_test = np.linspace(-15, 15, 300)
    t_test = np.linspace(0, 20, 200)

    # For prediction, we still need the flattened functions
    u_all_funcs_flat = u_funcs.flatten()

    # Predict solution - model already has functions stored
    log_print("Predicting solution with all training functions as input...")

    # Update predict_solution to work with new approach
    def predict_solution_new(model, x_grid, t_grid):
        """Predict solution using stored functions"""
        model.eval()

        # Flatten grid
        X, T = np.meshgrid(x_grid, t_grid)
        x_flat = X.flatten()
        t_flat = T.flatten()

        # Predict in batches
        batch_size = 5000
        predictions = []

        with torch.no_grad():
            for i in range(0, len(x_flat), batch_size):
                x_batch = torch.tensor(x_flat[i:i+batch_size], dtype=DTYPE).to(model.device)
                t_batch = torch.tensor(t_flat[i:i+batch_size], dtype=DTYPE).to(model.device)

                # Pass None for u since model uses stored functions
                pred = model.operator_net(None, x_batch, t_batch)
                predictions.append(pred.cpu().numpy())

        predictions = np.concatenate(predictions)
        return predictions.reshape(X.shape)

    solution = predict_solution_new(model, x_test, t_test)

    # Visualization (same as before)
    test_func_idx = 0
    u_test_display = u_funcs[test_func_idx]

    plt.figure(figsize=(18, 12))

    # Input function
    plt.subplot(3, 3, 1)
    plt.plot(x_sensors, u_test_display, 'b-', linewidth=2)
    plt.xlabel('x')
    plt.ylabel('u(x)')
    plt.title(f'Example Input Function (Function #{test_func_idx+1})')
    plt.grid(True, alpha=0.3)
    plt.xlim(-15, 15)

    # Solution heatmap
    plt.subplot(3, 3, 2)
    im = plt.imshow(solution, extent=[x_test[0], x_test[-1], t_test[0], t_test[-1]], 
                    origin='lower', aspect='auto', cmap='RdBu_r')
    plt.colorbar(im)
    plt.xlabel('x')
    plt.ylabel('t')
    plt.title('Predicted Solution s(x,t)')

    # Solution at different times
    time_indices = [0, 40, 80, 120, 160, 199]
    for i, t_idx in enumerate(time_indices):
        plt.subplot(3, 3, i+3)
        plt.plot(x_test, solution[t_idx, :], 'b-', linewidth=2)
        plt.xlabel('x')
        plt.ylabel('s(x,t)')
        plt.title(f't = {t_test[t_idx]:.1f}')
        plt.grid(True, alpha=0.3)
        plt.xlim(-15, 15)

    # Check initial condition
    plt.subplot(3, 3, 9)
    ic_exact = np.exp(-x_test**2)
    plt.plot(x_test, ic_exact, 'r--', linewidth=2, label='IC: exp(-x^2)')
    plt.plot(x_test, solution[0, :], 'b-', linewidth=2, label='Predicted at t=0')
    plt.xlabel('x')
    plt.ylabel('s(x,0)')
    plt.title('Initial Condition Verification')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xlim(-15, 15)

    ic_error = np.mean((solution[0, :] - ic_exact)**2)
    plt.text(0.5, 0.02, f'IC MSE: {ic_error:.2e}', transform=plt.gca().transAxes, 
             ha='center', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, 'results.png'), dpi=150)
    plt.close()
    log_print("Results plot saved.")

    # 3D visualization
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')

    X, T = np.meshgrid(x_test[::2], t_test[::2])
    surf = ax.plot_surface(X, T, solution[::2, ::2], cmap='viridis', alpha=0.8)

    ax.set_xlabel('x')
    ax.set_ylabel('t')
    ax.set_zlabel('s(x,t)')
    ax.set_title('3D Visualization of Solution')

    fig.colorbar(surf, shrink=0.5, aspect=5)
    plt.savefig(os.path.join(output_folder, 'solution_3d.png'), dpi=150)
    plt.close()
    log_print("3D solution plot saved.")

    # Verify boundary conditions
    log_print("\nVerifying boundary conditions...")
    bc_left = solution[:, 0]
    bc_right = solution[:, -1]
    log_print(f"Left boundary (x=-15) max value: {np.max(np.abs(bc_left)):.2e}")
    log_print(f"Right boundary (x=15) max value: {np.max(np.abs(bc_right)):.2e}")

    # Check PDE residual
    log_print("\nChecking PDE residual at random points...")
    model.eval()

    n_test = 100
    x_sample = np.random.uniform(-14, 14, n_test)
    t_sample = np.random.uniform(0.1, 19.9, n_test)

    x_tensor = torch.tensor(x_sample, dtype=DTYPE).to(model.device)
    t_tensor = torch.tensor(t_sample, dtype=DTYPE).to(model.device)

    x_tensor.requires_grad_(True)
    t_tensor.requires_grad_(True)

    # Pass None for u since model uses stored functions
    residuals = model.residual_net(None, x_tensor, t_tensor)
    avg_residual = torch.mean(torch.abs(residuals)).item()
    max_residual = torch.max(torch.abs(residuals)).item()

    log_print(f"Average |residual|: {avg_residual:.2e}")
    log_print(f"Max |residual|: {max_residual:.2e}")

    log_print("\nTraining completed!")

    # Print final losses
    if len(model.loss_log) > 0:
        log_print(f"\nFinal Losses:")
        log_print(f"Total Loss: {model.loss_log[-1]:.4e}")
        log_print(f"IC Loss: {model.loss_ic_log[-1]:.4e}")
        log_print(f"BC Loss: {model.loss_bc_log[-1]:.4e}")
        log_print(f"Residual Loss: {model.loss_res_log[-1]:.4e}")

    # saving the model
    torch.save({
        'model_state_dict': model.state_dict(),
        'branch_layers': branch_layers,
        'trunk_layers': trunk_layers,
        'scaling_layers': scaling_layers,
        'input_transform_layers': input_transform_layers,
        'rand_pars': rand_pars,
        'x_sensors': x_sensors,
        'u_funcs': u_funcs,
        'loss_history': {
            'total': model.loss_log,
            'ic': model.loss_ic_log,
            'bc': model.loss_bc_log,
            'res': model.loss_res_log
        }
    }, os.path.join(output_folder, 'deeponet_transformer_model.pth'))
    log_print(f"\nModel saved to {os.path.join(output_folder, 'deeponet_transformer_model.pth')}")

    # Save results
    np.savez(os.path.join(output_folder, 'test_results.npz'),
             x_test=x_test,
             t_test=t_test,
             solution=solution,
             u_funcs=u_funcs,
             x_sensors=x_sensors)

    log_print(f"\nAll outputs saved to folder: {output_folder}")

    # Close log file
    log_file.close()