"""
2D Burgers equation with the learnable-basis HBPP. The basis functions are
evaluated together with torch.bmm, which is what keeps the 2D case affordable.

2D Burgers system:
  du/dt + u*du/dx + v*du/dy = nu*(d2u/dx2 + d2u/dy2)
  dv/dt + u*dv/dx + v*dv/dy = nu*(d2v/dx2 + d2v/dy2)
  IC: u(x,y,0) = -sin(pi*x)*sin(pi*y), v(x,y,0) = sin(pi*x)*sin(pi*y)
  BC: u = v = 0 on all boundaries, nu = 0.01/pi
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import math
import os
import datetime
from tqdm import trange
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import time

torch.manual_seed(42)
np.random.seed(42)


if torch.cuda.is_available():
    device = torch.device('cuda')
    DTYPE = torch.float32
    NP_DTYPE = np.float32
    torch.backends.cudnn.benchmark = True
    print(f"CUDA: {torch.cuda.get_device_name(0)}")
elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
    device = torch.device('mps')
    DTYPE = torch.float32
    NP_DTYPE = np.float32
    print("MPS")
else:
    device = torch.device('cpu')
    DTYPE = torch.float32
    NP_DTYPE = np.float32
    print("CPU")

torch.set_default_dtype(DTYPE)
print(f"Device: {device}, PyTorch: {torch.__version__}")

# Hyperparameters
N_BASIS      = 30
M_SENSORS    = 8        # 8x8 = 64 sensor points
HIDDEN_DIM   = 128
N_ITER       = 20000
BATCH_RES    = 4096     # (x,y,t) domain, so we sample more residual points
BATCH_IC     = 4096
BATCH_BC     = 2048
LR           = 1e-3
NU           = 0.01 / np.pi


class MLP(nn.Module):
    def __init__(self, layers, activation=nn.GELU()):
        super().__init__()
        self.layers = nn.ModuleList()
        self.activation = activation
        for i in range(len(layers) - 1):
            lin = nn.Linear(layers[i], layers[i + 1])
            nn.init.kaiming_normal_(lin.weight, nonlinearity='relu')
            nn.init.zeros_(lin.bias)
            self.layers.append(lin)

    def forward(self, x):
        for layer in self.layers[:-1]:
            x = self.activation(layer(x))
        return self.layers[-1](x)


class ModifiedMLP(nn.Module):
    """Residual-gated MLP."""
    def __init__(self, layers, activation=nn.GELU()):
        super().__init__()
        self.activation = activation
        self.U1 = nn.Linear(layers[0], layers[1])
        self.U2 = nn.Linear(layers[0], layers[1])
        self.layers = nn.ModuleList()
        for i in range(len(layers) - 1):
            self.layers.append(nn.Linear(layers[i], layers[i + 1]))
        for m in [self.U1, self.U2] + list(self.layers):
            nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
            nn.init.zeros_(m.bias)

    def forward(self, x):
        U = self.activation(self.U1(x))
        V = self.activation(self.U2(x))
        h = x
        for layer in self.layers[:-1]:
            o = self.activation(layer(h))
            h = o * U + (1 - o) * V
        return self.layers[-1](h)


class SimpleFourierNet(nn.Module):
    """Fourier feature trunk."""
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.B = nn.Parameter(torch.randn(input_dim, hidden_dim) * 5.0)
        layers = [nn.Linear(2 * hidden_dim, hidden_dim), nn.GELU()]
        for _ in range(num_layers - 2):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.GELU()]
        layers.append(nn.Linear(hidden_dim, output_dim))
        self.net = nn.Sequential(*layers)
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        proj = x @ self.B
        return self.net(torch.cat([torch.cos(proj), torch.sin(proj)], -1))



# All N_BASIS nets share the same shape, so we stack their weights and run them
# in one torch.bmm call instead of looping over a ModuleList.


class BatchedBasisFunctions2D(nn.Module):
    """
    N_BASIS small networks evaluated in parallel via batched matmul.
    Each basis function: xy -> [hidden layers with tanh + residual] -> (amplitude, phase_mod)
    Output: amplitude * sin(freq_x*x + phase_x + phase_mod) * sin(freq_y*y + phase_y + phase_mod)
    """
    def __init__(self, n_basis, hidden_dim=32, num_layers=3):
        super().__init__()
        self.n_basis = n_basis
        self.num_layers = num_layers

        # dims: [2, 32, 32, 2] for num_layers=3
        dims = [2] + [hidden_dim] * (num_layers - 1) + [2]

        self.layer_weights = nn.ParameterList()
        self.layer_biases = nn.ParameterList()

        for l_idx in range(num_layers):
            W = torch.empty(n_basis, dims[l_idx + 1], dims[l_idx])
            b = torch.empty(n_basis, dims[l_idx + 1])
            for i in range(n_basis):
                torch.manual_seed(i * 1000 + l_idx * 100 + 42)
                freq = 0.5 + (i / n_basis) * 3.5
                if l_idx == 0:
                    nn.init.normal_(W[i], 0, freq)
                    nn.init.uniform_(b[i], -np.pi, np.pi)
                elif l_idx < num_layers - 1:
                    nn.init.xavier_uniform_(W[i], gain=0.5)
                    nn.init.zeros_(b[i])
                else:
                    nn.init.xavier_uniform_(W[i], gain=1.0)  # proper scale for 48->2
                    nn.init.zeros_(b[i])
            self.layer_weights.append(nn.Parameter(W))
            self.layer_biases.append(nn.Parameter(b))

        # Per-basis oscillatory parameters (non-learnable but unique)
        torch.manual_seed(42)
        freq_x = torch.linspace(0.5, 4.0, n_basis)
        freq_y = torch.linspace(4.0, 0.5, n_basis)
        phase_x = torch.rand(n_basis) * 2 * np.pi
        phase_y = torch.rand(n_basis) * 2 * np.pi
        self.register_buffer('freq_x', freq_x)
        self.register_buffer('freq_y', freq_y)
        self.register_buffer('phase_x', phase_x)
        self.register_buffer('phase_y', phase_y)

    def forward(self, xy, active_n=None):
        """
        Args:
            xy: (batch, 2) spatial coordinates
            active_n: if set, only first active_n bases are computed, rest zeroed
        Returns: (batch, n_basis)
        """
        B = xy.shape[0]
        n = active_n if active_n is not None else self.n_basis

        # (n_basis, B, 2) -> expanding the input across all basis functions
        h = xy.unsqueeze(0).expand(self.n_basis, -1, -1)

        for l_idx in range(self.num_layers - 1):
            identity = h
            W = self.layer_weights[l_idx]   # (n_basis, out_dim, in_dim)
            b = self.layer_biases[l_idx]    # (n_basis, out_dim)
            h = torch.bmm(h, W.transpose(1, 2)) + b.unsqueeze(1)
            h = torch.tanh(h)
            if identity.shape == h.shape:
                h = h + identity

        # final layer -> (n_basis, B, 2)
        W = self.layer_weights[-1]
        b = self.layer_biases[-1]
        h = torch.bmm(h, W.transpose(1, 2)) + b.unsqueeze(1)

        amp = torch.sigmoid(h[:, :, 0]) * 1.5 + 0.5   # (n_basis, B) \in [0.5, 2.0]
        phi = torch.tanh(h[:, :, 1]) * 0.5           # (n_basis, B)

        xc = xy[:, 0]   # (B,)
        yc = xy[:, 1]   # (B,)

        sin_x = torch.sin(self.freq_x.unsqueeze(1) * xc.unsqueeze(0)
                          + self.phase_x.unsqueeze(1) + phi)
        sin_y = torch.sin(self.freq_y.unsqueeze(1) * yc.unsqueeze(0)
                          + self.phase_y.unsqueeze(1) + phi)

        out = amp * sin_x * sin_y   #(n_basis, B)

        # zero out inactive basis funcs
        if n < self.n_basis:
            out[n:] = 0.0

        return out.T   #(B,n_basis)


class HBPP2D(nn.Module):
    def __init__(self, n_basis, branch_layers, trunk_layers, xy_sensors):
        super().__init__()

        self.n_basis = n_basis
        self.m = xy_sensors.shape[0]
        self.hidden_dim = branch_layers[-1]
        self.active_basis = 15
        self.max_basis = n_basis

        self.register_buffer('xy_sensors', torch.tensor(xy_sensors, dtype=DTYPE))

        # wider hidden size, the 2D input needs a bit more capacity
        self.basis_functions = BatchedBasisFunctions2D(n_basis, hidden_dim=48, num_layers=3)

        branch_input_dim = n_basis * self.m
        branch_layers_full = [branch_input_dim] + branch_layers[1:]
        self.branch_net = ModifiedMLP(branch_layers_full)

        self.trunk_net = SimpleFourierNet(3, trunk_layers[1], self.hidden_dim,
                                          len(trunk_layers) - 1)

        # scaling net: concat(K, Q) -> (mu_x, mu_y, sigma_x, sigma_y), one per axis
        self.scaling_net = MLP([2 * self.hidden_dim, 64, 4])

        # transformation net: concat(Q, basis_at_y') -> value
        self.trans_net = MLP([self.hidden_dim + n_basis, 128, 128, self.hidden_dim])

        # Output projection  -> 2 (u, v)
        self.out_proj = nn.Linear(self.hidden_dim, 2)
        self.bias = nn.Parameter(torch.zeros(2))

        # Branch output cache (valid within one optimiser step)
        self._cached_branch = None
        self._cache_ok = False

        self.to(device)

    def set_active_basis(self, n):
        self.active_basis = min(n, self.max_basis)

    def invalidate_cache(self):
        self._cached_branch = None
        self._cache_ok = False

    # Branch (Key)(cached per step)
    def _branch_output(self, batch_size):
        if self._cache_ok and self._cached_branch is not None:
            return self._cached_branch.expand(batch_size, -1)

        # Evaluate all basis functions at sensor grid  -> (m, n_basis)
        basis_at_sensors = self.basis_functions(self.xy_sensors,
                                                 active_n=self.active_basis)
        v_phi = basis_at_sensors.T  # (n_basis, m)

        # dropout during training
        if self.training and self.active_basis > 0:
            mask = (torch.rand(self.active_basis, 1, device=v_phi.device) > 0.2).float()
            v_phi[:self.active_basis] = v_phi[:self.active_basis] * mask

        branch_in = v_phi.flatten().unsqueeze(0)        # (1, n_basis*m)
        self._cached_branch = self.branch_net(branch_in) # (1, hidden_dim)
        self._cache_ok = True
        return self._cached_branch.expand(batch_size, -1)


    def forward(self, x, y, t):
        bs = x.shape[0]

        if not x.requires_grad:
            x = x.requires_grad_(True)
        if not y.requires_grad:
            y = y.requires_grad_(True)
        if not t.requires_grad:
            t = t.requires_grad_(True)

        # Key  K = N_B(v_phi)
        K = self._branch_output(bs)                         # (bs, d_k)

        # Query  Q = N_T(gamma(x,y,t))
        coords = torch.stack([x, y, t], dim=1)              # (bs, 3)
        Q = self.trunk_net(coords)                           # (bs, d_k)

        # Dynamic scaling  y' = (y - mu) / sigma per axis
        concat_kq = torch.cat([K, Q], dim=-1)                # (bs, 2*d_k)
        scale_out = self.scaling_net(concat_kq)               # (bs, 4)
        mu_x  = torch.tanh(scale_out[:, 0:1]) * 0.1
        mu_y  = torch.tanh(scale_out[:, 1:2]) * 0.1
        sig_x = torch.sigmoid(scale_out[:, 2:3]) * 0.8 + 0.6
        sig_y = torch.sigmoid(scale_out[:, 3:4]) * 0.8 + 0.6
        x_sc = (x.unsqueeze(1) - mu_x) / sig_x               # (bs, 1)
        y_sc = (y.unsqueeze(1) - mu_y) / sig_y               # (bs, 1)
        xy_scaled = torch.cat([x_sc, y_sc], dim=1)           # (bs, 2)

        # Value  V = N_Tr(concat(Q, v_phi(y')))
        basis_at_xy = self.basis_functions(xy_scaled,
                                            active_n=self.active_basis)  # (bs, n_basis)
        # no dropout on the query-point basis: it would mess up the autograd
        # derivatives used in the PDE residual. The sensor-side dropout is enough.

        value_in = torch.cat([Q, basis_at_xy], dim=1)        # (bs, d_k + n_basis)
        V = self.trans_net(value_in)                          # (bs, d_k)

        # attention
        scale_factor = math.sqrt(self.hidden_dim)
        query = Q.unsqueeze(1)   # (bs, 1, d_k)
        key   = K.unsqueeze(1)   # (bs, 1, d_k)
        alpha = torch.matmul(query, key.transpose(-2, -1)) / scale_factor  # (bs,1,1)
        gate  = torch.sigmoid(alpha)         # scalar attention weight
        context = gate * V.unsqueeze(1)      # (bs, 1, d_k)

        out = self.out_proj(context.squeeze(1)) + self.bias  # (bs, 2)
        return out

    # PDE residual
    def compute_residual(self, x, y, t):
        uv = self.forward(x, y, t)
        u, v = uv[:, 0:1], uv[:, 1:2]

        u_x  = torch.autograd.grad(u.sum(), x, create_graph=True)[0]
        u_y  = torch.autograd.grad(u.sum(), y, create_graph=True)[0]
        u_t  = torch.autograd.grad(u.sum(), t, create_graph=True)[0]
        u_xx = torch.autograd.grad(u_x.sum(), x, create_graph=True)[0]
        u_yy = torch.autograd.grad(u_y.sum(), y, create_graph=True)[0]

        v_x  = torch.autograd.grad(v.sum(), x, create_graph=True)[0]
        v_y  = torch.autograd.grad(v.sum(), y, create_graph=True)[0]
        v_t  = torch.autograd.grad(v.sum(), t, create_graph=True)[0]
        v_xx = torch.autograd.grad(v_x.sum(), x, create_graph=True)[0]
        v_yy = torch.autograd.grad(v_y.sum(), y, create_graph=True)[0]

        us, vs = u.squeeze(), v.squeeze()
        r_u = u_t + us * u_x + vs * u_y - NU * (u_xx + u_yy)
        r_v = v_t + us * v_x + vs * v_y - NU * (v_xx + v_yy)
        return r_u, r_v


    def basis_orthogonality_loss(self):
        x_test = torch.linspace(-1, 1, 12, device=device)
        y_test = torch.linspace(-1, 1, 12, device=device)
        Xg, Yg = torch.meshgrid(x_test, y_test, indexing='xy')
        xy_test = torch.stack([Xg.flatten(), Yg.flatten()], dim=1)

        bvals = self.basis_functions(xy_test, active_n=self.active_basis)  # (144, n_basis)
        bvals = bvals.T  # (n_basis, 144)
        # normalise
        norms = bvals.norm(dim=1, keepdim=True).clamp(min=1e-8)
        bvals = bvals / norms
        gram = bvals @ bvals.T
        eye = torch.eye(self.n_basis, device=device)
        return torch.mean((gram - eye) ** 2) * 0.008


    def loss_fn(self, x_ic, y_ic, x_bc, y_bc, t_bc, x_r, y_r, t_r, iteration):
        # IC loss
        t_ic = torch.zeros_like(x_ic)
        uv_ic = self.forward(x_ic, y_ic, t_ic)
        u_true = -torch.sin(np.pi * x_ic) * torch.sin(np.pi * y_ic)
        v_true =  torch.sin(np.pi * x_ic) * torch.sin(np.pi * y_ic)
        loss_ic = torch.mean((uv_ic[:, 0] - u_true) ** 2) \
                + torch.mean((uv_ic[:, 1] - v_true) ** 2)

        # BC loss (4 boundaries, u=v=0)
        xl = torch.full_like(t_bc, -1.0)
        xr = torch.full_like(t_bc,  1.0)
        yb = torch.full_like(t_bc, -1.0)
        yt = torch.full_like(t_bc,  1.0)
        loss_bc = (torch.mean(self.forward(xl, y_bc, t_bc) ** 2)
                 + torch.mean(self.forward(xr, y_bc, t_bc) ** 2)
                 + torch.mean(self.forward(x_bc, yb, t_bc) ** 2)
                 + torch.mean(self.forward(x_bc, yt, t_bc) ** 2))

        # Physics residual loss
        r_u, r_v = self.compute_residual(x_r, y_r, t_r)
        loss_res = torch.mean(r_u ** 2) + torch.mean(r_v ** 2)

        # Weights
        w_ic = 1.0
        w_bc = 1.0

        # ramp in the physics weight, fit IC/BC first
        w_phys = 0.01 if iteration < 1000 else (0.1 if iteration < 3000 else 1.0)

        total = w_ic * loss_ic + w_bc * loss_bc + w_phys * loss_res

        # orthogonality loss, only between 5000 and 8000 iters
        if 5000 < iteration < 8000:
            total = total + self.basis_orthogonality_loss() * 0.1

        return total, loss_ic.item(), loss_bc.item(), loss_res.item()


def train_model(model, n_iter, output_folder):
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_iter)

    log_f = open(os.path.join(output_folder, 'training_log.txt'), 'w')
    losses = {'total': [], 'ic': [], 'bc': [], 'res': []}
    best_loss = float('inf')
    pbar = trange(n_iter)
    t0 = time.time()

    for it in pbar:
        # curriculum: activate 3 more basis functions every 450 iters
        if it > 0 and it % 450 == 0:
            new_n = min(model.active_basis + 3, model.max_basis)
            if new_n > model.active_basis:
                model.set_active_basis(new_n)

        model.invalidate_cache()   # new step -> new branch output

        # Sample collocation points
        x_ic = torch.rand(BATCH_IC, device=device) * 2 - 1
        y_ic = torch.rand(BATCH_IC, device=device) * 2 - 1

        x_bc = torch.rand(BATCH_BC, device=device) * 2 - 1
        y_bc = torch.rand(BATCH_BC, device=device) * 2 - 1
        t_bc = torch.rand(BATCH_BC, device=device)  # [0, 1]

        x_r = (torch.rand(BATCH_RES, device=device) * 2 - 1).requires_grad_(True)
        y_r = (torch.rand(BATCH_RES, device=device) * 2 - 1).requires_grad_(True)
        t_r = (torch.rand(BATCH_RES, device=device)).requires_grad_(True)  # [0, 1]

        # Forward + loss
        optimizer.zero_grad()
        loss, l_ic, l_bc, l_res = model.loss_fn(
            x_ic, y_ic, x_bc, y_bc, t_bc, x_r, y_r, t_r, it)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        # Logging
        if it % 100 == 0:
            elapsed = time.time() - t0
            ips = (it + 1) / elapsed if elapsed > 0 else 0
            losses['total'].append(loss.item())
            losses['ic'].append(l_ic)
            losses['bc'].append(l_bc)
            losses['res'].append(l_res)
            desc = (f"It:{it} Loss:{loss.item():.2e} IC:{l_ic:.2e} "
                    f"BC:{l_bc:.2e} Res:{l_res:.2e} it/s:{ips:.1f}")
            pbar.set_description(desc)
            log_f.write(desc + '\n')
            if loss.item() < best_loss:
                best_loss = loss.item()
                torch.save(model.state_dict(),
                           os.path.join(output_folder, 'best_model.pth'))

    elapsed = time.time() - t0
    print(f"\nAdam phase done in {elapsed:.1f}s ({elapsed/3600:.2f}h). Best loss: {best_loss:.2e}")
    log_f.write(f"Adam phase done. Best loss: {best_loss:.2e}\n")

    total_elapsed = time.time() - t0
    print(f"\nTraining done in {total_elapsed:.1f}s ({total_elapsed/3600:.2f}h). Best: {best_loss:.2e}")
    log_f.close()

    # Save final
    torch.save(model.state_dict(), os.path.join(output_folder, 'final_model.pth'))

    # Plot training history
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].semilogy(losses['total']); axes[0].set_title('Total Loss')
    axes[0].set_xlabel('Iteration (x100)'); axes[0].grid(True)
    axes[1].semilogy(losses['ic'], label='IC')
    axes[1].semilogy(losses['bc'], label='BC')
    axes[1].semilogy(losses['res'], label='Residual')
    axes[1].legend(); axes[1].set_title('Loss Components')
    axes[1].set_xlabel('Iteration (x100)'); axes[1].grid(True)
    # Sample basis function
    with torch.no_grad():
        xg = torch.linspace(-1, 1, 50, device=device)
        yg = torch.linspace(-1, 1, 50, device=device)
        Xg, Yg = torch.meshgrid(xg, yg, indexing='xy')
        xy = torch.stack([Xg.flatten(), Yg.flatten()], dim=1)
        bvals = model.basis_functions(xy).detach().cpu().numpy()
        bf0 = bvals[:, 0].reshape(50, 50)
    im = axes[2].imshow(bf0.T, extent=[-1,1,-1,1], origin='lower', cmap='RdBu')
    axes[2].set_title('Sample Basis Function (2D)')
    axes[2].set_xlabel('x'); axes[2].set_ylabel('y')
    plt.colorbar(im, ax=axes[2])
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, 'training.png'), dpi=150)
    plt.close()

    return losses



def predict_grid(model, x, y, t_val, batch_size=10000):
    """Predict (u,v) on a spatial grid at time t_val."""
    X, Y = torch.meshgrid(x, y, indexing='xy')
    xf = X.flatten()
    yf = Y.flatten()
    tf = torch.full_like(xf, t_val)
    preds = []
    with torch.no_grad():
        for i in range(0, len(xf), batch_size):
            uv = model.forward(xf[i:i+batch_size].clone(),
                               yf[i:i+batch_size].clone(),
                               tf[i:i+batch_size].clone())
            preds.append(uv.detach().cpu())
    preds = torch.cat(preds).numpy()
    nx, ny = len(x), len(y)
    return preds[:, 0].reshape(nx, ny), preds[:, 1].reshape(nx, ny)


def evaluate_model(model, output_folder):
    model.eval()
    model.float()
    model.invalidate_cache()

    nx, ny = 64, 64
    x = torch.linspace(-1, 1, nx, device=device)
    y = torch.linspace(-1, 1, ny, device=device)

    print("Generating evaluation figures ...")


    time_idxs = [0.0, 0.25, 0.5, 0.75, 1.0]
    fig = plt.figure(figsize=(20, 16))

    for idx, tv in enumerate(time_idxs):
        u_p, v_p = predict_grid(model, x, y, tv)
        # u
        ax = fig.add_subplot(4, 5, idx + 1)
        im = ax.imshow(u_p.T, extent=[-1,1,-1,1], origin='lower',
                        cmap='RdBu_r', vmin=-1, vmax=1)
        ax.set_title(f'u  t={tv:.2f}'); plt.colorbar(im, ax=ax)
        # v
        ax = fig.add_subplot(4, 5, idx + 6)
        im = ax.imshow(v_p.T, extent=[-1,1,-1,1], origin='lower',
                        cmap='RdBu_r', vmin=-1, vmax=1)
        ax.set_title(f'v  t={tv:.2f}'); plt.colorbar(im, ax=ax)
        # |V|
        vm = np.sqrt(u_p**2 + v_p**2)
        ax = fig.add_subplot(4, 5, idx + 11)
        im = ax.imshow(vm.T, extent=[-1,1,-1,1], origin='lower', cmap='viridis')
        ax.set_title(f'|V|  t={tv:.2f}'); plt.colorbar(im, ax=ax)

    # IC error
    u0, v0 = predict_grid(model, x, y, 0.0)
    Xnp, Ynp = np.meshgrid(x.cpu().numpy(), y.cpu().numpy(), indexing='xy')
    u0_true = -np.sin(np.pi * Xnp) * np.sin(np.pi * Ynp)
    v0_true =  np.sin(np.pi * Xnp) * np.sin(np.pi * Ynp)
    err_u = np.abs(u0 - u0_true)
    err_v = np.abs(v0 - v0_true)

    ax = fig.add_subplot(4, 5, 16)
    im = ax.imshow(err_u.T, extent=[-1,1,-1,1], origin='lower', cmap='hot')
    ax.set_title(f'IC err |u| max={err_u.max():.2e}'); plt.colorbar(im, ax=ax)

    ax = fig.add_subplot(4, 5, 17)
    im = ax.imshow(err_v.T, extent=[-1,1,-1,1], origin='lower', cmap='hot')
    ax.set_title(f'IC err |v| max={err_v.max():.2e}'); plt.colorbar(im, ax=ax)

    # Basis heatmap
    ax = fig.add_subplot(4, 5, 18)
    with torch.no_grad():
        bv = model.basis_functions(model.xy_sensors).detach().cpu().numpy()
    im = ax.imshow(bv.T, aspect='auto', cmap='RdBu')
    ax.set_title('Basis at Sensors'); plt.colorbar(im, ax=ax)

    # Cross-section u(x, y=0, t)
    ax = fig.add_subplot(4, 5, 19)
    x_np = x.cpu().numpy()
    for tv in [0.0, 0.25, 0.5, 0.75, 1.0]:
        xl = x.detach().clone()
        yl = torch.zeros_like(xl)
        tl = torch.full_like(xl, tv)
        with torch.no_grad():
            uv = model.forward(xl, yl, tl).detach().cpu().numpy()
        ax.plot(x_np, uv[:, 0], label=f't={tv:.2f}')
    ax.set_title('u(x, y=0, t)'); ax.legend(fontsize=7); ax.grid(True)

    # Boundary check
    ax = fig.add_subplot(4, 5, 20)
    t_chk = torch.linspace(0, 1, 50, device=device)
    t_chk_np = t_chk.cpu().numpy()
    with torch.no_grad():
        uv_bnd = model.forward(torch.full((50,), -1.0, device=device),
                                torch.zeros(50, device=device),
                                t_chk.clone()).detach().cpu().numpy()
    ax.plot(t_chk_np, uv_bnd[:, 0], 'b-', label='u at x=-1')
    ax.plot(t_chk_np, uv_bnd[:, 1], 'r--', label='v at x=-1')
    ax.axhline(0, color='k', ls=':', alpha=.5)
    ax.set_title('BC (x=-1,y=0)'); ax.legend(); ax.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, 'evaluation.png'), dpi=150)
    plt.close()
    print("  -> evaluation.png")


    fig = plt.figure(figsize=(16, 12))
    n3 = 50
    x3 = torch.linspace(-1, 1, n3, device=device)
    y3 = torch.linspace(-1, 1, n3, device=device)
    X3, Y3 = torch.meshgrid(x3, y3, indexing='xy')
    Xn, Yn = X3.cpu().numpy(), Y3.cpu().numpy()
    for idx, tv in enumerate([0.0, 0.25, 0.5, 1.0]):
        u_p, v_p = predict_grid(model, x3, y3, tv)
        ax = fig.add_subplot(2, 4, idx + 1, projection='3d')
        ax.plot_surface(Xn, Yn, u_p, cmap='RdBu_r', alpha=.8)
        ax.set_zlim(-1.5, 1.5); ax.set_title(f'u  t={tv:.2f}')
        ax = fig.add_subplot(2, 4, idx + 5, projection='3d')
        ax.plot_surface(Xn, Yn, v_p, cmap='RdBu_r', alpha=.8)
        ax.set_zlim(-1.5, 1.5); ax.set_title(f'v  t={tv:.2f}')
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, 'solution_3d.png'), dpi=150)
    plt.close()
    print("  -> solution_3d.png")


    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for idx, tv in enumerate([0.0, 0.33, 0.67, 1.0]):
        u_p, v_p = predict_grid(model, x, y, tv)
        im = axes[0, idx].imshow(u_p.T, extent=[-1,1,-1,1], origin='lower',
                                  cmap='RdBu_r', vmin=-1, vmax=1)
        axes[0, idx].set_title(f't={tv:.2f}')
        plt.colorbar(im, ax=axes[0, idx], fraction=.046)
        im = axes[1, idx].imshow(v_p.T, extent=[-1,1,-1,1], origin='lower',
                                  cmap='RdBu_r', vmin=-1, vmax=1)
        plt.colorbar(im, ax=axes[1, idx], fraction=.046)
    axes[0, 0].set_ylabel('u(x,y,t)', fontsize=13, fontweight='bold')
    axes[1, 0].set_ylabel('v(x,y,t)', fontsize=13, fontweight='bold')
    plt.suptitle('2D Burgers Equation - HBPP', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, 'paper_figure.png'), dpi=300)
    plt.savefig(os.path.join(output_folder, 'paper_figure.pdf'))
    plt.close()
    print("  -> paper_figure.png / .pdf")


    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    nv = 20
    xv = torch.linspace(-1, 1, nv, device=device)
    yv = torch.linspace(-1, 1, nv, device=device)
    Xv, Yv = torch.meshgrid(xv, yv, indexing='xy')
    xvf, yvf = Xv.flatten(), Yv.flatten()
    for idx, tv in enumerate([0.0, 0.33, 0.67, 1.0]):
        tvf = torch.full_like(xvf, tv)
        with torch.no_grad():
            uv = model.forward(xvf.clone(), yvf.clone(), tvf.clone()).detach().cpu().numpy()
        uu = uv[:, 0].reshape(nv, nv)
        vv = uv[:, 1].reshape(nv, nv)
        sp = np.sqrt(uu**2 + vv**2)
        axes[idx].quiver(Xv.cpu().numpy(), Yv.cpu().numpy(), uu, vv, sp, cmap='viridis')
        axes[idx].set_title(f't={tv:.2f}'); axes[idx].set_aspect('equal')
    plt.suptitle('Velocity Vector Field', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, 'vector_field.png'), dpi=150)
    plt.close()
    print("  -> vector_field.png")


    print("\nMetrics:")
    ic_mse_u = float(np.mean(err_u ** 2))
    ic_mse_v = float(np.mean(err_v ** 2))
    print(f"  IC  u MSE={ic_mse_u:.4e}  max={err_u.max():.4e}")
    print(f"  IC  v MSE={ic_mse_v:.4e}  max={err_v.max():.4e}")

    # BC MSE
    n_bc_test = 500
    t_bct = torch.linspace(0, 1, n_bc_test, device=device)
    xy_bct = torch.rand(n_bc_test, device=device) * 2 - 1
    bc_errs = []
    with torch.no_grad():
        for xb, yb in [(-1.0, None), (1.0, None), (None, -1.0), (None, 1.0)]:
            if xb is not None:
                uv = model.forward(torch.full((n_bc_test,), xb, device=device),
                                    xy_bct.clone(), t_bct.clone())
            else:
                uv = model.forward(xy_bct.clone(),
                                    torch.full((n_bc_test,), yb, device=device),
                                    t_bct.clone())
            bc_errs.append(float(torch.mean(uv.detach() ** 2).cpu()))
    bc_mse = np.mean(bc_errs)
    print(f"  BC  MSE={bc_mse:.4e}")

    # PDE residual
    model.invalidate_cache()
    n_rt = 2000
    xrt = (torch.rand(n_rt, device=device) * 2 - 1).requires_grad_(True)
    yrt = (torch.rand(n_rt, device=device) * 2 - 1).requires_grad_(True)
    trt = (torch.rand(n_rt, device=device) * 0.8 + 0.1).requires_grad_(True)
    with torch.enable_grad():
        ru, rv = model.compute_residual(xrt, yrt, trt)
        ru_np = ru.detach().cpu().numpy()
        rv_np = rv.detach().cpu().numpy()
    print(f"  PDE res_u  mean={np.mean(np.abs(ru_np)):.4e}  max={np.max(np.abs(ru_np)):.4e}")
    print(f"  PDE res_v  mean={np.mean(np.abs(rv_np)):.4e}  max={np.max(np.abs(rv_np)):.4e}")

    with open(os.path.join(output_folder, 'metrics.txt'), 'w') as f:
        f.write("2D Burgers - HBPP Results\n" + "=" * 60 + "\n")
        f.write(f"IC  u MSE: {ic_mse_u:.4e}, Max: {err_u.max():.4e}\n")
        f.write(f"IC  v MSE: {ic_mse_v:.4e}, Max: {err_v.max():.4e}\n")
        f.write(f"BC  MSE: {bc_mse:.4e}\n")
        f.write(f"PDE res_u  mean: {np.mean(np.abs(ru_np)):.4e}, max: {np.max(np.abs(ru_np)):.4e}\n")
        f.write(f"PDE res_v  mean: {np.mean(np.abs(rv_np)):.4e}, max: {np.max(np.abs(rv_np)):.4e}\n")
    print("  -> metrics.txt")



if __name__ == "__main__":
    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    output_folder = f"burgers_2d_{ts}"
    os.makedirs(output_folder, exist_ok=True)
    print(f"Output: {output_folder}/")

    # Sensors: 8x8 grid
    sx = np.linspace(-1, 1, M_SENSORS)
    sy = np.linspace(-1, 1, M_SENSORS)
    Sx, Sy = np.meshgrid(sx, sy, indexing='xy')
    xy_sensors = np.stack([Sx.flatten(), Sy.flatten()], axis=1).astype(NP_DTYPE)

    branch_layers = [N_BASIS * xy_sensors.shape[0], 128, 128, 128]
    trunk_layers  = [3, 64, 128, 128]

    model = HBPP2D(N_BASIS, branch_layers, trunk_layers, xy_sensors)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params:,}")


    train_model(model, N_ITER, output_folder)

    # Load best and evaluate
    model.load_state_dict(torch.load(os.path.join(output_folder, 'best_model.pth'),
                                      map_location=device, weights_only=True))
    evaluate_model(model, output_folder)
    print("Done.")
