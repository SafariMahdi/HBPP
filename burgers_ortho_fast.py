"""
HBPP Burgers, the orthogonality + curriculum run, faster version.
The basis nets here have variable depth so we can't stack them into one matmul,
but the rest of the speedups still apply: one batched forward for IC/BC/residual,
the key computed once per step, and torch.compile on GPU.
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
import time

torch.manual_seed(42)
np.random.seed(42)

if torch.cuda.is_available():
    device = torch.device('cuda')
    torch.set_default_dtype(torch.float32)
    DTYPE = torch.float32
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"Using CUDA device: {torch.cuda.get_device_name(0)}")
elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
    device = torch.device('mps')
    torch.set_default_dtype(torch.float32)
    DTYPE = torch.float32
    print("Using MPS")
else:
    device = torch.device('cpu')
    torch.set_default_dtype(torch.float32)
    DTYPE = torch.float32
    print("Using CPU")

print(f"Using device: {device}, PyTorch: {torch.__version__}")

class MLP(nn.Module):
    def __init__(self, layers, activation=nn.GELU()):
        super().__init__()
        self.layers = nn.ModuleList()
        self.activation = activation
        for i in range(len(layers) - 1):
            self.layers.append(nn.Linear(layers[i], layers[i+1]))
            nn.init.kaiming_normal_(self.layers[i].weight, nonlinearity='relu')
            nn.init.zeros_(self.layers[i].bias)
    def forward(self, x):
        for layer in self.layers[:-1]:
            x = self.activation(layer(x))
        return self.layers[-1](x)

class ModifiedMLP(nn.Module):
    def __init__(self, layers, activation=nn.GELU()):
        super().__init__()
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
        for layer in self.layers[:-1]:
            outputs = self.activation(layer(inputs))
            inputs = outputs * U + (1 - outputs) * V
        return self.layers[-1](inputs)

class SimpleFourierNet(nn.Module):
    """Fourier feature trunk with a trainable frequency matrix B."""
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
        return self.net(torch.cat([torch.cos(x_proj), torch.sin(x_proj)], dim=-1))

class TrainableBasisFunction(nn.Module):
    def __init__(self, hidden_dim_range=(16, 64), num_layers_range=(2, 6), basis_idx=0, n_total_basis=50):
        super().__init__()
        torch.manual_seed(basis_idx * 1000 + 42)
        self.num_layers = torch.randint(num_layers_range[0], num_layers_range[1] + 1, (1,)).item()
        self.layers = nn.ModuleList()
        def sincos_activation(x):
            return 0.7 * torch.sin(x) + 0.3 * torch.cos(x * 2)
        dims = [1]
        for i in range(self.num_layers - 1):
            hidden_dim = 32
            self.layer_norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(self.num_layers - 2)])
            dims.append(hidden_dim)
        dims.append(2)
        for i in range(self.num_layers):
            self.layers.append(nn.Linear(dims[i], dims[i+1]))
        freq_min, freq_max = 0.5, 4.0
        self.base_freq = freq_min + (basis_idx / n_total_basis) * (freq_max - freq_min)
        self.phase = torch.rand(1).item() * 2 * np.pi
        with torch.no_grad():
            if len(self.layers) > 0:
                nn.init.normal_(self.layers[0].weight, 0, self.base_freq)
                nn.init.uniform_(self.layers[0].bias, -np.pi, np.pi)
            for i in range(1, self.num_layers - 1):
                nn.init.xavier_uniform_(self.layers[i].weight, gain=0.5)
                nn.init.zeros_(self.layers[i].bias)
            if self.num_layers > 0:
                nn.init.uniform_(self.layers[-1].weight, -0.1, 0.1)
                nn.init.zeros_(self.layers[-1].bias)
        self.activation = torch.nn.Tanh()
        self.output_activation = sincos_activation

    def forward(self, t):
        x = t
        for i in range(self.num_layers - 1):
            identity = x
            x = self.layers[i](x)
            x = self.activation(x)
            if identity.shape == x.shape:
                x = x + identity
        x = self.layers[-1](x)
        amplitude = torch.sigmoid(x[..., 0:1]) * 2
        phase_mod = torch.tanh(x[..., 1:2]) * 0.5
        return amplitude * torch.sin(self.base_freq * t + self.phase + phase_mod)


class HBPP(nn.Module):
    def __init__(self, n_basis, branch_layers, trunk_layers, x_sensors):
        super().__init__()
        self.basis_functions = nn.ModuleList([
            TrainableBasisFunction(hidden_dim_range=(128, 256), num_layers_range=(8, 10),
                                   basis_idx=i, n_total_basis=n_basis)
            for i in range(n_basis)
        ])
        self.register_buffer('x_sensors', torch.tensor(x_sensors, dtype=DTYPE))
        self.n_basis = n_basis
        self.basis_dropout = nn.Dropout(p=0.2)
        self.active_basis = 15
        self.max_basis = n_basis
        self.m = len(x_sensors)
        self.hidden_dim = branch_layers[-1]
        branch_layers_full = [n_basis * self.m] + branch_layers[1:]
        self.branch_net = ModifiedMLP(branch_layers_full)
        self.trunk_net = SimpleFourierNet(2, trunk_layers[1], self.hidden_dim, len(trunk_layers) - 1)
        self.scaling_net = MLP([2 * self.hidden_dim, 64, 2])
        self.trans_net = MLP([self.hidden_dim + self.n_basis, 64, self.hidden_dim])
        self.out_proj = nn.Linear(self.hidden_dim, 1)
        self.bias = nn.Parameter(torch.zeros(1))
        self.to(device)

    def set_active_basis(self, n_active):
        self.active_basis = min(n_active, self.max_basis)

    def get_basis_at_sensors(self):
        x_sensors_input = self.x_sensors.unsqueeze(1)
        basis_vals = []
        for i in range(self.active_basis):
            basis_vals.append(self.basis_functions[i](x_sensors_input).squeeze())
        for _ in range(self.active_basis, self.n_basis):
            basis_vals.append(torch.zeros(self.m, device=self.x_sensors.device))
        basis_tensor = torch.stack(basis_vals)
        if self.training and self.active_basis > 0:
            mask = (torch.rand(self.active_basis, 1, device=basis_tensor.device) > 0.2).float()
            basis_tensor[:self.active_basis, :] *= mask
        return basis_tensor.flatten()

    def _eval_basis_at_points(self, x):
        if x.dim() == 1: x = x.unsqueeze(1)
        basis_at_x = []
        for i in range(self.active_basis):
            basis_at_x.append(self.basis_functions[i](x).squeeze(-1))
        for _ in range(self.active_basis, self.n_basis):
            basis_at_x.append(torch.zeros(x.shape[0], device=x.device))
        return torch.stack(basis_at_x, dim=1)

    def compute_key(self):
        return self.branch_net(self.get_basis_at_sensors().unsqueeze(0))

    def forward_with_key(self, x, t, key):
        batch_size = x.shape[0]
        B = key.expand(batch_size, -1)
        coords = torch.stack([x, t], dim=1)
        T = self.trunk_net(coords)
        query, key_v = T.unsqueeze(1), B.unsqueeze(1)
        concat_features = torch.cat([B, T], dim=-1)
        scaling_output = self.scaling_net(concat_features)
        mean = torch.tanh(scaling_output[:, 0:1]) * 0.1
        var = torch.sigmoid(scaling_output[:, 1:2]) * 0.8 + 0.6
        coords_scaled = torch.stack([
            (coords[:, 0] - mean.squeeze()) / var.squeeze(),
            (coords[:, 1] - mean.squeeze()) / var.squeeze()
        ], dim=1)
        basis_at_x = self._eval_basis_at_points(coords_scaled[:, 0].unsqueeze(1))
        value = self.trans_net(torch.cat([T, basis_at_x], dim=1)).unsqueeze(1)
        sf = math.sqrt(self.hidden_dim)
        attn = torch.softmax(torch.matmul(query, key_v.transpose(-2,-1)) / sf, dim=-1)
        context = torch.matmul(attn, value)
        return self.out_proj(context.squeeze(1)) + self.bias

    def forward(self, x, t):
        if not x.requires_grad: x = x.requires_grad_(True)
        if not t.requires_grad: t = t.requires_grad_(True)
        return self.forward_with_key(x, t, self.compute_key())

    def compute_residual(self, x, t):
        u = self.forward(x, t)
        ux = torch.autograd.grad(u.sum(), x, create_graph=True)[0]
        ut = torch.autograd.grad(u.sum(), t, create_graph=True)[0]
        uxx = torch.autograd.grad(ux.sum(), x, create_graph=True)[0]
        return ut + u.squeeze() * ux - (0.01/np.pi) * uxx

    def basis_orthogonality_loss(self):
        x_test = torch.linspace(-1, 1, 100, device=device).unsqueeze(1)
        basis_vals = []
        for bf in self.basis_functions:
            v = bf(x_test).squeeze()
            basis_vals.append(v / (torch.norm(v) + 1e-8))
        bm = torch.stack(basis_vals)
        gram = bm @ bm.T
        return torch.mean((gram - torch.eye(self.n_basis, device=device))**2) * 0.008


def compute_loss(model, x_ic, t_bc, x_r, t_r, iteration, batch_size):
    nu = 0.01 / np.pi
    key = model.compute_key()
    n_ic, n_bc = x_ic.shape[0], t_bc.shape[0]
    t_ic = torch.zeros_like(x_ic)
    x_bl = torch.full_like(t_bc, -1.0)
    x_br = torch.full_like(t_bc, 1.0)
    all_x = torch.cat([x_ic, x_bl, x_br, x_r]).requires_grad_(True)
    all_t = torch.cat([t_ic, t_bc, t_bc, t_r]).requires_grad_(True)
    all_u = model.forward_with_key(all_x, all_t, key)
    u_ic = all_u[:n_ic]; u_bl = all_u[n_ic:n_ic+n_bc]
    u_br = all_u[n_ic+n_bc:n_ic+2*n_bc]; u_r = all_u[n_ic+2*n_bc:]
    loss_ic = torch.mean((u_ic - (-torch.sin(np.pi*all_x[:n_ic])).unsqueeze(1))**2)
    loss_bc = torch.mean(u_bl**2) + torch.mean(u_br**2)
    grads = torch.autograd.grad(u_r.sum(), [all_x, all_t], create_graph=True)
    off = n_ic + 2*n_bc
    u_x, u_t = grads[0][off:], grads[1][off:]
    u_xx = torch.autograd.grad(u_x.sum(), all_x, create_graph=True)[0][off:]
    loss_res = torch.mean((u_t + u_r.squeeze()*u_x - nu*u_xx)**2)
    w = 0.01 if iteration < 1000 else (0.1 if iteration < 3000 else 1.0)
    total = loss_ic + loss_bc + w * loss_res
    if iteration > 5000 and iteration < 8000:
        total = total + model.basis_orthogonality_loss() * 0.1
    return total, loss_ic.item(), loss_bc.item(), loss_res.item()


def train_model(model, compiled_model, n_iter, batch_size, lr, output_folder):
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_iter)
    log_file = open(os.path.join(output_folder, 'training_log.txt'), 'w')
    losses = {'total': [], 'ic': [], 'bc': [], 'res': []}
    pbar = trange(n_iter)
    best_loss = float('inf')
    start_time = time.time()
    for it in pbar:
        if it > 0 and it % 450 == 0:
            new_n = min(model.active_basis + 3, model.max_basis)
            if new_n > model.active_basis:
                model.set_active_basis(new_n)
                print(f"\nIteration {it}: Active basis -> {model.active_basis}")
        x_ic = torch.rand(batch_size, device=device)*2-1
        t_bc = torch.rand(batch_size, device=device)
        x_r = torch.rand(batch_size, device=device)*2-1
        t_r = torch.rand(batch_size, device=device)
        optimizer.zero_grad(set_to_none=True)
        loss, l_ic, l_bc, l_res = compute_loss(compiled_model, x_ic, t_bc, x_r, t_r, it, batch_size)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step(); scheduler.step()
        if it % 100 == 0:
            elapsed = time.time() - start_time
            its = (it+1)/elapsed
            losses['total'].append(loss.item())
            losses['ic'].append(l_ic); losses['bc'].append(l_bc); losses['res'].append(l_res)
            s = f"It: {it}, Loss: {loss.item():.2e}, IC: {l_ic:.2e}, BC: {l_bc:.2e}, Res: {l_res:.2e}, It/s: {its:.1f}"
            pbar.set_description(s); log_file.write(s+'\n'); log_file.flush()
            if loss.item() < best_loss:
                best_loss = loss.item()
                torch.save(model.state_dict(), os.path.join(output_folder, 'best_model.pth'))
    log_file.close()
    elapsed = time.time() - start_time
    plt.figure(figsize=(15,5))
    plt.subplot(1,3,1); plt.semilogy(losses['total']); plt.title('Total Loss'); plt.grid(True)
    plt.subplot(1,3,2)
    plt.semilogy(losses['ic'],label='IC'); plt.semilogy(losses['bc'],label='BC'); plt.semilogy(losses['res'],label='Res')
    plt.legend(); plt.title('Components'); plt.grid(True)
    plt.subplot(1,3,3)
    xp = torch.linspace(-1,1,200,device=device).unsqueeze(1)
    with torch.no_grad():
        for i, bf in enumerate(model.basis_functions):
            if i < 10: plt.plot(xp.cpu(), bf(xp).cpu(), alpha=0.7, label=f'B{i}')
    plt.title('Basis'); plt.legend(); plt.grid(True)
    plt.tight_layout(); plt.savefig(os.path.join(output_folder, 'training.png')); plt.close()
    print(f"\nTraining completed in {elapsed:.1f}s ({(it+1)/elapsed:.1f} it/s)")
    print(f"Best loss: {best_loss:.2e}")
    return losses, elapsed


def evaluate_model(model, output_folder):
    model.load_state_dict(torch.load(os.path.join(output_folder, 'best_model.pth'),
                                     map_location=device, weights_only=True))
    model.eval()
    model.set_active_basis(model.max_basis)
    nx, nt = 256, 101
    x = torch.linspace(-1,1,nx,device=device); t = torch.linspace(0,1,nt,device=device)
    X, Tg = torch.meshgrid(x, t, indexing='xy')
    print("Predicting solution...")
    with torch.no_grad():
        xf, tf = X.flatten(), Tg.flatten()
        up = []
        for i in range(0, len(xf), 10000):
            up.append(model.forward(xf[i:i+10000], tf[i:i+10000]).cpu())
        up = torch.cat(up).reshape(X.shape).numpy()
    fig, axes = plt.subplots(2,3,figsize=(15,10))
    with torch.no_grad():
        xs = model.x_sensors.unsqueeze(1)
        bv = np.stack([bf(xs).squeeze().cpu().numpy() for bf in model.basis_functions])
    im = axes[0,0].imshow(bv, aspect='auto', cmap='RdBu'); axes[0,0].set_title('Basis at Sensors'); plt.colorbar(im, ax=axes[0,0])
    im = axes[0,1].imshow(up, extent=[-1,1,0,1], origin='lower', aspect='auto', cmap='RdBu_r', vmin=-1, vmax=1)
    axes[0,1].set_title('Predicted'); plt.colorbar(im, ax=axes[0,1])
    axes[0,2].plot(x.cpu(), up[0,:], 'b-', lw=2, label='Pred')
    axes[0,2].plot(x.cpu(), -np.sin(np.pi*x.cpu()), 'r--', lw=2, label='True'); axes[0,2].legend(); axes[0,2].grid(True)
    for ti in [0,25,50,75,100]: axes[1,0].plot(x.cpu(), up[ti,:], label=f't={t[ti]:.2f}')
    axes[1,0].legend(); axes[1,0].grid(True)
    axes[1,1].plot(t.cpu(),up[:,0],label='x=-1'); axes[1,1].plot(t.cpu(),up[:,-1],label='x=1'); axes[1,1].legend(); axes[1,1].grid(True)
    axes[1,2].plot(t.cpu(), np.sqrt(np.mean(up**2,axis=1))); axes[1,2].grid(True)
    plt.tight_layout(); plt.savefig(os.path.join(output_folder, 'evaluation.png')); plt.close()
    print("\nChecking residual...")
    with torch.enable_grad():
        xt = (torch.rand(1000,device=device)*2-1).requires_grad_(True)
        tt = (torch.rand(1000,device=device)*0.8+0.1).requires_grad_(True)
        rn = model.compute_residual(xt, tt).detach().cpu().numpy()
        print(f"  Mean: {np.mean(rn):.2e}, Std: {np.std(rn):.2e}, Max: {np.max(np.abs(rn)):.2e}")


if __name__ == "__main__":
    timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    output_folder = f"burgers_basis_{timestamp}"
    os.makedirs(output_folder, exist_ok=True)
    print(f"Output folder: {output_folder}")
    n_basis, m = 50, 50
    branch_layers = [n_basis*m, 128, 128, 128]
    trunk_layers = [2, 64, 128, 128]
    x_sensors = np.linspace(-1, 1, m)
    model = HBPP(n_basis, branch_layers, trunk_layers, x_sensors)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    compiled_model = model
    if hasattr(torch, 'compile') and device.type == 'cuda':
        print("Applying torch.compile()...")
        compiled_model = torch.compile(model, mode='reduce-overhead')
    print("\nTraining...")
    train_model(model, compiled_model, n_iter=10001, batch_size=4096, lr=1e-3, output_folder=output_folder)
    print("\nEvaluating...")
    evaluate_model(model, output_folder)
    print(f"\nDone! Results in {output_folder}/")
