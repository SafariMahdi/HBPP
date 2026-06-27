"""
HBPP operator extension on the 1D viscous Burgers equation with varying
initial conditions. The branch reads the initial condition at the sensor
points, so the network maps a new u0 to its solution. Reference solutions
come from a Lax-Friedrichs solver run on a fine grid and downsampled to the
training grid (solving directly on the coarse grid over-diffuses the shock).
We train with plain MSE and compare against a DeepONet baseline.

PDE:   u_t + u*u_x = nu * u_xx,  (x,t) in [-1,1] x [0,1]
BC:    u(-1,t) = u(1,t) = 0
IC:    u(x,0) = u0(x) from a GRF with length_scale 0.3,  nu = 0.01/pi
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import math, os, datetime, time
from tqdm import trange
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

torch.manual_seed(42)
np.random.seed(42)

if torch.cuda.is_available():
    device = torch.device('cuda')
    DTYPE = torch.float32
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision('high')
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"CUDA: {torch.cuda.get_device_name(0)} | TF32 on")
else:
    device = torch.device('cpu')
    DTYPE = torch.float32
    print("Using CPU")


# data generation


def generate_grf_ics(n_samples, x, length_scale=0.3, seed=42):
    """GRF initial conditions with Dirichlet BCs u(+/-1)=0."""
    rng = np.random.RandomState(seed)
    n = len(x)
    diff = x[:, None] - x[None, :]
    C = np.exp(-0.5 * diff**2 / length_scale**2) + 1e-8 * np.eye(n)
    L = np.linalg.cholesky(C)
    samples = (L @ rng.randn(n, n_samples)).T
    # Smooth window -> exact zero at boundaries
    window = np.sin(np.pi * (x + 1) / 2)
    samples *= window[None, :]
    # Normalise each to max-abs = 1
    for i in range(n_samples):
        mx = np.max(np.abs(samples[i]))
        if mx > 1e-8:
            samples[i] /= mx
    return samples.astype(np.float64)


def solve_burgers_lf(u0, x, t_eval, nu):
    """Local Lax-Friedrichs solver. Stable, non-oscillatory."""
    dx = x[1] - x[0]; n = len(x); nt = len(t_eval)
    result = np.zeros((nt, n))
    result[0] = u0.copy()
    u = u0.astype(np.float64).copy()
    tc = t_eval[0]; ti = 1
    while ti < nt:
        while tc < t_eval[ti] - 1e-14:
            umax = np.max(np.abs(u)) + 1e-8
            dt = min(0.4 * dx / umax, 0.4 * dx**2 / (2*nu),
                     t_eval[ti] - tc, 2e-3)
            f = 0.5 * u**2
            a = np.maximum(np.abs(u[:-1]), np.abs(u[1:]))
            F = 0.5*(f[:-1] + f[1:]) - 0.5*a*(u[1:] - u[:-1])
            rhs = np.zeros(n)
            rhs[1:-1] = -(F[1:] - F[:-1]) / dx \
                         + nu * (u[2:] - 2*u[1:-1] + u[:-2]) / dx**2
            u += dt * rhs; u[0] = 0; u[-1] = 0
            tc += dt
        result[ti] = u.copy(); ti += 1
    return result


def generate_dataset(n_train, n_test, nx=256, nt=101,
                     length_scale=0.3, nu=0.01/np.pi, nx_solve=1024):
    """
    Solve at high resolution (nx_solve), downsample to nx for training.
    This reduces Lax-Friedrichs numerical diffusion.
    """
    x_fine = np.linspace(-1, 1, nx_solve)
    x_coarse = np.linspace(-1, 1, nx)
    t = np.linspace(0, 1, nt)
    n_total = n_train + n_test

    print(f"Generating {n_total} GRF initial conditions...")
    ics_fine = generate_grf_ics(n_total, x_fine, length_scale, seed=42)

    # Downsample ICs to coarse grid
    from scipy.interpolate import interp1d
    ics_coarse = np.zeros((n_total, nx), dtype=np.float32)
    for i in range(n_total):
        ics_coarse[i] = interp1d(x_fine, ics_fine[i], kind='cubic')(x_coarse)

    all_solutions = np.zeros((n_total, nt, nx), dtype=np.float32)
    print(f"Solving on nx={nx_solve} grid, downsampling to {nx}...")
    t0 = time.time()
    for i in range(n_total):
        if (i+1) % 200 == 0 or i == 0:
            elapsed = time.time() - t0
            rate = (i+1) / max(elapsed, 1)
            eta = (n_total - i - 1) / max(rate, 0.01)
            print(f"  [{i+1}/{n_total}] ({elapsed:.0f}s elapsed, ~{eta:.0f}s remaining)")
        sol_fine = solve_burgers_lf(ics_fine[i], x_fine, t, nu)
        # Downsample each time step
        for j in range(nt):
            all_solutions[i, j] = interp1d(
                x_fine, sol_fine[j], kind='cubic')(x_coarse).astype(np.float32)

    elapsed = time.time() - t0
    print(f"  Done in {elapsed:.1f}s")

    # Validate
    sol_train = all_solutions[:n_train]
    print(f"  Train data: std={np.std(sol_train):.4f}, "
          f"max={np.max(np.abs(sol_train)):.4f}, "
          f"nan={np.isnan(sol_train).sum()}, inf={np.isinf(sol_train).sum()}")

    return (
        {'u0': ics_coarse[:n_train], 'solutions': sol_train,
         'x': x_coarse.astype(np.float32), 't': t.astype(np.float32)},
        {'u0': ics_coarse[n_train:], 'solutions': all_solutions[n_train:],
         'x': x_coarse.astype(np.float32), 't': t.astype(np.float32)},
    )


# building blocks

class ModifiedMLP(nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.act = nn.Tanh()
        self.U1 = nn.Linear(layers[0], layers[1])
        self.U2 = nn.Linear(layers[0], layers[1])
        self.layers = nn.ModuleList(
            [nn.Linear(layers[i], layers[i+1]) for i in range(len(layers)-1)])
        for p in [self.U1, self.U2] + list(self.layers):
            nn.init.xavier_normal_(p.weight, gain=5./3.)
            nn.init.zeros_(p.bias)

    def forward(self, x):
        U = self.act(self.U1(x))
        V = self.act(self.U2(x))
        h = x
        for layer in self.layers[:-1]:
            o = self.act(layer(h))
            h = o * U + (1 - o) * V
        return self.layers[-1](h)


class MLP(nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.lins = nn.ModuleList()
        for i in range(len(layers)-1):
            lin = nn.Linear(layers[i], layers[i+1])
            nn.init.xavier_normal_(lin.weight, gain=5./3.)
            nn.init.zeros_(lin.bias)
            self.lins.append(lin)

    def forward(self, x):
        for lin in self.lins[:-1]:
            x = torch.tanh(lin(x))
        return self.lins[-1](x)


class FourierFeatureNet(nn.Module):
    """Trunk with random Fourier features to fight spectral bias."""
    def __init__(self, input_dim, hidden_dim, output_dim, n_layers, sigma=5.0):
        super().__init__()
        self.register_buffer('B', torch.randn(input_dim, hidden_dim) * sigma)
        layers = [nn.Linear(2*hidden_dim, hidden_dim), nn.GELU()]
        for _ in range(n_layers - 2):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.GELU()]
        layers.append(nn.Linear(hidden_dim, output_dim))
        self.net = nn.Sequential(*layers)
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        xp = x @ self.B
        return self.net(torch.cat([torch.cos(xp), torch.sin(xp)], -1))


class VectorizedBasis(nn.Module):
    """Learnable basis functions, all evaluated together with batched matmul."""
    def __init__(self, n_basis, input_dim=1, hidden=32):
        super().__init__()
        self.n_basis = n_basis
        self.w1 = nn.Parameter(torch.randn(n_basis, hidden, input_dim) * 0.5)
        self.b1 = nn.Parameter(torch.zeros(n_basis, hidden))
        self.w2 = nn.Parameter(torch.randn(n_basis, hidden, hidden) * 0.3)
        self.b2 = nn.Parameter(torch.zeros(n_basis, hidden))
        self.w3 = nn.Parameter(torch.randn(n_basis, 1, hidden) * 0.1)
        self.b3 = nn.Parameter(torch.zeros(n_basis, 1))
        with torch.no_grad():
            for i in range(n_basis):
                freq = 0.5 + 3.5 * i / max(n_basis-1, 1)
                self.w1.data[i] *= freq
                self.b1.data[i].uniform_(-np.pi, np.pi)

    def forward(self, x):
        h = x.unsqueeze(0).expand(self.n_basis, -1, -1)
        h = torch.tanh(torch.bmm(h, self.w1.transpose(1,2)) + self.b1.unsqueeze(1))
        h = torch.tanh(torch.bmm(h, self.w2.transpose(1,2)) + self.b2.unsqueeze(1))
        h = torch.bmm(h, self.w3.transpose(1,2)) + self.b3.unsqueeze(1)
        return h.squeeze(-1).transpose(0, 1)


# operator network

class HBPPOperator(nn.Module):
    """
    HBPP set up as an operator. The branch reads the initial condition at the
    sensors and produces the key K, and K is also fed into the value net so the
    output is conditioned on the input function.
    """
    def __init__(self, n_sensors, hidden_dim=128, n_basis=24):
        super().__init__()

        self.d = hidden_dim

        self.branch_net = ModifiedMLP(
            [n_sensors, hidden_dim, hidden_dim, hidden_dim])

        self.trunk_net = FourierFeatureNet(
            2, 64, hidden_dim, n_layers=3, sigma=5.0)

        self.scaling_net = MLP([2*hidden_dim, 64, 64, 2])

        self.basis = VectorizedBasis(n_basis, input_dim=1, hidden=32)

        # V = trans([Q, phi(y'), K]) - K for function conditioning
        self.trans_net = MLP(
            [hidden_dim + n_basis + hidden_dim, hidden_dim, hidden_dim])

        self.out_proj = nn.Linear(hidden_dim, 1)


        nn.init.xavier_normal_(self.out_proj.weight, gain=0.1)
        nn.init.zeros_(self.out_proj.bias)

        self.bias = nn.Parameter(torch.zeros(1))

    def forward_batch(self, u_sensors, coords):
        K = self.branch_net(u_sensors)
        Q = self.trunk_net(coords)
        sc = self.scaling_net(torch.cat([K, Q], -1))
        mu = torch.tanh(sc[:, 0:1]) * 0.1
        sig = torch.sigmoid(sc[:, 1:2]) * 0.8 + 0.6
        basis_vals = self.basis((coords[:, 0:1] - mu) / sig)
        V = self.trans_net(torch.cat([Q, basis_vals, K], -1))
        alpha = torch.sigmoid(
            torch.sum(Q * K, -1, keepdim=True) / math.sqrt(self.d))
        return self.out_proj(alpha * V) + self.bias

    @torch.no_grad()
    def forward_grid(self, u_s, x_t, t_t):
        if u_s.dim() == 1: u_s = u_s.unsqueeze(0)
        nx, nt = x_t.shape[0], t_t.shape[0]
        xx = x_t.unsqueeze(0).expand(nt,-1).reshape(-1)
        tt = t_t.unsqueeze(1).expand(-1,nx).reshape(-1)
        coords = torch.stack([xx, tt], -1)
        u_exp = u_s.expand(nt*nx, -1)
        preds = [self.forward_batch(u_exp[i:i+32768], coords[i:i+32768])
                 for i in range(0, coords.shape[0], 32768)]
        return torch.cat(preds, 0).reshape(nt, nx)


# deeponet baseline

class VanillaDeepONet(nn.Module):
    def __init__(self, n_sensors, hidden_dim=128, p=128):
        super().__init__()
        self.branch = ModifiedMLP([n_sensors, hidden_dim, hidden_dim, p])
        self.trunk = FourierFeatureNet(2, 64, p, n_layers=3, sigma=5.0)
        self.bias = nn.Parameter(torch.zeros(1))

    def forward_batch(self, u_sensors, coords):
        return torch.sum(self.branch(u_sensors) * self.trunk(coords),
                         -1, keepdim=True) + self.bias

    @torch.no_grad()
    def forward_grid(self, u_s, x_t, t_t):
        if u_s.dim() == 1: u_s = u_s.unsqueeze(0)
        nx, nt = x_t.shape[0], t_t.shape[0]
        xx = x_t.unsqueeze(0).expand(nt,-1).reshape(-1)
        tt = t_t.unsqueeze(1).expand(-1,nx).reshape(-1)
        coords = torch.stack([xx, tt], -1)
        u_exp = u_s.expand(nt*nx, -1)
        preds = [self.forward_batch(u_exp[i:i+32768], coords[i:i+32768])
                 for i in range(0, coords.shape[0], 32768)]
        return torch.cat(preds, 0).reshape(nt, nx)


# training

def train_operator(model, train_data, n_sensors, n_iter=50000,
                   batch_size=16384, lr=5e-4,
                   output_folder='results', tag='model'):
    """Data-driven training with plain MSE, cosine schedule with warmup, and
    extra sampling on the IC/BC points."""
    x_np, t_np = train_data['x'], train_data['t']
    nx, nt = len(x_np), len(t_np)
    n_train = train_data['u0'].shape[0]
    sensor_idx = np.linspace(0, nx-1, n_sensors, dtype=int)

    # Pre-load everything to GPU
    sol_all = torch.tensor(train_data['solutions'], dtype=DTYPE, device=device)
    u0_sensors = torch.tensor(
        train_data['u0'][:, sensor_idx], dtype=DTYPE, device=device)
    x_t = torch.tensor(x_np, dtype=DTYPE, device=device)
    t_t = torch.tensor(t_np, dtype=DTYPE, device=device)

    # Compute output statistics for monitoring
    sol_std = torch.std(sol_all).item()
    print(f"  [{tag}] Data std: {sol_std:.4f}, "
          f"GPU mem: {torch.cuda.memory_allocated()/1e9:.2f} GB" if torch.cuda.is_available() else "")

    optimizer = optim.Adam(model.parameters(), lr=lr)
    warmup = 500
    def lr_fn(step):
        if step < warmup:
            return step / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / (n_iter - warmup)))
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_fn)

    # Sampling sizes - ramp IC/BC emphasis in second half
    # Phase 1 (first 60%): 15% IC, 10% BC, 75% interior
    # Phase 2 (last 40%):  25% IC, 10% BC, 65% interior (fine-tune IC fit)
    frac_ic_1, frac_bc = 0.15, 0.10
    frac_ic_2 = 0.25

    losses = {'total': []}
    best_loss = float('inf')
    start = time.time()

    pbar = trange(n_iter, desc=f"[{tag}]")
    for it in pbar:
        # Adaptive IC fraction: ramp up in second half
        frac_ic = frac_ic_1 if it < int(0.6 * n_iter) else frac_ic_2
        n_bc = int(batch_size * frac_bc)
        n_ic = int(batch_size * frac_ic)
        n_interior = batch_size - n_ic - n_bc

        # Interior points
        fi = torch.randint(0, n_train, (n_interior,), device=device)
        xi = torch.randint(0, nx, (n_interior,), device=device)
        ti = torch.randint(0, nt, (n_interior,), device=device)
        u_int = u0_sensors[fi]
        c_int = torch.stack([x_t[xi], t_t[ti]], -1)
        s_int = sol_all[fi, ti, xi].unsqueeze(-1)

        # IC points at t=0 - anchors model to initial conditions
        fi_ic = torch.randint(0, n_train, (n_ic,), device=device)
        xi_ic = torch.randint(0, nx, (n_ic,), device=device)
        u_ic = u0_sensors[fi_ic]
        c_ic = torch.stack([x_t[xi_ic], torch.zeros(n_ic, device=device)], -1)
        s_ic = sol_all[fi_ic, 0, xi_ic].unsqueeze(-1)

        # BC points at x=+/-1 - enforces zero boundaries
        fi_bc = torch.randint(0, n_train, (n_bc,), device=device)
        ti_bc = torch.randint(0, nt, (n_bc,), device=device)
        # Half at x=-1, half at x=+1
        x_bc = torch.where(
            torch.rand(n_bc, device=device) < 0.5,
            torch.full((n_bc,), -1.0, device=device),
            torch.full((n_bc,), 1.0, device=device))
        u_bc = u0_sensors[fi_bc]
        c_bc = torch.stack([x_bc, t_t[ti_bc]], -1)
        s_bc = torch.zeros(n_bc, 1, device=device)

        # Concatenate all
        u_batch = torch.cat([u_int, u_ic, u_bc], 0)
        coords = torch.cat([c_int, c_ic, c_bc], 0)
        s_true = torch.cat([s_int, s_ic, s_bc], 0)

        # Forward + weighted MSE
        # IC and BC points get higher weight to ensure sharp boundary fit
        optimizer.zero_grad(set_to_none=True)
        pred = model.forward_batch(u_batch, coords)
        sq_err = (pred - s_true)**2
        # Weight vector: interior=1, IC=3, BC=2
        w = torch.ones(sq_err.shape[0], 1, device=device)
        w[n_interior:n_interior+n_ic] = 3.0
        w[n_interior+n_ic:] = 2.0
        loss = torch.mean(w * sq_err)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        # Log
        if it % 500 == 0:
            lv = loss.item()
            losses['total'].append(lv)
            elapsed = time.time() - start
            its_per_s = (it + 1) / elapsed
            pbar.set_description(
                f"[{tag}] MSE={lv:.2e} lr={scheduler.get_last_lr()[0]:.1e} "
                f"{its_per_s:.0f}it/s")
            if lv < best_loss and not (math.isnan(lv) or math.isinf(lv)):
                best_loss = lv
                torch.save(model.state_dict(),
                           os.path.join(output_folder, f'{tag}_best.pth'))

    elapsed = time.time() - start
    print(f"  [{tag}] Done: {elapsed:.0f}s, best MSE={best_loss:.2e}, "
          f"speed={n_iter/elapsed:.0f} it/s")
    return losses


# evaluation

def evaluate_operator(model, data, n_sensors, tag='model'):
    x_np, t_np = data['x'], data['t']
    nx = len(x_np)
    n_eval = data['u0'].shape[0]
    sensor_idx = np.linspace(0, nx-1, n_sensors, dtype=int)
    x_t = torch.tensor(x_np, dtype=DTYPE, device=device)
    t_t = torch.tensor(t_np, dtype=DTYPE, device=device)

    model.eval()
    errors, preds = [], []
    for i in range(n_eval):
        u_s = torch.tensor(data['u0'][i, sensor_idx], dtype=DTYPE, device=device)
        pred = model.forward_grid(u_s, x_t, t_t).cpu().numpy()
        true = data['solutions'][i]
        err = np.sqrt(np.mean((pred - true)**2)) / (np.sqrt(np.mean(true**2)) + 1e-10)
        errors.append(err)
        preds.append(pred)
    model.train()

    errors = np.array(errors)
    m = {'mean_rel_l2': errors.mean(), 'median_rel_l2': np.median(errors),
         'max_rel_l2': errors.max(), 'all_errors': errors, 'pred_grids': preds}
    print(f"  [{tag}] mean={m['mean_rel_l2']:.4e}  "
          f"median={m['median_rel_l2']:.4e}  max={m['max_rel_l2']:.4e}")
    return m


# plotting

def plot_all(test_data, n_sensors, L_h, L_d, m_h, m_d, folder, model_h=None):
    x, t = test_data['x'], test_data['t']

    # Fig 1: Training curves + bar chart
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for losses, lab, ls in [(L_h, 'HBPP-Op', '-'), (L_d, 'DeepONet', '--')]:
        it_ax = np.arange(len(losses['total'])) * 500
        axes[0].semilogy(it_ax, losses['total'], label=lab, ls=ls, lw=1.5)
    axes[0].set(xlabel='Iteration', ylabel='MSE', title='Training Loss')
    axes[0].legend(); axes[0].grid(True, alpha=0.3)

    axes[1].bar(['HBPP-Op', 'DeepONet'],
                [m_h['mean_rel_l2'], m_d['mean_rel_l2']],
                color=['#2196F3','#FF9800'], edgecolor='black')
    for i, v in enumerate([m_h['mean_rel_l2'], m_d['mean_rel_l2']]):
        axes[1].text(i, v*1.05, f'{v:.3f}', ha='center', fontsize=10)
    axes[1].set(ylabel='Mean Rel. $L_2$', title='Test Error')
    axes[1].grid(True, alpha=0.3, axis='y')

    n_s = min(20, len(m_h['all_errors']))
    pos = np.arange(n_s); w = 0.35
    axes[2].bar(pos-w/2, m_h['all_errors'][:n_s], w, label='HBPP', color='#2196F3')
    axes[2].bar(pos+w/2, m_d['all_errors'][:n_s], w, label='DON', color='#FF9800')
    axes[2].set(xlabel='Test Sample', ylabel='Rel. $L_2$', title='Per-Sample')
    axes[2].legend(fontsize=8); axes[2].grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(os.path.join(folder, 'operator_training.png'), dpi=200)
    plt.savefig(os.path.join(folder, 'operator_training.pdf')); plt.close()

    # Fig 2: Predictions (4 test samples)
    n_show = min(4, len(m_h['all_errors']))
    fig, axes = plt.subplots(3, n_show, figsize=(4*n_show, 10))
    if n_show == 1: axes = axes[:, np.newaxis]
    for idx in range(n_show):
        true = test_data['solutions'][idx]
        vmin, vmax = true.min(), true.max()
        for row, (arr, ttl) in enumerate([
            (true, f'Test #{idx+1}: True'),
            (m_h['pred_grids'][idx], f'HBPP (L2={m_h["all_errors"][idx]:.3e})'),
            (m_d['pred_grids'][idx], f'DON (L2={m_d["all_errors"][idx]:.3e})'),
        ]):
            im = axes[row,idx].imshow(arr, extent=[-1,1,0,1], origin='lower',
                                       aspect='auto', cmap='RdBu_r', vmin=vmin, vmax=vmax)
            axes[row,idx].set_title(ttl, fontsize=9)
            if idx == 0: axes[row,idx].set_ylabel('t')
            if row == 2: axes[row,idx].set_xlabel('x')
            plt.colorbar(im, ax=axes[row,idx], fraction=0.046)
    plt.suptitle('Operator Learning: Generalisation to Unseen ICs',
                 fontsize=13, fontweight='bold')
    plt.tight_layout(rect=[0,0,1,0.96])
    plt.savefig(os.path.join(folder, 'operator_predictions.png'), dpi=200)
    plt.savefig(os.path.join(folder, 'operator_predictions.pdf')); plt.close()

    # Fig 3: Basis functions
    if model_h is not None and hasattr(model_h, 'basis'):
        fig, ax = plt.subplots(figsize=(6, 4))
        xp = torch.linspace(-2, 2, 300, device=device).unsqueeze(1)
        with torch.no_grad():
            bv = model_h.basis(xp).cpu().numpy()
        for i in range(min(12, bv.shape[1])):
            ax.plot(xp.cpu().numpy().ravel(), bv[:, i], alpha=0.7, lw=1.2)
        ax.set(xlabel="$y'$", ylabel='Basis value', title='Learned Basis Functions')
        ax.grid(True, alpha=0.3); plt.tight_layout()
        plt.savefig(os.path.join(folder, 'learned_basis.png'), dpi=200); plt.close()

    # Fig 4: Solution snapshots
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    true = test_data['solutions'][0]; pred_h = m_h['pred_grids'][0]
    for ti in [0, 25, 50, 75, 100]:
        lbl = f't={test_data["t"][ti]:.2f}'
        axes[0].plot(x, true[ti], label=lbl)
        axes[1].plot(x, pred_h[ti], label=lbl)
        axes[2].plot(x, np.abs(pred_h[ti]-true[ti]), label=lbl)
    for ax, title in zip(axes, ['True', 'HBPP Prediction', '|Error|']):
        ax.set_title(title); ax.legend(fontsize=7); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(folder, 'solution_snapshots.png'), dpi=200); plt.close()

    print(f"  Figures saved to {folder}/")


# main

if __name__ == "__main__":
    timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    folder = f"hbpp_op_{timestamp}"
    os.makedirs(folder, exist_ok=True)

    CFG = {
        'n_train': 1000, 'n_test': 200, 'nx': 256, 'nt': 101,
        'nx_solve': 1024,       # solve fine, then downsample
        'n_sensors': 64, 'hidden_dim': 128, 'n_basis': 24,
        'n_iter': 100000,
        'batch_size': 16384,
        'lr': 5e-4,
        'nu': 0.01 / np.pi,
    }

    print("\n" + "="*60)
    print("HBPP operator: 1D Burgers")
    print("="*60)
    for k, v in CFG.items():
        print(f"  {k:.<20} {v}")
    print("="*60)

    # Data
    train_data, test_data = generate_dataset(
        CFG['n_train'], CFG['n_test'], CFG['nx'], CFG['nt'],
        nu=CFG['nu'], nx_solve=CFG['nx_solve'])

    # Models
    model_h = HBPPOperator(
        CFG['n_sensors'], CFG['hidden_dim'], CFG['n_basis']).to(device)
    model_d = VanillaDeepONet(
        CFG['n_sensors'], CFG['hidden_dim'], CFG['hidden_dim']).to(device)
    nh = sum(p.numel() for p in model_h.parameters())
    nd = sum(p.numel() for p in model_d.parameters())
    print(f"\n  HBPP params: {nh:,}")
    print(f"  DON  params: {nd:,}")

    # Train
    print("\n--- HBPP-Operator ---")
    L_h = train_operator(model_h, train_data, CFG['n_sensors'],
                         n_iter=CFG['n_iter'], batch_size=CFG['batch_size'],
                         lr=CFG['lr'], output_folder=folder, tag='hbpp')

    print("\n--- DeepONet ---")
    L_d = train_operator(model_d, train_data, CFG['n_sensors'],
                         n_iter=CFG['n_iter'], batch_size=CFG['batch_size'],
                         lr=CFG['lr'], output_folder=folder, tag='don')

    # Load best
    for p, m in [(f'{folder}/hbpp_best.pth', model_h),
                 (f'{folder}/don_best.pth', model_d)]:
        if os.path.exists(p):
            m.load_state_dict(torch.load(p, weights_only=True, map_location=device))

    # Evaluate
    print("\n--- Test set ---")
    m_h = evaluate_operator(model_h, test_data, CFG['n_sensors'], 'HBPP-Op')
    m_d = evaluate_operator(model_d, test_data, CFG['n_sensors'], 'DeepONet')

    # Plots
    plot_all(test_data, CFG['n_sensors'], L_h, L_d, m_h, m_d, folder, model_h)

    # Summary
    summary = (
        "\n" + "="*60 + "\n"
        f"{'Metric':<30} {'HBPP-Operator':>14} {'DeepONet':>14}\n"
        f"{'-'*60}\n"
        f"{'Parameters':.<30} {nh:>14,} {nd:>14,}\n"
        f"{'Mean Rel. L2':.<30} {m_h['mean_rel_l2']:>14.4e} {m_d['mean_rel_l2']:>14.4e}\n"
        f"{'Median Rel. L2':.<30} {m_h['median_rel_l2']:>14.4e} {m_d['median_rel_l2']:>14.4e}\n"
        f"{'Max Rel. L2':.<30} {m_h['max_rel_l2']:>14.4e} {m_d['max_rel_l2']:>14.4e}\n"
        + "="*60
    )
    print(summary)
    with open(os.path.join(folder, 'summary.txt'), 'w') as f:
        f.write(summary)
    print(f"\nAll results in {folder}/")
