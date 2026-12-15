from copy import deepcopy

import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
import pandas as pd


class AdditiveMLP(nn.Module):
    """Одна сеть на всю панель. Две головы задают прямую и недельный профиль"""

    def __init__(self, n_features, cfg):
        super().__init__()
        n1, n2 = cfg["hidden"]
        self.encoder = nn.Sequential(
            nn.Linear(n_features, n1), nn.SiLU(),
            nn.Linear(n1, n2), nn.SiLU(),
        )
        self.line = nn.Linear(n2, 2)
        self.week = nn.Linear(n2, cfg["season"])

        h, p = cfg["horizon"], cfg["season"]
        t = torch.linspace(-1, 1, h)
        self.register_buffer("time_basis", torch.stack([torch.ones_like(t), t]))
        days = F.one_hot(torch.arange(h) % p, p).float().T
        self.register_buffer("week_basis", days - 1 / p)

    def forward(self, x):
        state = self.encoder(x)
        line, week = self.line(state), self.week(state)
        raw = line @ self.time_basis + week @ self.week_basis
        return raw, line, week


def polynomial(n, cfg):
    t = torch.linspace(0, 1, n, dtype=torch.float64)
    return torch.stack([t ** j for j in range(cfg["degree"] + 1)]).float()


def fourier(n, cfg):
    p = cfg["season"]
    k = torch.arange(1, cfg["harmonics"] + 1, dtype=torch.float64)[:, None]
    phase = (2 * torch.pi / p) * k * (torch.arange(n) % p)
    return torch.cat([phase.cos(), phase.sin()]).float()


class BasisBlock(nn.Module):
    """Два набора коэффициентов для восстановления истории и прогноза"""

    def __init__(self, cfg, basis):
        super().__init__()
        self.register_buffer("past", basis(cfg["context"], cfg))
        self.register_buffer("future", basis(cfg["horizon"], cfg))
        layers = []
        size = cfg["context"]
        for _ in range(cfg["layers"]):
            layers.extend([nn.Linear(size, cfg["width"]), nn.ReLU()])
            size = cfg["width"]
        self.mlp = nn.Sequential(*layers)
        self.backcast = nn.Linear(size, self.past.size(0))
        self.forecast = nn.Linear(size, self.future.size(0))

    def forward(self, residual):
        z = self.mlp(residual)
        back = self.backcast(z) @ self.past
        theta = self.forecast(z)
        return back, theta @ self.future, theta


class NBeats(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.trend = BasisBlock(cfg, polynomial)
        self.week = BasisBlock(cfg, fourier)
        self.repeats = cfg["blocks_per_stack"]
        self.horizon = cfg["horizon"]
        self.period = cfg["season"]

    def forward(self, x, trace=False):
        residual = x
        forecast = x.new_zeros((*x.shape[:-1], self.horizon))
        steps = []
        for block in (self.trend, self.week):
            # Внутри стека веса общие, остаток меняется после каждого блока
            for _ in range(self.repeats):
                back, part, theta = block(residual)
                residual = residual - back
                forecast = forecast + part
                if trace:
                    steps.append((back, part, theta))
        if trace:
            return forecast, residual, steps
        return forecast


def forward_raw(model, x):
    result = model(x)
    return result[0] if isinstance(model, AdditiveMLP) else result


def fit_network(key, x_train, y_train, x_val, s_val, y_val, cfg):
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(cfg["threads"])
    model = AdditiveMLP(x_train.shape[-1], cfg) if key == "MLP" else NBeats(cfg)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]
    )
    x, y = torch.from_numpy(x_train), torch.from_numpy(y_train)
    valid = torch.from_numpy(x_val)
    best_mae, best_epoch = np.inf, 0
    history = []
    for epoch in range(1, cfg["max_epochs"] + 1):
        model.train()
        for idx in torch.randperm(len(x)).split(cfg["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            loss = F.l1_loss(forward_raw(model, x[idx]), y[idx])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            pred = np.maximum(0, forward_raw(model, valid).numpy() * s_val)
        mae = float(np.abs(pred - y_val).mean(dtype=np.float64))
        history.append({"epoch": epoch, "val_mae": mae})
        if mae < best_mae:
            best_model = deepcopy(model)
            best_epoch, best_mae = epoch, mae
        if epoch - best_epoch >= cfg["patience"]:
            break
    return best_model, pd.DataFrame(history)
