import torch
import numpy as np
import pandas as pd


QUANTILE_NAMES = ("p10", "p50", "p90")


def target_indices(origins: np.ndarray, horizon: int) -> np.ndarray:
    return origins[:, None] + np.arange(horizon)


def targets(values: np.ndarray, origins: np.ndarray, horizon: int) -> np.ndarray:
    return values[:, target_indices(origins, horizon)].transpose(1, 0, 2)


def seasonal_points(values: np.ndarray, origins: np.ndarray, config: dict) -> np.ndarray:
    period = config["season"]
    repeated_week = origins[:, None] - period + np.arange(config["horizon"]) % period
    return values[:, repeated_week].transpose(1, 0, 2)


def seasonal_residual_quantiles(train: np.ndarray, first: np.ndarray, config: dict) -> np.ndarray:
    period, horizon = config["season"], config["horizon"]
    origins = np.arange(period, train.shape[1] - horizon + 1)
    residuals = targets(train, origins, horizon) - seasonal_points(train, origins, config)
    residuals[origins[:, None] - period < first[None, :]] = np.nan
    return np.nanquantile(residuals, config["quantiles"], axis=0).transpose(1, 2, 0)


def forecast_table(
    dates: pd.DatetimeIndex,
    origins: np.ndarray,
    products: pd.DataFrame,
    actual: np.ndarray,
    forecasts: dict[str, np.ndarray],
) -> pd.DataFrame:
    horizon = actual.shape[-1]
    shape = actual.shape
    table = pd.DataFrame(
        {
            "origin": np.broadcast_to(dates[origins].to_numpy()[:, None, None], shape).ravel(),
            "date": np.broadcast_to(dates.to_numpy()[target_indices(origins, horizon)][:, None, :], shape).ravel(),
            "stock_code": np.broadcast_to(products.index.to_numpy()[None, :, None], shape).ravel(),
            "group": np.broadcast_to(products["group"].to_numpy()[None, :, None], shape).ravel(),
            "actual": actual.ravel().astype("int64"),
        }
    )
    for model, prediction in forecasts.items():
        for index, name in enumerate(QUANTILE_NAMES):
            table[f"{model}_{name}"] = prediction[..., index].ravel().astype("float64").round(6)
    return table


@torch.inference_mode()
def mlp_parts(model, x, scale):
    model.eval()
    raw, line, week = model(torch.from_numpy(x))
    s = scale.astype(np.float64)
    raw = raw.numpy() * s
    forecast = np.maximum(0, raw)

    # Восстановим вклады по коэффициентам без матриц из forward
    h, p = raw.shape[-1], week.shape[-1]
    a, b = np.moveaxis(line.numpy().astype(np.float64), -1, 0)
    trend = s * (a[..., None] + b[..., None] * np.linspace(-1, 1, h))
    offsets = week.numpy().astype(np.float64)
    offsets -= offsets.mean(axis=-1, keepdims=True)
    seasonal = s * offsets[..., np.arange(h) % p]
    correction = np.maximum(0, -raw)
    return {
        "forecast": forecast, "trend": trend, "weekly": seasonal,
        "correction": correction, "raw": raw,
    }


@torch.inference_mode()
def nbeats_parts(model, x, scale):
    """Вклады в штуках и независимая проверка обоих потоков"""
    model.eval()
    out, residual, steps = model(torch.from_numpy(x), trace=True)
    s = scale.astype(np.float64)
    raw = s * out.numpy()
    mid = model.repeats
    backs, partials, theta = zip(*steps)
    block_fc = np.stack([part.numpy() for part in partials]).astype(np.float64)
    trend = s * block_fc[:mid].sum(axis=0)
    weekly = s * block_fc[mid:].sum(axis=0)
    parts = {
        "forecast": np.maximum(0, raw), "trend": trend, "weekly": weekly,
        "correction": np.maximum(0, -raw), "raw": raw,
    }

    # Повторим расчёт только по коэффициентам, без матриц PyTorch
    a = sum(v.numpy().astype(np.float64) for v in theta[:mid])
    w = sum(v.numpy().astype(np.float64) for v in theta[mid:])
    t = np.linspace(0, 1, model.horizon)
    trend_check = s * sum(a[..., [i]] * t**i for i in range(a.shape[-1]))
    cos_w, sin_w = np.split(w, 2, axis=-1)
    k = np.arange(1, cos_w.shape[-1] + 1)[:, None]
    phi = 2 * np.pi * k * np.arange(model.horizon) / model.period
    weekly_check = s * (cos_w @ np.cos(phi) + sin_w @ np.sin(phi))
    history_check = residual.numpy().astype(np.float64) + sum(
        b.numpy().astype(np.float64) for b in backs
    )
    checks = {
        "trend": np.max(np.abs(trend_check - trend)),
        "weekly": np.max(np.abs(weekly_check - weekly)),
        "residual": np.max(np.abs(history_check - x)),
    }

    r = x.astype(np.float64)
    rows = []
    for i, back in enumerate(backs):
        next_r = r - back.numpy()
        rows.append({
            "Стек": "Тренд" if i < mid else "Неделя",
            "Блок": i % mid + 1,
            "Средний |вход|": np.abs(r).mean(),
            "Средний |остаток|": np.abs(next_r).mean(),
            "Средний |вклад|, шт.": np.abs(s * block_fc[i]).mean(),
        })
        r = next_r
    return parts, checks, pd.DataFrame(rows).set_index(["Стек", "Блок"])


def mase_scale(train, products, period):
    # Оба дня в паре должны быть не раньше первой продажи
    diffs = train[products.index].diff(period).abs()
    first = products["first_index"].to_numpy()
    valid = np.arange(len(train))[:, None] >= first[None, :] + period
    scale = diffs.where(valid).mean()
    assert scale.gt(0).all()
    return scale
