from __future__ import annotations

import argparse
import csv
import math
import platform
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass(frozen=True)
class ExperimentConfig:
    spot: float = 100.0
    strike: float = 100.0
    maturity: float = 30.0 / 365.0
    steps: int = 30
    rate: float = 0.0
    volatility: float = 0.20
    transaction_cost: float = 0.001

    @property
    def dt(self) -> float:
        return self.maturity / self.steps


def norm_cdf(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


def _tensor_like(value: float | torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    if torch.is_tensor(value):
        value = value.to(device=reference.device, dtype=reference.dtype)
        return value.expand_as(reference) if value.ndim == 0 else value
    return torch.full_like(reference, float(value))


def black_scholes_call_price(
    spot: torch.Tensor,
    strike: float,
    tau: float | torch.Tensor,
    sigma: float,
    rate: float = 0.0,
) -> torch.Tensor:
    strike_t = torch.as_tensor(strike, device=spot.device, dtype=spot.dtype)
    sigma_t = torch.as_tensor(sigma, device=spot.device, dtype=spot.dtype)
    rate_t = torch.as_tensor(rate, device=spot.device, dtype=spot.dtype)
    tau_t = torch.clamp(_tensor_like(tau, spot), min=1e-8)
    spot = torch.clamp(spot, min=1e-8)

    d1 = (torch.log(spot / strike_t) + (rate_t + 0.5 * sigma_t**2) * tau_t) / (
        sigma_t * torch.sqrt(tau_t)
    )
    d2 = d1 - sigma_t * torch.sqrt(tau_t)
    return spot * norm_cdf(d1) - strike_t * torch.exp(-rate_t * tau_t) * norm_cdf(d2)


def black_scholes_delta(
    spot: torch.Tensor,
    strike: float,
    tau: float | torch.Tensor,
    sigma: float,
    rate: float = 0.0,
) -> torch.Tensor:
    strike_t = torch.as_tensor(strike, device=spot.device, dtype=spot.dtype)
    sigma_t = torch.as_tensor(sigma, device=spot.device, dtype=spot.dtype)
    rate_t = torch.as_tensor(rate, device=spot.device, dtype=spot.dtype)
    tau_t = torch.clamp(_tensor_like(tau, spot), min=1e-8)
    spot = torch.clamp(spot, min=1e-8)

    d1 = (torch.log(spot / strike_t) + (rate_t + 0.5 * sigma_t**2) * tau_t) / (
        sigma_t * torch.sqrt(tau_t)
    )
    return norm_cdf(d1)


def make_state(
    spot: torch.Tensor,
    strike: float,
    tau: float | torch.Tensor,
    maturity: float,
    previous_hedge: torch.Tensor,
) -> torch.Tensor:
    log_moneyness = torch.log(torch.clamp(spot, min=1e-8) / strike)
    scaled_tau = _tensor_like(tau, spot) / maturity
    return torch.stack([log_moneyness, scaled_tau, previous_hedge], dim=1)


class HedgeNet(nn.Module):
    """Small neural policy mapping option state to a call hedge ratio in [0, 1]."""

    def __init__(self, hidden_dim: int = 96):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(state)).squeeze(-1)


def simulate_black_scholes_paths(
    n_paths: int,
    config: ExperimentConfig,
    generator: torch.Generator,
) -> torch.Tensor:
    dt = config.dt
    z = torch.randn(n_paths, config.steps, generator=generator, device=DEVICE)
    drift = (config.rate - 0.5 * config.volatility**2) * dt
    diffusion = config.volatility * math.sqrt(dt) * z
    log_returns = drift + diffusion
    log_paths = torch.cat(
        [
            torch.zeros(n_paths, 1, device=DEVICE),
            torch.cumsum(log_returns, dim=1),
        ],
        dim=1,
    )
    return config.spot * torch.exp(log_paths)


def simulate_heston_paths(
    n_paths: int,
    config: ExperimentConfig,
    generator: torch.Generator,
    kappa: float = 3.0,
    theta: float = 0.04,
    vol_of_vol: float = 0.45,
    rho: float = -0.65,
) -> torch.Tensor:
    dt = config.dt
    spot = torch.full((n_paths, config.steps + 1), config.spot, device=DEVICE)
    variance = torch.full((n_paths,), config.volatility**2, device=DEVICE)

    for step in range(config.steps):
        z_spot = torch.randn(n_paths, generator=generator, device=DEVICE)
        z_ind = torch.randn(n_paths, generator=generator, device=DEVICE)
        z_var = rho * z_spot + math.sqrt(1.0 - rho**2) * z_ind

        variance_pos = torch.clamp(variance, min=1e-8)
        log_return = (
            (config.rate - 0.5 * variance_pos) * dt
            + torch.sqrt(variance_pos * dt) * z_spot
        )
        spot[:, step + 1] = spot[:, step] * torch.exp(log_return)

        variance = variance + kappa * (theta - variance_pos) * dt
        variance = variance + vol_of_vol * torch.sqrt(variance_pos * dt) * z_var
        variance = torch.clamp(variance, min=1e-8)

    return spot


def simulate_jump_diffusion_paths(
    n_paths: int,
    config: ExperimentConfig,
    generator: torch.Generator,
    jump_intensity: float = 2.0,
    jump_mean: float = -0.06,
    jump_volatility: float = 0.18,
) -> torch.Tensor:
    dt = config.dt
    z = torch.randn(n_paths, config.steps, generator=generator, device=DEVICE)
    jump_counts = torch.poisson(
        torch.full((n_paths, config.steps), jump_intensity * dt, device=DEVICE),
        generator=generator,
    )
    jump_noise = torch.randn(n_paths, config.steps, generator=generator, device=DEVICE)
    jump_sum = jump_counts * jump_mean + torch.sqrt(jump_counts) * jump_volatility * jump_noise
    jump_compensator = math.exp(jump_mean + 0.5 * jump_volatility**2) - 1.0

    drift = (config.rate - jump_intensity * jump_compensator - 0.5 * config.volatility**2) * dt
    diffusion = config.volatility * math.sqrt(dt) * z
    log_returns = drift + diffusion + jump_sum
    log_paths = torch.cat(
        [
            torch.zeros(n_paths, 1, device=DEVICE),
            torch.cumsum(log_returns, dim=1),
        ],
        dim=1,
    )
    return config.spot * torch.exp(log_paths)


def simulate_market_paths(
    market: str,
    n_paths: int,
    config: ExperimentConfig,
    generator: torch.Generator,
) -> torch.Tensor:
    if market == "black_scholes":
        return simulate_black_scholes_paths(n_paths, config, generator)
    if market == "heston":
        return simulate_heston_paths(n_paths, config, generator)
    if market == "jump_diffusion":
        return simulate_jump_diffusion_paths(n_paths, config, generator)
    raise ValueError(f"Unknown market: {market}")


def hedge_actor_on_paths(
    actor: HedgeNet,
    paths: torch.Tensor,
    config: ExperimentConfig,
    collect_hedges: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    n_paths = paths.shape[0]
    previous_hedge = torch.zeros(n_paths, device=DEVICE)
    wealth = black_scholes_call_price(
        torch.full((n_paths,), config.spot, device=DEVICE),
        config.strike,
        config.maturity,
        config.volatility,
        config.rate,
    )

    hedge_history = []
    delta_history = []
    for step in range(config.steps):
        spot = paths[:, step]
        next_spot = paths[:, step + 1]
        tau = config.maturity - step * config.dt
        state = make_state(spot, config.strike, tau, config.maturity, previous_hedge)
        hedge = actor(state)
        delta = black_scholes_delta(spot, config.strike, tau, config.volatility, config.rate)

        trade = hedge - previous_hedge
        transaction_cost = config.transaction_cost * spot * torch.abs(trade)
        wealth = wealth + hedge * (next_spot - spot) - transaction_cost
        previous_hedge = hedge

        if collect_hedges:
            hedge_history.append(hedge)
            delta_history.append(delta)

    payoff = torch.clamp(paths[:, -1] - config.strike, min=0.0)
    liquidation_cost = config.transaction_cost * paths[:, -1] * torch.abs(previous_hedge)
    terminal_pnl = wealth - payoff - liquidation_cost

    if not collect_hedges:
        return terminal_pnl, None, None

    return terminal_pnl, torch.stack(hedge_history, dim=1), torch.stack(delta_history, dim=1)


@torch.no_grad()
def hedge_delta_on_paths(
    paths: torch.Tensor,
    config: ExperimentConfig,
    collect_hedges: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    n_paths = paths.shape[0]
    previous_hedge = torch.zeros(n_paths, device=DEVICE)
    wealth = black_scholes_call_price(
        torch.full((n_paths,), config.spot, device=DEVICE),
        config.strike,
        config.maturity,
        config.volatility,
        config.rate,
    )

    hedge_history = []
    for step in range(config.steps):
        spot = paths[:, step]
        next_spot = paths[:, step + 1]
        tau = config.maturity - step * config.dt
        hedge = black_scholes_delta(spot, config.strike, tau, config.volatility, config.rate)
        trade = hedge - previous_hedge
        transaction_cost = config.transaction_cost * spot * torch.abs(trade)
        wealth = wealth + hedge * (next_spot - spot) - transaction_cost
        previous_hedge = hedge

        if collect_hedges:
            hedge_history.append(hedge)

    payoff = torch.clamp(paths[:, -1] - config.strike, min=0.0)
    liquidation_cost = config.transaction_cost * paths[:, -1] * torch.abs(previous_hedge)
    terminal_pnl = wealth - payoff - liquidation_cost

    if not collect_hedges:
        return terminal_pnl, None
    return terminal_pnl, torch.stack(hedge_history, dim=1)


@torch.no_grad()
def hedge_none_on_paths(paths: torch.Tensor, config: ExperimentConfig) -> torch.Tensor:
    premium = black_scholes_call_price(
        torch.full((paths.shape[0],), config.spot, device=DEVICE),
        config.strike,
        config.maturity,
        config.volatility,
        config.rate,
    )
    payoff = torch.clamp(paths[:, -1] - config.strike, min=0.0)
    return premium - payoff


def pretrain_actor_to_delta(
    actor: HedgeNet,
    config: ExperimentConfig,
    epochs: int,
    batch_size: int,
    seed: int,
) -> list[float]:
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    optimizer = optim.Adam(actor.parameters(), lr=1e-3)
    history: list[float] = []

    for _ in range(epochs):
        log_moneyness = 0.35 * torch.randn(batch_size, generator=generator, device=DEVICE)
        spot = config.strike * torch.exp(log_moneyness)
        tau = config.maturity * (
            0.02 + 0.98 * torch.rand(batch_size, generator=generator, device=DEVICE)
        )
        previous_hedge = torch.rand(batch_size, generator=generator, device=DEVICE)
        state = make_state(spot, config.strike, tau, config.maturity, previous_hedge)
        target_delta = black_scholes_delta(
            spot, config.strike, tau, config.volatility, config.rate
        )

        predicted = actor(state)
        loss = torch.mean((predicted - target_delta) ** 2)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        history.append(float(loss.detach().cpu()))

    return history


def train_actor(
    actor: HedgeNet,
    config: ExperimentConfig,
    iterations: int,
    batch_paths: int,
    seed: int,
    delta_anchor_weight: float = 0.25,
) -> list[dict[str, float]]:
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    optimizer = optim.Adam(actor.parameters(), lr=5e-4)
    history: list[dict[str, float]] = []

    for iteration in range(1, iterations + 1):
        paths = simulate_black_scholes_paths(batch_paths, config, generator)
        pnl, hedges, deltas = hedge_actor_on_paths(actor, paths, config, collect_hedges=True)
        assert hedges is not None and deltas is not None

        pnl_mse = torch.mean(pnl**2)
        pnl_std = torch.std(pnl)
        anchor = torch.mean((hedges - deltas.detach()) ** 2)
        smoothness = torch.mean((hedges[:, 1:] - hedges[:, :-1]) ** 2)
        loss = pnl_mse + 0.15 * pnl_std + delta_anchor_weight * anchor + 0.01 * smoothness

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if iteration % max(1, iterations // 10) == 0 or iteration == 1:
            history.append(
                {
                    "iteration": float(iteration),
                    "loss": float(loss.detach().cpu()),
                    "pnl_rmse": float(torch.sqrt(pnl_mse).detach().cpu()),
                    "pnl_std": float(pnl_std.detach().cpu()),
                    "delta_anchor_mse": float(anchor.detach().cpu()),
                }
            )
            print(
                f"iter {iteration:04d} | loss={history[-1]['loss']:.6f} | "
                f"rmse={history[-1]['pnl_rmse']:.6f} | "
                f"std={history[-1]['pnl_std']:.6f} | "
                f"delta_mse={history[-1]['delta_anchor_mse']:.6f}"
            )

    return history


def summarize_pnl(pnl: torch.Tensor) -> dict[str, float]:
    values = pnl.detach().cpu()
    loss = -values
    sorted_loss = torch.sort(loss).values
    tail_start = int(0.95 * len(sorted_loss))
    cvar95 = torch.mean(sorted_loss[tail_start:])
    return {
        "mean_pnl": float(torch.mean(values)),
        "std_pnl": float(torch.std(values)),
        "rmse_pnl": float(torch.sqrt(torch.mean(values**2))),
        "cvar95_loss": float(cvar95),
        "p05_pnl": float(torch.quantile(values, 0.05)),
        "p95_pnl": float(torch.quantile(values, 0.95)),
    }


def evaluate_all_markets(
    actor: HedgeNet,
    config: ExperimentConfig,
    eval_paths: int,
    seed: int,
) -> tuple[list[dict[str, float | str]], dict[str, torch.Tensor]]:
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    rows: list[dict[str, float | str]] = []
    market_paths: dict[str, torch.Tensor] = {}

    for market in ["black_scholes", "heston", "jump_diffusion"]:
        paths = simulate_market_paths(market, eval_paths, config, generator)
        market_paths[market] = paths

        with torch.no_grad():
            neural_pnl, _, _ = hedge_actor_on_paths(actor, paths, config, collect_hedges=False)
            delta_pnl, _ = hedge_delta_on_paths(paths, config, collect_hedges=False)
            no_hedge_pnl = hedge_none_on_paths(paths, config)

        for policy_name, pnl in [
            ("neural_hedge", neural_pnl),
            ("daily_delta", delta_pnl),
            ("no_hedge", no_hedge_pnl),
        ]:
            row: dict[str, float | str] = {
                "market": market,
                "policy": policy_name,
            }
            row.update(summarize_pnl(pnl))
            rows.append(row)

    return rows, market_paths


def save_training_plot(pretrain_history: list[float], train_history: list[dict[str, float]], output_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(pretrain_history)
    axes[0].set_title("Delta pretraining loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot([row["iteration"] for row in train_history], [row["pnl_rmse"] for row in train_history])
    axes[1].plot([row["iteration"] for row in train_history], [row["pnl_std"] for row in train_history])
    axes[1].set_title("Hedging objective")
    axes[1].set_xlabel("Iteration")
    axes[1].set_ylabel("P&L scale")
    axes[1].legend(["P&L RMSE", "P&L std"])
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_dir / "training_curves.png", dpi=180)
    plt.close(fig)


def save_market_plot(
    market: str,
    paths: torch.Tensor,
    actor: HedgeNet,
    config: ExperimentConfig,
    output_dir: Path,
) -> None:
    with torch.no_grad():
        neural_pnl, neural_hedges, _ = hedge_actor_on_paths(actor, paths, config, collect_hedges=True)
        delta_pnl, delta_hedges = hedge_delta_on_paths(paths, config, collect_hedges=True)
    assert neural_hedges is not None and delta_hedges is not None

    sample = 0
    timeline = [step * config.dt for step in range(config.steps + 1)]
    hedge_timeline = timeline[:-1]
    paths_cpu = paths.detach().cpu()
    neural_hedges_cpu = neural_hedges.detach().cpu()
    delta_hedges_cpu = delta_hedges.detach().cpu()
    neural_pnl_cpu = neural_pnl.detach().cpu()
    delta_pnl_cpu = delta_pnl.detach().cpu()

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    axes[0].plot(timeline, paths_cpu[sample])
    axes[0].axhline(config.strike, color="black", linestyle="--", linewidth=1)
    axes[0].set_title(f"{market.replace('_', ' ').title()} sample path")
    axes[0].set_xlabel("Years")
    axes[0].set_ylabel("Spot")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(hedge_timeline, delta_hedges_cpu[sample], label="Daily delta")
    axes[1].plot(hedge_timeline, neural_hedges_cpu[sample], label="Neural hedge")
    axes[1].set_title("Hedge ratio on same path")
    axes[1].set_xlabel("Years")
    axes[1].set_ylabel("Shares per option")
    axes[1].set_ylim(-0.05, 1.05)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].hist(delta_pnl_cpu, bins=60, alpha=0.55, density=True, label="Daily delta")
    axes[2].hist(neural_pnl_cpu, bins=60, alpha=0.55, density=True, label="Neural hedge")
    axes[2].axvline(0.0, color="black", linestyle="--", linewidth=1)
    axes[2].set_title("Terminal hedged P&L")
    axes[2].set_xlabel("P&L")
    axes[2].set_ylabel("Density")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_dir / f"{market}_hedging_results.png", dpi=180)
    plt.close(fig)


def save_delta_alignment_plot(
    actor: HedgeNet,
    paths: torch.Tensor,
    config: ExperimentConfig,
    output_dir: Path,
) -> dict[str, float]:
    with torch.no_grad():
        _, neural_hedges, deltas = hedge_actor_on_paths(actor, paths, config, collect_hedges=True)
    assert neural_hedges is not None and deltas is not None

    neural = neural_hedges.flatten().detach().cpu()
    delta = deltas.flatten().detach().cpu()
    max_points = min(6000, neural.numel())
    idx = torch.linspace(0, neural.numel() - 1, max_points).long()
    neural_sample = neural[idx]
    delta_sample = delta[idx]

    mae = torch.mean(torch.abs(neural - delta)).item()
    corr = torch.corrcoef(torch.stack([neural, delta]))[0, 1].item()

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(delta_sample, neural_sample, s=7, alpha=0.35)
    ax.plot([0, 1], [0, 1], color="black", linestyle="--", linewidth=1)
    ax.set_title(f"Black-Scholes delta sanity check\ncorr={corr:.3f}, MAE={mae:.3f}")
    ax.set_xlabel("Daily Black-Scholes delta")
    ax.set_ylabel("Neural hedge")
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "black_scholes_delta_alignment.png", dpi=180)
    plt.close(fig)

    return {"delta_correlation": corr, "delta_mae": mae}


def save_metrics_plot(rows: list[dict[str, float | str]], output_dir: Path) -> None:
    markets = ["black_scholes", "heston", "jump_diffusion"]
    policies = ["neural_hedge", "daily_delta", "no_hedge"]
    colors = {
        "neural_hedge": "#1f77b4",
        "daily_delta": "#2ca02c",
        "no_hedge": "#d62728",
    }

    def lookup(market: str, policy: str, metric: str) -> float:
        for row in rows:
            if row["market"] == market and row["policy"] == policy:
                return float(row[metric])
        raise KeyError((market, policy, metric))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    width = 0.24
    x = torch.arange(len(markets), dtype=torch.float32).numpy()

    for offset, policy in enumerate(policies):
        xs = x + (offset - 1) * width
        axes[0].bar(xs, [lookup(m, policy, "std_pnl") for m in markets], width, label=policy, color=colors[policy])
        axes[1].bar(xs, [lookup(m, policy, "cvar95_loss") for m in markets], width, label=policy, color=colors[policy])

    for ax, title, ylabel in [
        (axes[0], "Terminal P&L volatility", "Std(P&L)"),
        (axes[1], "95% tail loss", "CVaR95(-P&L)"),
    ]:
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels([m.replace("_", "\n") for m in markets])
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend()

    fig.tight_layout()
    fig.savefig(output_dir / "market_metric_summary.png", dpi=180)
    plt.close(fig)


def write_csv(rows: list[dict[str, float | str]], output_dir: Path) -> None:
    fieldnames = [
        "market",
        "policy",
        "mean_pnl",
        "std_pnl",
        "rmse_pnl",
        "cvar95_loss",
        "p05_pnl",
        "p95_pnl",
    ]
    with (output_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def print_environment() -> None:
    print("Python:", sys.version.split()[0])
    print("Platform:", platform.platform())
    print("Torch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    print("Using device:", DEVICE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate a delta-anchored neural deep hedging prototype."
    )
    parser.add_argument("--output-dir", type=Path, default=Path("C:/downloads/deep_hedging_results"))
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--pretrain-epochs", type=int, default=250)
    parser.add_argument("--train-iterations", type=int, default=160)
    parser.add_argument("--train-paths", type=int, default=2048)
    parser.add_argument("--eval-paths", type=int, default=8000)
    parser.add_argument("--transaction-cost", type=float, default=0.001)
    parser.add_argument("--delta-anchor-weight", type=float, default=0.25)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print_environment()

    config = ExperimentConfig(transaction_cost=args.transaction_cost)
    actor = HedgeNet().to(DEVICE)

    print("\nPretraining neural hedge to approximate daily Black-Scholes delta...")
    pretrain_history = pretrain_actor_to_delta(
        actor,
        config,
        epochs=args.pretrain_epochs,
        batch_size=4096,
        seed=args.seed + 11,
    )

    print("\nTraining neural hedge on Black-Scholes terminal hedging P&L...")
    train_history = train_actor(
        actor,
        config,
        iterations=args.train_iterations,
        batch_paths=args.train_paths,
        seed=args.seed + 23,
        delta_anchor_weight=args.delta_anchor_weight,
    )

    print("\nEvaluating Black-Scholes, Heston, and jump-diffusion markets...")
    rows, market_paths = evaluate_all_markets(actor, config, args.eval_paths, args.seed + 37)
    sanity = save_delta_alignment_plot(actor, market_paths["black_scholes"], config, args.output_dir)
    for market, paths in market_paths.items():
        save_market_plot(market, paths, actor, config, args.output_dir)
    save_training_plot(pretrain_history, train_history, args.output_dir)
    save_metrics_plot(rows, args.output_dir)
    write_csv(rows, args.output_dir)

    print("\nDelta sanity check")
    print("------------------")
    print(f"correlation={sanity['delta_correlation']:.4f}")
    print(f"mae={sanity['delta_mae']:.4f}")

    print("\nEvaluation summary")
    print("------------------")
    for row in rows:
        print(
            f"{row['market']:15s} | {row['policy']:13s} | "
            f"mean={float(row['mean_pnl']): .4f} | std={float(row['std_pnl']): .4f} | "
            f"rmse={float(row['rmse_pnl']): .4f} | cvar95_loss={float(row['cvar95_loss']): .4f}"
        )

    print(f"\nSaved PNGs and metrics to: {args.output_dir}")


if __name__ == "__main__":
    main()
