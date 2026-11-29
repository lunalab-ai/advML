"""CPU sampling on the W13 diffusion schedule."""

from dataclasses import dataclass
from time import perf_counter

import torch


@dataclass(frozen=True)
class SamplingRun:
    points: torch.Tensor
    path: torch.Tensor
    times: tuple[int, ...]
    model_calls: int
    seconds: float


def reverse_grid(total_steps: int, model_calls: int) -> tuple[int, ...]:
    """Return a strictly descending grid with both original endpoints."""
    if not 1 <= model_calls <= total_steps:
        raise ValueError("Model-call budget must be between 1 and the training horizon.")
    return tuple(total_steps - i * total_steps // model_calls for i in range(model_calls + 1))


def clean_estimate(points, predicted_noise, alpha_bar):
    """Undo the forward marginal using an estimated noise vector."""
    return (points - (1 - alpha_bar).sqrt() * predicted_noise) / alpha_bar.sqrt()


def transition(points, predicted_noise, time, next_time, eta, step_noise, schedule):
    """Move from t to s under the original cumulative signal powers."""
    if not 0 <= next_time < time <= schedule.steps:
        raise ValueError("Require 0 <= next_time < time <= the training horizon.")
    if not 0 <= eta <= 1:
        raise ValueError("Set eta between 0 and 1.")

    alpha_t, alpha_s = schedule.alpha_bar[time], schedule.alpha_bar[next_time]
    estimate = clean_estimate(points, predicted_noise, alpha_t)
    if next_time == 0:
        return estimate

    variance = eta**2 * (1 - alpha_s) / (1 - alpha_t) * (1 - alpha_t / alpha_s)
    direction = (1 - alpha_s - variance).clamp_min(0).sqrt()
    return alpha_s.sqrt() * estimate + direction * predicted_noise + variance.sqrt() * step_noise


@torch.no_grad()
def sample(model, initial, schedule, model_calls, eta, step_seed):
    """Freeze the model and initial input; give reverse-step noise its own RNG."""
    if not 0 <= eta <= 1:
        raise ValueError("Set eta between 0 and 1.")
    times = reverse_grid(schedule.steps, model_calls)
    rng = torch.Generator().manual_seed(step_seed)
    points = initial.clone()
    path = [points[:8].clone()]
    calls = 0
    started = perf_counter()
    for time, next_time in zip(times, times[1:]):
        batch_time = torch.full((len(points),), time, dtype=torch.long)
        predicted_noise = model(points, batch_time)
        calls += 1
        step_noise = (
            torch.randn(points.shape, generator=rng, dtype=points.dtype)
            if eta > 0 and next_time > 0 else 0.0
        )
        points = transition(points, predicted_noise, time, next_time, eta, step_noise, schedule)
        path.append(points[:8].clone())
    return SamplingRun(points, torch.stack(path), times, calls, perf_counter() - started)
