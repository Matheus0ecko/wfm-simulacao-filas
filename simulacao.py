"""Simulação de fila multiatendente (FIFO) com tempos de atendimento reais e abandono.

O Erlang C supõe atendimento exponencial e nenhum abandono. Aqui o atendimento é sorteado
das ligações reais e a paciência do cliente é estimada dos abandonos reais, para medir
qual modelo prevê melhor o nível de serviço observado.
"""
import heapq
import math

import numpy as np


def erlang_c_sl(traffic: float, agents: int, aht_s: float, target_s: float = 20) -> float:
    if agents <= traffic:
        return 0.0
    b = 1.0
    for k in range(1, agents + 1):
        b = traffic * b / (k + traffic * b)
    c = agents * b / (agents - traffic * (1 - b))
    return 1 - c * math.exp(-(agents - traffic) * target_s / aht_s)


def estimate_patience(wait_s: np.ndarray, answered: np.ndarray) -> float:
    """Paciência média (exponencial) por máxima verossimilhança com censura.

    Quem abandonou revela a própria paciência; quem foi atendido só mostra que a paciência
    era maior que a espera (censura). MLE = tempo total de espera / número de abandonos.
    """
    abandons = int((~answered).sum())
    if abandons == 0:
        return math.inf
    return float(wait_s.sum() / abandons)


def simulate(calls_per_hour: float, agents: int, service_times: np.ndarray | None = None,
             aht_s: float | None = None, patience_s: float | None = None, hours: float = 0.5,
             warmup_h: float = 0.5, target_s: float = 20, seed: int = 0) -> dict:
    """Simula a fila e devolve nível de serviço e % de abandono do período medido.

    service_times: amostra real para sortear (bootstrap); sem ela, usa exponencial com média aht_s.
    warmup_h: período inicial descartado para a fila não começar artificialmente vazia.
    """
    rng = np.random.default_rng(seed)
    total_s = (hours + warmup_h) * 3600
    n = rng.poisson(calls_per_hour * (hours + warmup_h))
    arrivals = np.sort(rng.uniform(0, total_s, n))
    if service_times is not None:
        durations = rng.choice(service_times, n)
    elif aht_s:
        durations = rng.exponential(aht_s, n)
    else:
        raise ValueError("informe service_times ou aht_s")
    patience = rng.exponential(patience_s, n) if patience_s and math.isfinite(patience_s) else np.full(n, np.inf)

    free_at = [0.0] * agents
    measured = within = abandoned = 0
    for t, d, p in zip(arrivals, durations, patience):
        wait = max(0.0, free_at[0] - t)
        counted = t >= warmup_h * 3600
        measured += counted
        if wait > p:  # desiste e não ocupa agente
            abandoned += counted
            continue
        heapq.heapreplace(free_at, t + wait + d)
        within += counted and wait <= target_s
    return {"sl": within / measured if measured else float("nan"),
            "abandono": abandoned / measured if measured else float("nan")}


def simulate_mean(reps: int = 5, **kw) -> dict:
    """Média de várias replicações (intervalos de 30 min têm poucas ligações e muita variância)."""
    runs = [simulate(seed=s, **kw) for s in range(reps)]
    return {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
