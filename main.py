"""Erlang C x simulação x realidade no horário de pico (dias úteis, 10h-12h, 1999).

Uso: python main.py [data/chamadas_pico.csv] [data/demanda_intervalo.csv]
"""
import sys

import numpy as np
import pandas as pd

from simulacao import erlang_c_sl, estimate_patience, simulate_mean


def main(calls_path: str, gold_path: str) -> None:
    calls = pd.read_csv(calls_path, parse_dates=["arrival_ts", "interval_start"])
    service = calls.loc[calls.answered & (calls.handle_time_s > 0), "handle_time_s"].to_numpy(float)
    patience = estimate_patience(calls.wait_s.to_numpy(float), calls.answered.to_numpy(bool))

    print(f"Ligações no pico: {len(calls):,} | abandono real: {(~calls.answered).mean():.1%}")
    print(f"Tempo de atendimento real: média {service.mean():.0f}s, mediana {np.median(service):.0f}s, "
          f"CV {service.std() / service.mean():.2f} (exponencial teria CV 1,00)")
    print(f"Paciência média estimada (MLE com censura): {patience:.0f}s\n")

    # 1) Quantos agentes para 80/20 num intervalo típico de pico, segundo cada modelo
    g = pd.read_csv(gold_path, parse_dates=["interval_start"])
    peak = g[g.interval_start.isin(calls.interval_start.unique())].dropna(subset=["aht_s"])
    peak = peak[peak.agents_active > 0]
    rate = peak.offered.median() * 2  # por hora
    aht = service.mean()
    traffic = rate * aht / 3600
    print(f"Intervalo típico: {rate / 2:.0f} ligações/30 min, carga {traffic:.1f} Erlangs")
    print(f"{'agentes':>7} {'Erlang C':>9} {'sim TMA real':>13} {'sim TMA real + abandono':>24}")
    need = {}
    for n in range(int(traffic) + 1, int(traffic) + 8):
        ec = erlang_c_sl(traffic, n, aht)
        s1 = simulate_mean(calls_per_hour=rate, agents=n, service_times=service, hours=4)
        s2 = simulate_mean(calls_per_hour=rate, agents=n, service_times=service, patience_s=patience, hours=4)
        print(f"{n:>7} {ec:>9.1%} {s1['sl']:>13.1%} {s2['sl']:>14.1%} (ab {s2['abandono']:.1%})")
        for k, v in [("Erlang C", ec), ("Simulação, TMA real", s1["sl"]), ("Simulação, TMA real + abandono", s2["sl"])]:
            if v >= 0.8:
                need.setdefault(k, n)
    print("Mínimo para 80/20: " + " | ".join(f"{k}: {v}" for k, v in need.items()))

    # 2) Qual modelo prevê melhor o SLA que realmente aconteceu?
    # "agentes ativos" = quem atendeu ao menos 1 ligação no intervalo; nem todos ficam disponíveis
    # o tempo todo (pausas, outras tarefas). O fator k (agentes efetivos = k x ativos) é calibrado
    # no 1º semestre e testado no 2º, para não medir o erro nos mesmos dados usados no ajuste.
    def predict(df, k, model):
        out = []
        for r in df.itertuples():
            a = max(1, round(k * r.agents_active))
            if model == "erlang_c":
                out.append(erlang_c_sl(r.offered * r.aht_s / 1800, a, r.aht_s))
            else:
                out.append(simulate_mean(reps=3, calls_per_hour=r.offered * 2, agents=a,
                                         service_times=service, patience_s=patience)["sl"])
        return np.array(out)

    train = peak[peak.interval_start.dt.month <= 6]
    test = peak[peak.interval_start.dt.month > 6]
    grid = np.round(np.arange(0.5, 1.01, 0.05), 2)
    print(f"\nValidação contra o SLA real (treino: {len(train)} intervalos jan-jun | teste: {len(test)} jul-dez)")
    print(f"SLA real médio no teste: {test.service_level.mean():.1%}")
    for model in ["erlang_c", "simulacao"]:
        raw_err = np.abs(predict(test, 1.0, model) - test.service_level).mean()
        k = min(grid, key=lambda k: np.abs(predict(train, k, model) - train.service_level).mean())
        pred = predict(test, k, model)
        peak.loc[test.index, model] = pred
        print(f"  {model:<10} sem calibrar: erro abs {raw_err:.1%} | k={k:.2f} -> erro abs {np.abs(pred - test.service_level).mean():.1%}"
              f" (previsão média {pred.mean():.1%})")
    peak.to_csv("validacao_pico.csv", index=False)
    print("Detalhe em validacao_pico.csv")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/chamadas_pico.csv",
         sys.argv[2] if len(sys.argv) > 2 else "data/demanda_intervalo.csv")
