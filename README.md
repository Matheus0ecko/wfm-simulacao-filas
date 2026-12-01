# WFM: simulação de filas × Erlang C × realidade

O Erlang C supõe atendimento exponencial, nenhum abandono e agentes 100% disponíveis. Este projeto mede **quanto isso erra numa operação real** e calibra um modelo melhor. Usa **65 mil ligações reais** do horário de pico (dias úteis, 10h às 12h) de um call center bancário em 1999.

Os dados vêm do [wfm-databricks-pipeline](https://github.com/Matheus0ecko/wfm-databricks-pipeline), em `data/chamadas_pico.csv` e `data/demanda_intervalo.csv`. A fonte é o Technion SEE Lab, *Anonymous Bank*.

## O que os dados mostram

| Medida | Valor real |
|---|---|
| Abandono no pico | 19,2% |
| TMA médio / mediano | 206 s / 126 s |
| Coeficiente de variação do TMA | **1,42**; o exponencial suposto pelo Erlang C tem 1,00 |
| Paciência média do cliente (MLE com censura) | 415 s |
| SLA 80/20 real médio no pico | 36,5% |

A **paciência** é estimada por máxima verossimilhança com censura. Quem abandonou revela a própria paciência; quem foi atendido só mostra que esperaria mais do que esperou. O estimador é `tempo total de espera / nº de abandonos`.

## Quantos agentes para 80/20? (intervalo típico: 64 ligações/30 min, 7,3 Erlangs)

| Modelo | Mínimo de agentes |
|---|---|
| Erlang C | 11 |
| Simulação com TMA real (bootstrap) | 11 |
| Simulação com TMA real + abandono | 10 |

## Qual modelo prevê o SLA que realmente aconteceu?

O fator `k` (agentes efetivos = k × agentes ativos) é calibrado em **jan-jun** e testado em **jul-dez** (516 intervalos, SLA real médio de 40,2%):

| Modelo | Erro absoluto sem calibrar | k calibrado | Erro absoluto calibrado |
|---|---|---|---|
| Erlang C | 23,4 p.p. | 0,80 | 17,7 p.p. |
| Simulação (TMA real + abandono) | 39,1 p.p. | 0,65 | **15,6 p.p.** |

**Leitura:**
- Sem calibrar, os dois modelos são otimistas demais.
- Depois de calibrada, a simulação é o modelo **mais preciso**. Ela indica que só cerca de **65% dos agentes ativos estavam de fato disponíveis** para a fila, o que mostra o shrinkage real da operação.
- Dimensionar com Erlang C e com um shrinkage "de mercado" teria subestimado a necessidade de pessoal.

## Como funciona

Em uma fila FIFO, cada cliente é atendido pelo agente que fica livre primeiro. Basta um *heap* com o próximo horário livre de cada agente: é uma simulação exata e rápida. Cada intervalo tem 30 min de aquecimento, para a fila não começar artificialmente vazia, e 3 replicações.

## Rodar

```bash
pip install -r requirements.txt
python main.py           # cerca de 1-2 min
python -m unittest -v
```
