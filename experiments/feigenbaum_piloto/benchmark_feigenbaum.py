"""Bancada local independente do FeigenbaumIA (#16), em CPU/NumPy."""
from __future__ import annotations

import argparse
import json
import math
import platform
import time
from pathlib import Path

import numpy as np

DELTA = 4.66920160910299
WIDTH = 12
INPUT = 8
MAX_LAYERS = 4
BATCH = 48
SPAWN = 0.72
PRUNE = 0.18
BUDGET = 12_000_000
SEEDS = (101, 202, 303, 404, 505)
ARMS = (("fixa-inicial", 1, None), ("fixa-maxima", MAX_LAYERS, None),
        ("adaptativa-k1", 1, 1.0), ("adaptativa-k2", 1, 2.0),
        ("adaptativa-delta", 1, DELTA), ("adaptativa-k8", 1, 8.0))
PARAM_CAP = (INPUT + 1) * WIDTH + MAX_LAYERS * (WIDTH + 1) * WIDTH + 2 * (WIDTH + 1)


class Layer:
    def __init__(self, w, b, serial):
        self.w, self.b, self.serial = w, b, serial
        self.mw, self.vw = np.zeros_like(w), np.zeros_like(w)
        self.mb, self.vb = np.zeros_like(b), np.zeros_like(b)
        self.step, self.alive, self.entropy = 0, True, None

    @classmethod
    def random(cls, rng, n_in, n_out, serial):
        edge = 1 / math.sqrt(n_in)
        return cls(rng.uniform(-edge, edge, (n_in, n_out)),
                   rng.uniform(-edge, edge, n_out), serial)

    def adam(self, gw, gb):
        self.step += 1
        t = self.step
        for p, m, v, grad in ((self.w, self.mw, self.vw, gw),
                              (self.b, self.mb, self.vb, gb)):
            m *= 0.9
            m += 0.1 * grad
            v *= 0.999
            v += 0.001 * grad**2
            p -= 0.003 * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)


class MLP:
    def __init__(self, seed, depth, divisor):
        rng = np.random.default_rng(seed)
        self.stem = Layer.random(rng, INPUT, WIDTH, -1)
        self.head = Layer.random(rng, WIDTH, 2, -2)
        self.hidden = [Layer.random(rng, WIDTH, WIDTH, i) for i in range(depth)]
        self.divisor = divisor
        self.events = []
        self.pending = {}

    def layers(self):
        return [self.stem, *(l for l in self.hidden if l.alive), self.head]

    def mac_units(self):
        return 3 * BATCH * sum(l.w.size for l in self.layers())

    def total_params(self):
        return sum(l.w.size + l.b.size for l in [self.stem, *self.hidden, self.head])

    def forward(self, x, training=False):
        caches = []
        for l in self.layers():
            z = x @ l.w + l.b
            caches.append((l, x, z))
            x = z if l is self.head else np.maximum(z, 0)
            if training and l.serial >= 0 and self.divisor is not None:
                avg = x.mean(axis=0)
                p = np.exp(avg - avg.max())
                p /= p.sum()
                l.entropy = float(-np.sum(p * np.log(np.maximum(p, 1e-300))) / np.log(WIDTH))
        return x, caches

    def train(self, x, y):
        logits, caches = self.forward(x, training=True)
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        loss = -np.log(np.maximum(probs[np.arange(len(y)), y], 1e-300)).mean()
        probs[np.arange(len(y)), y] -= 1
        grad = probs / len(y)
        for l, x_prev, z in reversed(caches):
            if l is not self.head:
                grad = grad * (z > 0)
            dx = grad @ l.w.T
            gw, gb = x_prev.T @ grad, grad.sum(axis=0)
            l.adam(gw, gb)
            if l.serial in self.pending:
                w0, b0, event = self.pending[l.serial]
                if event["gradiente_l2_primeiro_lote"] is None:
                    event["gradiente_l2_primeiro_lote"] = float(np.linalg.norm(gw))
                distance = float(np.linalg.norm(l.w - w0) + np.linalg.norm(l.b - b0))
                if distance > 0.0:
                    event["primeira_atualizacao_soma_normas_l2"] = distance
                    event["primeira_atualizacao_passo_local"] = l.step
                    del self.pending[l.serial]
            grad = dx
        return float(loss)

    def policy_step(self, step, remaining):
        if self.divisor is None:
            return
        for parent in list(self.hidden):
            if not parent.alive or parent.entropy is None:
                continue
            alive = sum(l.alive for l in self.hidden)
            if parent.entropy < PRUNE and alive > 1:
                parent.alive = False
                self.events.append({"passo": step, "evento": "poda", "id": parent.serial,
                                    "entropia": parent.entropy})
            elif (parent.entropy > SPAWN and len(self.hidden) < MAX_LAYERS
                  and remaining >= self.mac_units() + 3 * BATCH * WIDTH**2):
                child = Layer(parent.w / self.divisor, parent.b / self.divisor, len(self.hidden))
                self.hidden.append(child)
                event = {"passo": step, "evento": "crescimento", "id": child.serial,
                         "pai": parent.serial, "entropia": parent.entropy,
                         "gradiente_l2_primeiro_lote": None,
                         "primeira_atualizacao_soma_normas_l2": None,
                         "primeira_atualizacao_passo_local": None}
                self.events.append(event)
                self.pending[child.serial] = (child.w.copy(), child.b.copy(), event)
        assert self.total_params() <= PARAM_CAP


def dataset(seed, task):
    rng = np.random.default_rng(seed + 10_000)
    x = rng.normal(size=(1536, INPUT))
    if task == "xor":
        y = ((x[:, 0] * x[:, 1] + 0.5 * x[:, 2] * x[:, 3]) > 0).astype(int)
    elif task == "linear":
        y = ((x[:, 0] - 0.6 * x[:, 1] + 0.8 * x[:, 2]) > 0).astype(int)
    else:
        raise ValueError(task)
    # Apenas estatísticas do treino; teste intocado até fim.
    train, test = x[:1152], x[1152:]
    avg, sd = train.mean(axis=0), train.std(axis=0)
    return (train - avg) / sd, y[:1152], (test - avg) / sd, y[1152:]


def run_arm(seed, task, arm, budget):
    name, depth, divisor = arm
    x, y, xt, yt = dataset(seed, task)
    batches = np.random.default_rng(seed + 20_000)
    model = MLP(seed, depth, divisor)
    steps = spent = 0
    started = time.perf_counter()
    while spent + model.mac_units() <= budget:
        indices = batches.integers(len(y), size=BATCH)
        spent += model.mac_units()
        model.train(x[indices], y[indices])
        steps += 1
        if steps % 8 == 0:
            model.policy_step(steps, budget - spent)
    elapsed = time.perf_counter() - started
    if steps == 0:
        raise ValueError("orçamento não permite sequer um lote de treino")
    pred = model.forward(xt)[0].argmax(axis=1)
    acc = (pred == yt)
    balanced = float(np.mean([acc[yt == cls].mean() for cls in (0, 1)]))
    return {"braco": name, "semente": seed, "tarefa": task, "divisor": divisor,
            "acuracia": float(acc.mean()), "acuracia_balanceada": balanced,
            "contagem_teste_por_classe": np.bincount(yt).tolist(), "passos": steps,
            "macs_proxy_treino": spent, "segundos_treino": elapsed,
            "parametros_registrados": model.total_params(),
            "camadas_vivas_finais": sum(l.alive for l in model.hidden),
            "eventos": model.events}


def build_report(seeds, tasks, budget):
    runs = [run_arm(seed, task, arm, budget) for task in tasks for seed in seeds for arm in ARMS]
    summaries, comparisons = [], []
    for task in tasks:
        for name, _, _ in ARMS:
            rs = [r for r in runs if r["tarefa"] == task and r["braco"] == name]
            growth = [e for r in rs for e in r["eventos"] if e["evento"] == "crescimento"]
            summaries.append({"tarefa": task, "braco": name,
                "media_acuracia_balanceada": float(np.mean([r["acuracia_balanceada"] for r in rs])),
                "media_passos": float(np.mean([r["passos"] for r in rs])),
                "crescimentos": len(growth),
                "crescimentos_com_atualizacao": sum(e["primeira_atualizacao_passo_local"] is not None for e in growth)})
            if name != "adaptativa-delta":
                delta = [r for r in runs if r["tarefa"] == task and r["braco"] == "adaptativa-delta"]
                differences = [100 * (d["acuracia_balanceada"] - other["acuracia_balanceada"])
                               for d, other in zip(delta, rs)]
                comparisons.append({"tarefa": task, "comparador": name,
                    "delta_menos_comparador_pp_por_semente": differences,
                    "media_pp": float(np.mean(differences))})
    return {"schema": "poe-feigenbaum-piloto-0.1", "python": platform.python_version(),
            "numpy": np.__version__, "seeds": list(seeds), "tarefas": list(tasks),
            "teto_parametros_registrados": PARAM_CAP, "teto_macs_proxy_treino": budget,
            "macs_proxy_definicao": "3 * tamanho_lote * soma_de_conexoes_lineares_ativas",
            "energia_medida": False, "resumo": summaries,
            "comparacoes_pareadas": comparisons, "rodadas": runs}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--saida", type=Path, default=Path("piloto.json"))
    p.add_argument("--sementes", type=int, nargs="+", default=SEEDS)
    p.add_argument("--tarefas", nargs="+", choices=("xor", "linear"), default=("xor", "linear"))
    p.add_argument("--orcamento", type=int, default=BUDGET)
    args = p.parse_args()
    if any(s < 0 for s in args.sementes) or len(set(args.sementes)) != len(args.sementes):
        p.error("sementes devem ser não-negativas e distintas")
    if len(set(args.tarefas)) != len(args.tarefas) or args.orcamento < 3 * BATCH * (INPUT * WIDTH + MAX_LAYERS * WIDTH**2 + WIDTH * 2):
        p.error("tarefas distintas e orçamento de pelo menos um passo da fixa máxima")
    report = build_report(args.sementes, args.tarefas, args.orcamento)
    with args.saida.open("w", encoding="utf8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    for r in report["resumo"]:
        print(f"{r['tarefa']:6} {r['braco']:17} {r['media_acuracia_balanceada']:7.2%} "
              f"passos={r['media_passos']:6.1f} filhos treinados="
              f"{r['crescimentos_com_atualizacao']}/{r['crescimentos']}")


if __name__ == "__main__":
    main()
