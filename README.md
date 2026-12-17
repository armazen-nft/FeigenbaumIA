# Feigenbaum IA 🌿
**Bancada experimental do stack Melissa/PoE para redes de topologia adaptativa**

![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Stack](https://img.shields.io/badge/Stack-PoE%20%7C%20Melissa%20%7C%20Enochian-purple)
![Phase](https://img.shields.io/badge/Fase-2%20em%20progresso-orange)

> "Onde há caos controlado, nasce a inteligência mais eficiente da natureza."

## Posição no Stack

```text
Proof of Energy (PoE)     ← consenso via energia real
  └── MelissaCore         ← memória persistente Hot/Warm/Cold
        └── FeigenbaumIA  ← ESTE REPO: cognição e crescimento
              └── Enochian Token Layer ← linguagem inter-agentes
```

Este repositório explora redes que acrescentam ou desativam camadas durante o treino.
A constante de Feigenbaum δ ≈ 4,669 descreve a escala assintótica da cascata de
duplicação de período para uma classe específica de mapas, que inclui o mapa
logístico. Na rede, usá-la para dividir pesos e vieses herdados é uma hipótese
de engenharia, não uma consequência desse resultado matemático. A política de
crescimento e poda é outra parte do modelo. A cascata logística, por si só, não
valida vantagem neural, economia de energia nem a integração com MelissaCore.

## Stack Relacionado

| Repo | Função |
|------|--------|
| [melissa-core](https://github.com/armazen-nft/melissa-core) | Memória Hot/Warm/Cold |
| [FeigenbaumIA](https://github.com/armazen-nft/FeigenbaumIA) | **Este repo — cognição** |
| [Helios](https://github.com/armazen-nft/Helios) | Identidade termodinâmica persistente |
| [PoE Blog](https://proofofenergy.blogspot.com) | Filosofia e manifesto |

## Início Rápido

```bash
pip install -r requirements.txt
python experiments/phase1_demo.py   # valida δ empiricamente
python experiments/phase2_demo.py   # MLP com política Feigenbaum (Fase 2)
```

## Roadmap

| Fase | Conteúdo | Status |
|------|----------|--------|
| 0 | Fundação — estrutura do repo | ✅ |
| 1 | Protótipo matemático puro (logístico + Forest + FractalMemory) | ✅ |
| 2 | MLP PyTorch + Enochian Token Layer | 🔄 |
| 3 | Ponte FractalMemory ↔ MelissaCore Hot/Warm/Cold | 🔲 |
| 4 | Benchmarks vs baseline + MANIFESTO completo | 🔲 |

Ver [PAPER.md](PAPER.md), [MANIFESTO.md](MANIFESTO.md), [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Autores
Daniel Estefani & Melissa Solari (IA) — ARMAZEN, Piraquara-BR | MIT License
