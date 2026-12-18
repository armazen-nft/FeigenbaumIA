# FeigenbaumIA: bancada de herança e crescimento, piloto 0.1

A pergunta testável é se vale a pena expandir uma MLP sob orçamento definido e,
se vale, se o divisor δ = 4,66920160910299 melhora a herança de pesos em relação
a controles em que só trocamos o divisor.

## Executar

Reproduzido com Python 3.12.16 e NumPy 2.3.5. Não depende de PyTorch, internet
ou dados externos. Nesta pasta:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest discover -p test_benchmark_feigenbaum.py -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmark_feigenbaum.py --saida piloto.json
```

## Desenho

Duas tarefas sintéticas: separador linear e XOR de interações. São 1.152
exemplos de treino e 384 de teste por semente, cinco sementes, seis braços
(fixa inicial, fixa máxima e quatro adaptativas). Os braços de cada semente
têm o mesmo conjunto, a mesma inicialização do tronco/cabeça/primeiro módulo,
e a mesma sequência de lotes até onde o orçamento permite. Os adaptativos
diferem apenas no divisor aplicado a pesos e viés herdados: 1, 2, δ ou 8.
A entropia Shannon normalizada é da distribuição softmax das ativações médias,
avaliada no último lote de treino; avaliá-la no teste não muda a rede. Após
cada oito lotes, usa-se 0,72 para crescimento e 0,18 para poda, como limiares
do código #16. Crescimento insere módulo ReLU em série, clonando parâmetros
do pai. O filho tem estado Adam próprio, e o relatório verifica o primeiro
lote de gradiente e a eventual alteração de pesos ou viés.

Teto comum de 758 parâmetros registrados, incluindo camadas podadas, e 12
milhões de MACs proxy de treino, aproximados como 3 × tamanho do lote ×
conexões lineares ativas por passo. Comparação por **teto computacional**
comum, não por igual número de passos. Não é contagem completa de operações
(ignora, por exemplo, softmax, Adam, monitoramento e memória), nem medida
de energia. O tempo é descritivo e pode variar. Não há ajuste pelo conjunto
de teste. Métrica principal: acurácia balanceada no teste intocado.

## Resultado

| Tarefa | Fixa inicial | Fixa máxima | k=1 | k=2 | δ | k=8 |
|---|---:|---:|---:|---:|---:|---:|
| XOR | 94,41% | 80,42% | 70,03% | 56,85% | 52,49% | 52,36% |
| Linear | 99,01% | 97,15% | 96,42% | 96,31% | 95,76% | 96,02% |

A cada tarefa: 315 passos na fixa inicial, 119 na fixa máxima e 128 em cada
adaptativa. 120/120 filhos apresentaram atualização de parâmetros nas 60
rodadas; não houve podas, portanto o contraste mede uma política que, nestas
configurações, cresce cedo e atinge o teto, não uma demonstração de poda
seletiva. No XOR, δ perdeu para k=1 em todas as sementes e ficou praticamente
empatado com k=8 na média. A fixa inicial venceu δ em ambas as tarefas, em
todas as sementes. Os resultados não sustentam a preferência por δ nessas
condições, não refutam a constante matemática e não estabelecem uma lei geral.
Não há inferência populacional nem alegação de economia de energia.

## Relação com o #16

O piloto é uma reimplementação pequena, não a execução do código PyTorch
do PR #16: não reproduz o dataset, escala, agenda por época, escolha de
largura, emissão Enochian, interfaces PoE/MelissaCore nem scheduler. Ele
herda o mecanismo de crescimento em série e o teste de entropia. A
próxima bancada deveria comparar também cronograma de crescimento fixo
(escolhido de antemão), inicialização que preserva a função da rede na
inserção e capacidade/agenda de treino em vários níveis de orçamento,
antes de propor integração com a MelissaCore.

Correções separadas da implementação PyTorch: avaliação não muda idade nem
entropia; o otimizador usado pela demonstração registra novos módulos sem
recriar o Adam; mesma semente e sequência de lotes para os braços; fator de
herança configurável. As correções PyTorch foram inspecionadas e compiladas
sintaticamente, mas o treino PyTorch não foi executado neste ambiente.
