# Manutenção e critérios de contribuição — FeigenbaumIA

Proposta para revisão. Este documento descreve como trabalhar no projeto; não altera permissões no GitHub, não substitui as regras da plataforma e não anuncia implantação.

## Quem faz o quê

- A titularidade, os acessos administrativos e a gestão de segredos permanecem com o responsável pela conta.
- A manutenção delegada cobre inventário, documentação, triagem técnica, experimentos, branches de trabalho e propostas de mudança por pull request nos repositórios PoE. A permissão concedida pela plataforma não amplia o escopo. Repositórios escolares ficam fora; quando o vínculo de outro repositório com PoE não estiver claro, não usar acesso de escrita nele.
- Uma contribuição só deve entrar na branch principal depois de revisão do diff e dos testes aplicáveis. Mudanças em regras de acesso, publicação de dados privados, segredos e operações de produção não fazem parte dessa delegação rotineira. Não usar push forçado nem remover histórico para esconder erro.
- Qualquer pessoa pode apresentar um contraexemplo reproduzível. A pessoa que abriu uma proposta não é, só por isso, sua revisora independente. Um relatório de falha deve incluir ambiente, comando, resultado observado e resultado esperado, sem dados pessoais ou credenciais.

## Primeira trilha: PR #16, sem antecipar o merge

1. Fixar o commit de referência e validar os arquivos de CI. Separar a revisão de diagnósticos da avaliação do modelo.
2. Testar que uma camada recém-criada não é podada antes de sua primeira leitura de entropia; testar o próprio limite e o caso imediatamente abaixo. Testar também que uma passagem de avaliação não altera a idade ou a entropia usadas pela política de treino.
3. Comparar topologia fixa e dinâmica com sementes registradas, dados idênticos e orçamentos comparáveis de capacidade e computação. Publicar falhas junto com resultados favoráveis. Não chamar duração, contagem de operações ou consumo estimado de energia medida.
4. Distinguir o que foi reproduzido no mapa logístico do que é hipótese sobre redes neurais. Não usar a constante de Feigenbaum como certificado de desempenho de uma arquitetura.

Referências: [PR #16](https://github.com/armazen-nft/FeigenbaumIA/pull/16) e [bancada pública](https://proofofenergy.blogspot.com/2026/12/feigenbaumia-seis-bifurcacoes.html). Este PR de documentação não corrige nem incorpora o PR #16.
