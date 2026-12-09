# Notícias de futebol com PLN

Projeto da disciplina de **Processamento de Linguagem Natural 2026/2** da Universidade Regional de Blumenau (FURB).
Autor: **Henrique Olbrisch Soares**.

O projeto coleta e processa 500 notícias de futebol do portal ge.globo e compara como diferentes representações de texto (BoW, TF-IDF, Word2Vec e BERT) se saem em agrupamento, busca e classificação. Também extrai entidades e relações das notícias e responde perguntas sobre elas com um chatbot e um sistema RAG que sabe quando não responder.

**Pôster digital (Mostra Virtual de PLN):** https://henriqueos12.github.io/PLN/

## Estrutura do repositório

```
scripts/       código, um script por etapa
dados/
  brutos/      notícias coletadas (noticias_ge.csv)
  processados/ notícias pré-processadas e dicionário de dados (dicionario.txt)
resultados/    saídas de cada script, uma pasta por etapa
docs/          pôster digital publicado pelo GitHub Pages
entrega/       respostas escritas da Unidade 3
```

Arquivos com `100` no nome (por exemplo, `dados/brutos/noticias_ge100.csv`) são da base inicial de 100 notícias e ficam guardados para comparação. Os scripts usam os arquivos sem número, da base de 500.

## Tecnologias

Python 3.13, pandas, NumPy, scikit-learn, gensim, NLTK, spaCy, PyTorch, Transformers, Sentence-Transformers, LangGraph, NetworkX, Matplotlib, Plotly, Requests e BeautifulSoup.

| Modelo | Uso | Acesso | Configuração |
|---|---|---|---|
| Jev (`jev-latest`, TypeSafe AI) | rotular as notícias em 10 temas | API (`typesafe-sdk`) | probabilidade por tema com limiar 0,5; nota de 1 a 5 com critérios |
| Qwen2.5-0.5B-Instruct | respostas do chatbot e do RAG | local, CPU, float32 | chatbot: temperatura 0,3, top-p 0,9, até 300 tokens; RAG: sem amostragem, até 120 tokens |
| Qwen2.5-7B-Instruct | respostas do chatbot e do RAG com GPU | local, GPU, 4 bits (nf4) | usado automaticamente quando há GPU; não foi executado neste projeto |
| BERTimbau (`neuralmind/bert-base-portuguese-cased`) | embeddings das notícias | local | média dos tokens, até 256 tokens |
| `paraphrase-multilingual-MiniLM-L12-v2` | embeddings dos trechos do RAG | local | busca híbrida: 70% embeddings + 30% TF-IDF |
| Word2Vec (gensim) | embeddings | treinado na própria base | skip-gram, 100 dimensões, 100 épocas |
| spaCy `pt_core_news_sm` | entidades e dependências | local | modelo padrão |

## Instalação

```bash
python -m venv .venv
```
```bash
.venv/Scripts/python.exe -m pip install pandas numpy scikit-learn gensim nltk spacy torch transformers sentence-transformers langgraph networkx matplotlib plotly joblib typesafe-sdk requests beautifulsoup4 lxml
```
```bash
.venv/Scripts/python.exe -m spacy download pt_core_news_sm
```

No Linux e no macOS, troque `.venv/Scripts/python.exe` por `.venv/bin/python`.

- Na primeira execução, os scripts baixam do Hugging Face os modelos BERTimbau (cerca de 430 MB), MiniLM (cerca de 470 MB) e Qwen 0.5B (cerca de 1 GB). Os dados do NLTK são baixados automaticamente.
- Com GPU (por exemplo, no Google Colab), instale também `accelerate` e `bitsandbytes`: o chatbot e o RAG passam a usar o Qwen 7B em 4 bits.
- O `jev_ge.py` precisa da chave da API na variável de ambiente `TYPESAFE_API_KEY`; se ela não existir, o script pede a chave no terminal. Nunca coloque a chave no repositório.

Versões testadas: Python 3.13.7, pandas 3.0.6, NumPy 2.5.4, scikit-learn 1.9.1, gensim 4.4.0, NLTK 3.10.3, spaCy 3.8.16, PyTorch 2.14.1, Transformers 5.19.0, Sentence-Transformers 6.3.0, LangGraph 1.2.24 e typesafe-sdk 0.7.4.

## Como executar

Rode os scripts a partir da pasta raiz do projeto, por exemplo:

```bash
.venv/Scripts/python.exe scripts/rag_ge.py
```

Cada script lê `dados/processados/noticias_ge_processado.csv` e grava em `resultados/<etapa>/`. A ordem abaixo respeita as dependências entre eles:

| # | Script | O que faz | Saída | Observações |
|---|---|---|---|---|
| 1 | `pln.py` | coleta as notícias do feed de futebol do ge.globo | `dados/brutos/` | substitui a base atual |
| 2 | `processamento.py` | tokenização, stopwords, lematização e stemming | `dados/processados/` | |
| 3 | `bow_tfidf.py` | BoW, TF-IDF e similaridade entre notícias | `resultados/bow_tfidf/` | abre os gráficos no navegador |
| 4 | `clusterizacao.py` | K-Means (k = 10) com TF-IDF e PCA 2D e 3D | `resultados/clusterizacao/` | abre os gráficos no navegador |
| 5 | `word2vec_bert_ge.py` | embeddings Word2Vec e BERTimbau e busca por consulta | `resultados/word2vec_bert/` | interativo; necessário para os passos 6, 7 e 10 |
| 6 | `clusterizacao_representacoes_ge.py` | agrupamento com as 4 representações, k de 2 a 20 | `resultados/clusterizacao_representacoes/` | cerca de 5 minutos em CPU |
| 7 | `busca_representacoes_ge.py` | as mesmas 10 consultas em 6 variações de busca | `resultados/busca_representacoes/` | |
| 8 | `classificacao_tfidf_ge.py` | rotulação manual e classificação com TF-IDF | `resultados/classificacao_tfidf/` | interativo; os resultados guardados são da base de 100 |
| 9 | `jev_ge.py` | rótulos de 10 temas com o Jev | `resultados/jev/` | precisa de `TYPESAFE_API_KEY`; 500 chamadas à API |
| 10 | `classificacao_representacoes_ge.py` | classificadores treinados com os rótulos do Jev, nas 4 representações | `resultados/classificacao_representacoes/` | precisa dos passos 5 e 9 |
| 11 | `parsing_ner_relacoes_ge.py` | dependências, entidades, relações e grafo | `resultados/parsing_ner/` | |
| 12 | `chatbot_rag_ge.py` | chatbot com memória; `--langgraph` usa o LangGraph | `resultados/chatbot/` | interativo |
| 13 | `rag_ge.py` | RAG com limiar de abstenção; `--teste` roda perguntas fixas e `--avaliar` mede a busca | `resultados/rag/` | interativo; a primeira execução cria o índice (cerca de 13 minutos em CPU) |

Cache: se a base de notícias mudar, apague `resultados/chatbot/vetores_word2vec.kv`, `resultados/rag/chunks.csv` e `resultados/rag/embeddings_chunks.npy` para que sejam gerados de novo. O arquivo `resultados/parsing_ner/noticias_ge_parsing.csv.gz` é compactado por causa do limite de 100 MB por arquivo do GitHub.

## Técnicas avançadas utilizadas

| Tecnologia ou abordagem | Utilizada? | Aplicação ou justificativa |
|---|---|---|
| LLMs e modelos de linguagem | Sim | O Jev (TypeSafe AI, via API) rotulou as 500 notícias em 10 temas. O Qwen2.5-0.5B-Instruct, rodando localmente, gera as respostas do chatbot e do RAG. BERTimbau e MiniLM geram os embeddings. |
| Prompt engineering e saídas estruturadas | Sim | As perguntas do Jev devolvem saída estruturada: probabilidade por tema e nota de 1 a 5 com critérios descritos. Os prompts do chatbot e do RAG trazem regras (usar só as notícias, citar a fonte, responder “Não sei com base nos documentos.”). Um prompt com exemplos foi testado e não melhorou. |
| RAG e recuperação de informações | Sim | RAG com trechos de até 400 caracteres, embeddings multilíngues, busca híbrida e um limiar de similaridade que decide quando se abster sem chamar o modelo. O chatbot também recupera notícias para responder. |
| Agentes e integração com ferramentas | Parcial | O LangGraph orquestra o fluxo “recuperar notícias → gerar resposta” com memória por sessão. É um fluxo fixo: não há um agente que decide sozinho quando usar ferramentas. |
| Modelos locais ou quantizados | Sim | Qwen 0,5B, MiniLM, BERTimbau, Word2Vec e spaCy rodam localmente em CPU. A versão do Qwen 7B quantizada em 4 bits está pronta no código para GPU, mas não foi executada por falta de GPU. |
| Processamento multimodal | Não | A base é só de texto; as imagens das notícias não foram coletadas, e as legendas de foto foram tratadas como ruído. |
| Outras técnicas avançadas | Sim | Busca híbrida (palavras exatas + significado), rotulagem fraca (classificadores locais treinados com os rótulos do LLM), extração de relações pela árvore de dependências e calibração de limiar para abstenção. |

## Principais resultados

- **Agrupamento:** o Word2Vec treinado na própria base formou os grupos mais coesos (silhueta 0,190 com k = 15).
- **Busca:** a busca híbrida TF-IDF + Word2Vec teve a melhor precisão no top-5 (0,68) em 10 consultas.
- **Classificação:** com os rótulos do Jev, os classificadores locais chegaram a F1 de cerca de 0,70 e acertaram quase tanto quanto o próprio Jev no gabarito humano.
- **Entidades e relações:** 21.928 entidades e 13.534 relações extraídas.
- **RAG:** o trecho com a resposta ficou entre os 3 primeiros em 8 de 10 perguntas do gabarito. Em 51 perguntas livres, o sistema se absteve corretamente em todas as 13 perguntas fora do assunto, mas acertou só 8 das 32 respostas que estavam na base, por limitação do gerador de 0,5B.

A análise completa está no [pôster](https://henriqueos12.github.io/PLN/) e nas [respostas da Unidade 3](entrega/respostas_unidade3.md).

## Dados

500 notícias de futebol do portal ge.globo, publicadas de 04 a 10/09/2026 e usadas apenas para fins acadêmicos. As colunas estão descritas em `dados/processados/dicionario.txt`.

## Uso de IA generativa

Conforme as instruções do trabalho, foram utilizadas as seguintes ferramentas de IA generativa:

**1. ChatGPT (OpenAI).** Utilizado apenas no início do projeto, para correção de erros, revisão e organização do código. Os prompts dessa etapa não foram registrados e, por isso, não podem ser listados aqui.

**2. Claude (Anthropic), modelo Claude Opus 5.5, via Claude Code (aplicativo desktop).** Utilizado no restante do projeto para:
- organizar o repositório em pastas e adaptar os scripts para a base de 500 notícias;
- diagnosticar e corrigir problemas (HTMLs grandes demais, texto cortado nos gráficos, ruído do NER, arquivo acima do limite de tamanho do GitHub) e auxiliar no envio dos commits;
- analisar os resultados e ajudar a redigir o rascunho deste texto;
- auxiliar na criação do pôster.

Todo o conteúdo foi revisado e ajustado pelo autor. Principais prompts utilizados (transcritos da conversa, com pequenas correções de digitação):
- "primeiro quero que vc leia o meu projeto de pln, entenda-o e guarde na memória o que vc entendeu"
- "esse meu trabalho de pln está meio bagunçado, gostaria que vc organizasse ele em pastas, e obviamente corrigisse as referencias de caminhos no código para os novos caminhos"
- "eu pretendo rodar os fontes novamente e gerar os relatórios do 0, mas eu gostaria de fazer isso com 500 registros ao invés de 100, então quero que mude o meu projeto para 500"
- "gerei os clusters pro 500 tbm quero q veja se veio tudo certinho, pelo que eu vi tanto o 2d e o 3d parecem certos, porém eu não estou conseguindo ler o texto inteiro de cada item"
- "tentei commitar no github e deu esse erro: [...] File resultados/parsing_ner/noticias_ge_parsing.csv is 144.22 MB" / "compacta ele e commita"
- "você dê mais uma última revisada"
