# ITS Adaptativo com DID

Sistema de Tutoria Inteligente (ITS) adaptativo com integração de Identidade Descentralizada (DID) para portabilidade de credenciais acadêmicas.

## Prática adaptativa de Python com CodeBench 1.81

Informe estudante e curso e selecione **Python topic** na barra lateral. Em **Record first submission**, informe o ID estável do exercício e a nota percentual do primeiro envio ao juiz ou selecione **Python error**. Confira os resultados em **Practice**. O controle de adaptação permite solicitar pistas neutras mantendo o histórico.

A aplicação recebe o resultado informado por quem usa a interface. Não executa código estudantil, não consulta o juiz da UFAM nem verifica a autenticidade da nota. A ordem é a de registro no servidor, com desempate pelo ID da linha. Repetições do mesmo exercício no curso, mesmo com nota ou módulo diferentes, devolvem o registro inicial. Registre os resultados na ordem em que ocorreram.

### Contrato da API

Envie um resultado a `POST /student/submissions`.

```json
{"student_id":"demo","course_id":"python","exercise_id":"lista-2-q1","skill_id":"while","grade":100}
```

Para um erro de Python, substitua `"grade":100` por `"python_error":true`. Notas abaixo de 100 contam como erro. O campo `recorded` indica se uma nova linha foi criada. Para ver o efeito da política, registre ao menos dois exercícios distintos do mesmo tema. Não envie execuções de teste ou resultados indeterminados.

Envie a pergunta a `POST /chat`.

```json
{"student_id":"demo","course_id":"python","skill_id":"while","question":"When should my countdown stop?","adaptive":true}
```

A resposta inclui `guidance` com módulo, nível de ajuda, motivo e probabilidade, quando aplicável. O campo `generation` indica se o Ollama respondeu. O chat rejeita o antigo campo `correct` com HTTP 422 e jamais registra exercício. O campo `adaptive=false` fornece o controle neutro. A consulta `GET /student/demo/knowledge?course_id=python` devolve `practice` e `skills` separadamente. O servidor cria a tabela adicional `codebench_first_submissions` na inicialização. Interações antigas, dados portados e credenciais não entram no DKT. A previsão não emite credenciais.

### Módulos e política

| Módulo | Conteúdo |
|---|---|
| introducao | Primeiros passos |
| sequencial | Variáveis, operadores e sequências |
| condicionais | if e else |
| encadeadas | Condicionais com elif |
| while | Repetição condicionada |
| vetores_strings | Listas e strings |
| for | Iteração e contagem |
| matrizes | Matrizes, com ajuda neutra |

O servidor verifica o SHA-256 dos pesos das sementes 42, 43 e 44. Usa a média das probabilidades brutas. Abaixo de 0,40, pede um exemplo guiado. De 0,40 até antes de 0,70, pede rastreio de um valor. A partir de 0,70, pede um caso-limite e uma justificativa. Os limiares são escolhas de engenharia para teste, sem validação pedagógica. O modelo não recebe o ID do exercício nem reconhece sua dificuldade específica.

Menos de dois exercícios no módulo, mudança de módulo, matrizes, assunto desconhecido, modelo indisponível e mensagens fora de escopo geram orientação neutra. Funções, POO e árvores não têm correspondência inequívoca. Matrizes entra no histórico por fazer parte do treino com oito módulos, mas não recebe previsão por falta de cobertura temporal.

### Revisão de pistas

A triagem verifica se o rascunho contém uma solução pronta, se está relacionado ao material recuperado e se apresenta erros conceituais previstos nas regras. Quando retém um rascunho, o tutor o encaminha à fila docente e entrega uma atividade substituta (`generation=review_hint`) ou pede mais contexto. A substituição pode preservar a estratégia do DKT. O professor pode consultar o rascunho depois da entrega.

### Configuração do CodeBench

O repositório inclui o mapa de módulos e os três arquivos de pesos em `data/codebench`. Para usar uma cópia desses arquivos em outro diretório, configure `CODEBENCH_DIR`. Para desligar a adaptação, defina `CODEBENCH_ADAPTATION=false` e reinicie o backend. Os testes estão descritos em [testes.md](testes.md). Os resultados agregados da pesquisa estão disponíveis no [Zenodo](https://doi.org/10.5281/zenodo.25075568).

## Arquitetura

O sistema é composto por 4 camadas principais:

1. **Apresentação** — Interface do aluno e painel do professor
2. **ITS / IA** — Motor tutoral com LLM, RAG, classificador de intenção e Knowledge Tracing
3. **DID** — Identidade descentralizada e credenciais verificáveis
4. **Armazenamento** — Banco de dados relacional e vector store

## Stack Tecnológica

| Componente | Tecnologia |
|------------|-----------|
| Backend / API | Python + FastAPI |
| LLM local | Ollama + LLaMA 3.2 Vision |
| RAG — Embeddings | sentence-transformers |
| RAG — Vector Store | ChromaDB (embutido) |
| RAG — Orquestração | Pipeline próprio em Python |
| Knowledge Tracing | PyTorch — LSTM (Deep Knowledge Tracing) |
| Banco de dados | PostgreSQL |
| Frontend | Streamlit (MVP) |
| DID | did:web + Veramo SDK (roadmap) |
| Containerização | Docker + Docker Compose |

## Estrutura do Projeto

```
its-adaptativo/
├── backend/
│   ├── api/
│   │   ├── routes.py     # Endpoints FastAPI
│   │   └── schemas.py    # Modelos Pydantic
│   ├── tutor/
│   │   ├── pipeline.py   # Orquestrador do pipeline tutoral
│   │   ├── rag.py        # Indexação e retrieval semântico
│   │   ├── classifier.py # Classificador de intenção (few-shot via LLM)
│   │   └── socratic.py   # Construtor de prompts socráticos adaptativos
│   ├── kt/
│   │   ├── model.py      # DKT: DKTModel (LSTM) + DKTInference
│   │   ├── tracker.py    # Prática e registros históricos em fluxos separados
│   │   ├── codebench.py  # Média das 3 redes e política de pistas
│   │   └── train.py      # Script de treino standalone (ASSISTments 2009)
│   ├── did/
│   │   ├── registry.py   # Gerenciamento de DIDs (stub)
│   │   └── credentials.py# Emissão e verificação de VCs (stub)
│   ├── db/
│   │   ├── models.py     # ORM: User, Course, StudentInteraction
│   │   └── session.py    # Sessão SQLAlchemy
│   └── config.py         # Settings via pydantic-settings
├── frontend/
│   └── app.py            # Streamlit: tab Chat + tab Maestria
├── data/
│   ├── course_materials/ # Materiais do curso em Markdown
│   ├── vector_store/     # ChromaDB persistido
│   ├── codebench/       # mapa.json e dkt_42.pt, dkt_43.pt, dkt_44.pt
│   └── dkt_weights.pt   # Artefato legado fora do fluxo da API
├── tests/
├── docker-compose.yml
└── README.md
```

## Pipeline Tutoral (5 etapas)

```
Pergunta do aluno
      ↓
  1. RAG — recupera trechos relevantes do material do curso
      ↓
  2. Classificador de Intenção — detecta: dúvida conceitual /
     pedido de solução / erro de código / fora de escopo
      ↓
  3. DKT CodeBench — prevê nota integral no primeiro envio do próximo exercício
     ou mantém orientação neutra quando não há evidência suficiente
      ↓
  4. Prompt Socrático — monta instrução pedagogicamente calibrada
     (intenção + estratégia de apoio + contexto RAG)
      ↓
  5. LLM (Ollama/LLaMA) + Guardrails — gera resposta + filtra
     soluções diretas
```

## Status atual dos Sprints

| Sprint | Escopo | Status |
|--------|--------|--------|
| S1–S2 | Docker, FastAPI, PostgreSQL, ChromaDB, RAG | ✅ Concluído |
| S3–S4 | Ollama + LLaMA, pipeline socrático v1, Streamlit | ✅ Concluído |
| S5–S6 | Classificador de intenção, prompt socrático v2 | ✅ Concluído |
| **S7–S8** | **DKT: tabela DB, tracker, modelo LSTM, treino** | ✅ **Concluído** |
| S9–S10 | DID: `did:web`, carteira, emissão de VCs | ✅ **Concluído** |
| S11–S16 | Painel professor, testes, calibração, validação | ⬜ Pendente |

## Endpoints disponíveis

| Método | Rota | Descrição |
|--------|------|-----------|
| `GET` | `/health` | Healthcheck |
| `POST` | `/rag/index` | Indexa materiais do curso |
| `POST` | `/rag/search` | Busca semântica |
| `POST` | `/chat` | Chat tutoral (RAG + classificação + DKT) |
| `GET` | `/student/modules` | Oito módulos e nomes para a interface |
| `POST` | `/student/submissions` | Resultado de um exercício identificado |
| `GET` | `/student/{student_id}/knowledge` | Prática de Python e registros legados em campos separados |

## Instalação

### Pré-requisitos

- [Docker + Docker Compose](https://docs.docker.com/get-docker/)
- [Ollama](https://ollama.com/) rodando no host com o modelo baixado:
  ```bash
  ollama pull llama3.2-vision:latest
  ```
- (Opcional, para treinar o DKT) Python 3.12+ com PyTorch

### Passos

1. Clone o repositório e entre na pasta:
   ```bash
   git clone <url-do-repositorio>
   cd its-adaptativo
   ```
2. Crie o arquivo de variáveis de ambiente a partir do exemplo:
   ```bash
   cp .env.example .env
   ```
   Ajuste os valores se necessário (credenciais do PostgreSQL, URL do Ollama, modelo etc.).
3. Suba a stack:
   ```bash
   docker compose up --build
   ```
4. Indexe os materiais do curso (primeira execução):
   ```bash
   curl -X POST http://localhost:8000/rag/index
   ```

### Instalação local sem Docker (opcional)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate | Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu  # CPU-only
uvicorn backend.main:app --reload
```

Nesse caso, ajuste no `.env` os caminhos (`CHROMA_PATH`, `COURSE_MATERIALS_PATH`) e a `DATABASE_URL` para apontar a um PostgreSQL local.

## Como executar

### Sistema completo (Docker)

```bash
docker compose up --build
```

- API: http://localhost:8000  
- Docs: http://localhost:8000/docs  
- Frontend: http://localhost:8501  

### Experimento histórico ASSISTments fora do fluxo da aplicação

Executar na pasta `its-adaptativo`, usando o Python local com PyTorch e scikit-learn:

```powershell
E:/Python313/python.exe -B -m backend.kt.experiment --output-dir ../revisoes/novo-experimento-dkt --split-seed 42 --train-seed 42 --epochs 200 --patience 20 --threads 4
```

Use uma pasta nova para cada experimento. O comando recusa sobrescrever uma execução existente e salva os novos pesos nessa pasta, preservando os pesos usados pela API. `--prepare-only` grava/verifica apenas a partição.

O protocolo divide alunos em treino/validação/teste (70/15/15), preserva seus IDs e ordena as interações por `order_id`. O vocabulário é derivado somente dos prefixos de treino; o comando interrompe se houver habilidades desconhecidas nas demais partições. A semente da partição (`--split-seed`) é independente da inicialização/ordem de lotes (`--train-seed`). Para repetir inicializações, mantenha split-seed e varie somente train-seed em outra pasta.

As duas variantes partem dos mesmos pesos iniciais e da mesma ordem de lotes. Compartilham dropout 0,5, AdamW, arquitetura e seleção por AUC; somente os pesos dos termos de reconstrução e suavização variam: BCE `(0, 0, 0)` versus DKT+ `(0,10; 0,003; 3,0)`. Esses valores são os candidatos iniciais do projeto, não uma configuração ótima demonstrada. O scheduler continua usando BCE de validação nas duas variantes. A máscara dos regularizadores inclui todos os eventos reais, inclusive o último; a BCE preditiva considera somente passos com alvo seguinte.

Artefatos: `split.json` (IDs, auditoria, vocabulário e hashes), `protocol.json` (plano registrado antes dos treinos), `bce/` e `dkt_plus/` (configuração, histórico por época, checkpoint e resultado), `comparison.json` (comparação pareada). A execução usa CPU e algoritmos determinísticos; a reprodução exige também os mesmos dados, código e ambiente. O teste reservado não é avaliado. Um par de treinamentos é uma comparação exploratória de validação; não demonstra significância ou generalização no teste.

```powershell
E:/Python313/python.exe -B -m tests.test_dkt_protocol
E:/Python313/python.exe -B -m tests.test_dkt_evaluation
```

### Re-treinar o DKT pelo roteiro legado (standalone)

```powershell
# Requer: data/skill_builder_data_corrected.csv (ASSISTments 2009)
cd "e:\Projetos\Projeto Mestrado\its-adaptativo"
E:\Python313\python.exe -m backend.kt.train
```

Gera ou sobrescreve `data/dkt_weights.pt` e `data/dkt_skill_map.json`. Esse roteiro legado usa a partição 80/20 reconstruída; para os novos experimentos controlados, use `backend.kt.experiment` acima.

### Testes

```powershell
.\tests\smoke_test.ps1
```

## Modelo DKT — avaliação reproduzida em 02/09/2026

Checkpoint atual: época 13, LSTM com 200 unidades, uma camada, dropout 0,5 e seleção por AUC.
ASSISTments 2009–2010: 4.009 estudantes, 101 habilidades. Validação reconstruída com shuffle por estudante (semente 42), partição 80/20 e limite de 200 interações: 802 estudantes e 39.903 predições válidas.

| Métrica | Valor |
|---|---:|
| BCE por predição válida | 0,5482 |
| BCE legada (média por lote) | 0,5502 |
| AUC | 0,7634 |
| Acurácia | 0,7267 |
| Precisão | 0,7381 |
| Recall | 0,8862 |

Limiar 0,5 para acurácia, precisão e recall. O alvo AUC ≥ 0,80 não foi atingido. O treino inicial de 200 épocas/época ótima 11 é histórico e não corresponde aos pesos atuais. A semente e a partição original não constam do checkpoint; a reconstrução reproduziu as métricas armazenadas. Não é avaliação em teste independente nem validação pedagógica com estudantes de Python.

```powershell
E:/Python313/python.exe -B -m backend.kt.train --eval-only --report-json ../revisoes/2026-09-02-itens-8-12/dkt-avaliacao.json
E:/Python313/python.exe -B -m tests.test_dkt_evaluation
```

O relatório inclui hashes do dataset/checkpoint/validação, versões, protocolo e métricas. A correção de agregação da BCE não altera os pesos. O código atual inclui outros regularizadores, mas os metadados antigos não permitem recuperar todos os parâmetros efetivamente utilizados no treino.

## Comparação controlada BCE versus DKT+ — 02/09/2026

Nova partição 70/15/15 por aluno (2.806/601/602), split_seed=42 e train_seed=42, com 100 habilidades presentes nos prefixos usados. Teste reservado não avaliado; pesos da API preservados. As sementes controlam processos independentes apesar de usarem o mesmo valor neste primeiro par.

| Variante | Melhor época | AUC de validação | BCE de validação |
|---|---:|---:|---:|
| bce | 16 | 0.751566 | 0.553470 |
| dkt_plus | 28 | 0.753620 | 0.553817 |

Diferença DKT+ menos BCE: +0.002053. Uma semente, sem conclusão de significância ou generalização. A AUC histórica 0,7634 pertence a outra partição e não é referência diretamente comparável. A pasta `../revisoes/2026-09-02-dkt-bce-vs-plus/` contém relatório, curvas, partição, configurações, checkpoints e históricos completos.

## Repetição em três sementes — 02/09/2026

Sementes de treinamento 42, 43 e 44; partição por aluno fixa (split_seed=42). Quatro novos treinos completam seis execuções, sem avaliar o teste reservado ou substituir os pesos da API.

| Semente | AUC BCE | AUC DKT+ | Diferença DKT+ − BCE |
|---|---:|---:|---:|
| 42 | 0.751566 | 0.753620 | +0.002053 |
| 43 | 0.752487 | 0.753340 | +0.000854 |
| 44 | 0.751606 | 0.754224 | +0.002618 |

AUC média ± desvio-padrão amostral: BCE **0.751886 ± 0.000520**; DKT+ **0.753728 ± 0.000452**. Diferença pareada média **+0.001842**. Três sementes descrevem variação de treinamento numa única validação; não demonstram significância ou desempenho em teste. Relatório, logs e artefatos em `../revisoes/2026-09-02-dkt-tres-sementes/`.

## Busca local no DKT+ — 02/09/2026

Seis novos treinos com três sementes e partição fixa: dropout 0,2 ou taxa de aprendizado 0,0003, alterados separadamente. Comparação com DKT+ de referência (dropout 0,5; lr 0,001). A combinação simultânea não foi testada.

O dropout comparado é aplicado por `nn.Dropout` à saída da LSTM, antes da camada linear. Com uma única camada recorrente, o dropout interno de `nn.LSTM` é zero; o módulo de saída permanece ativo em treino e é desativado em avaliação. O código arquivado e os hashes dos ensaios confirmam essa configuração; a auditoria está em `../revisoes/2026-11-11-auditoria-dirigida/tecnica/`.

| Configuração | AUC semente 42 | AUC semente 43 | AUC semente 44 | AUC média ± DP | Diferença média para referência |
|---|---:|---:|---:|---:|---:|
| DKT+ referência | 0.753620 | 0.753340 | 0.754224 | 0.753728 ± 0.000452 | +0.000000 |
| Dropout 0,2 | 0.753822 | 0.753162 | 0.753047 | 0.753344 ± 0.000418 | -0.000384 |
| Taxa 0,0003 | 0.750950 | 0.748775 | 0.750271 | 0.749999 ± 0.001113 | -0.003729 |

Selecionada pela AUC média: **DKT+ referência**. Resultado de seleção em validação, sujeito a otimismo; teste reservado não avaliado e pesos da API preservados. Configurações, logs, gráficos e relatório em `../revisoes/2026-09-02-dkt-hiperparametros/`.

## Avaliação final no teste reservado — 27/09/2026

Após congelar a configuração DKT+ de referência, os checkpoints das sementes 42, 43 e 44 foram avaliados uma única vez no teste reservado, sem retreinamento ou ajuste posterior. Em 602 estudantes e 31.512 predições válidas, a AUC média foi **0.763696 ± 0.000414**. Resultados, hashes e script de reprodução estão em `../revisoes/2026-09-27-dkt-teste-reservado/`. O teste não deve ser reutilizado para ajuste; o resultado não demonstra eficácia pedagógica nem transferência para Python.

## Arquitetura verificada em 02/09/2026

Streamlit e FastAPI comunicam-se por HTTP/JSON na rede Docker; o navegador usa HTTP/WebSocket com Streamlit. O ChromaDB é embutido no processo do backend e persiste em volume. PostgreSQL é um container separado. Ollama roda no host, acessado por `host.docker.internal:11434`, com o modelo `llama3.2-vision:latest` definido em `OLLAMA_MODEL` no `.env` (recriar o container para aplicar mudanças no `.env`).

A imagem antiga não tinha `cryptography`; a versão 50.0.1 foi instalada no container e a assinatura foi verificada. A instalação persiste nesse container, mas a imagem antiga precisa ser reconstruída a partir do requirements.txt antes de recriá-lo.

A camada DID é um módulo Python local; não há gRPC, DIDComm, IPFS, carteira externa ou resolução remota de emissores. O documento DID é exposto em `/did/document`; `/.well-known/did.json` ainda não é servido. A importação exige prova válida com a chave local, emissor e método reconhecidos e correspondência do sujeito/`studentId` com o estudante de destino. Curso e habilidades são validados antes da persistência; documentos sem prova ou com assinatura inválida são rejeitados com HTTP 422. Snapshots antigos com `verified=false` permanecem armazenados, mas não alimentam as consultas de domínio nem a exportação do estado. Emissores externos não são aceitos até existir resolução e política de confiança. HTTP local e ausência de autenticação/autorização continuam sendo limitações; TLS e controle de acesso são requisitos para uma implantação externa.

Regressão isolada da importação: `python -B -m unittest discover -s tests -p test_portability_security.py -v`. Os testes usam SQLite em memória e chaves Ed25519 efêmeras, sem banco ou chave da instância.

## Licença

A definir.
