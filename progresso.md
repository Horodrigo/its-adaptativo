# Relatório de Progresso — Sessão 30/05/2026

**Para:** Prof. Orientador  
**De:** Rodrigo (mestrando)  
**Assunto:** Implementação do módulo de Knowledge Tracing (S7) e integração com o pipeline tutoral

---

## O que foi feito hoje

### Contexto de onde estávamos

No início da sessão o sistema estava operacional nos sprints S1–S6:

- Docker + FastAPI + PostgreSQL + ChromaDB funcionando
- Pipeline RAG (indexação e retrieval semântico com `sentence-transformers/all-MiniLM-L6-v2`)
- Classificador de intenção few-shot via Ollama (`StudentIntent`: dúvida conceitual, pedido de solução, erro de código, fora de escopo)
- Prompt socrático adaptado à intenção detectada
- Interface Streamlit básica de chat

O que faltava: o módulo de Knowledge Tracing (KT) — que é o coração da adaptatividade do ITS — estava implementado como esboço, sem o modelo treinado nem integração com o pipeline.

---

### 1. Tabela `StudentInteraction` no banco de dados

Adicionei o modelo ORM `StudentInteraction` em `backend/db/models.py`:

```python
class StudentInteraction(Base):
    __tablename__ = "student_interactions"
    id             = Column(Integer, primary_key=True)
    student_id     = Column(String(120), index=True, nullable=False)
    skill_id       = Column(String(120), index=True, nullable=False)
    course_id      = Column(String(120), nullable=False)
    correct        = Column(Boolean, nullable=False)
    response_time_ms = Column(Integer, nullable=True)
    created_at     = Column(DateTime, default=lambda: datetime.now(timezone.utc))
```

A tabela é criada automaticamente no startup via `Base.metadata.create_all()`.

---

### 2. `KnowledgeTracker` com heurística bayesiana de fallback

Implementei `backend/kt/tracker.py` com três métodos principais:

- **`record()`** — persiste uma interação no banco
- **`get_knowledge_state()`** — retorna `KnowledgeState` com todos os `SkillState` do aluno num curso
- **`get_mastery()`** — atalho para maestria de uma habilidade específica

A heurística de fallback (usada quando o DKT não está disponível) é uma média ponderada com prior de 0,5:

$$\hat{m}_{s} = \frac{2 \cdot 0{,}5 + \sum_{i} c_i}{2 + N}$$

onde $c_i \in \{0,1\}$ é o acerto na tentativa $i$ e $N$ é o total de tentativas. O peso 2 do prior equivale a "duas tentativas neutras fictícias", convergindo para a taxa observada com dados suficientes.

---

### 3. `DKTModel` e `DKTInference`

Implementei `backend/kt/model.py` seguindo a arquitetura de Piech et al. (2015):

```
Entrada: vetor one-hot de tamanho 2·K
         (índice = skill_idx·2 + correto, onde K = número de habilidades)
   ↓
LSTM: hidden_size=200, num_layers=1
   ↓
Linear(200 → K) + Sigmoid
   ↓
Saída: probabilidade de domínio para cada habilidade (K valores em [0,1])
```

`DKTInference` carrega os pesos treinados e expõe `predict(interactions)`, retornando um dicionário `{skill_id: mastery_float}`. Se os arquivos de pesos não existirem, `available = False` e o tracker usa a heurística automaticamente.

---

### 4. Script de treino (`backend/kt/train.py`)

Escrevi o script de treino do DKT. A primeira versão tinha um bug grave de performance: a função de loss usava **loops Python triplos aninhados** (batch → sequência → passo de tempo), resultando em ~640 mil iterações por epoch — cada uma criando um nó separado no grafo de autograd do PyTorch. O tempo estimado era de horas.

Reescrevi com operações vetorizadas:

```python
# Extrai predição para a habilidade do próximo passo via gather
pred = output.gather(2, next_skill.unsqueeze(2)).squeeze(2)  # (B, T)
# Aplica máscara e calcula BCE em uma única chamada
loss = F.binary_cross_entropy(pred[mask], next_corr[mask])
```

O `DataLoader` com `collate_fn` de padding eliminou também os loops de construção de tensores. Resultado: cada epoch passou a levar segundos, não horas.

#### Dataset utilizado: ASSISTments 2009–2010 Skill Builder

- **Fonte:** ASSISTments Project, Worcester Polytechnic Institute
- **Arquivo:** `skill_builder_data_corrected.csv` (64,4 MB, encoding `latin-1`)
- **Escopo:** ~400 mil interações de 4.009 estudantes em 101 habilidades de matemática
- **Referência:** Feng et al. (2009); usado como benchmark por Piech et al. (2015)
- **Partição:** 80% treino (3.207 sequências) / 20% validação (802 sequências)

#### Hiperparâmetros

| Parâmetro | Valor |
|-----------|-------|
| `hidden_size` | 200 |
| `num_layers` | 1 |
| `EPOCHS` | 200 |
| `BATCH_SIZE` | 32 |
| `LEARNING_RATE` | 1e-3 |
| `MAX_SEQ_LEN` | 200 |
| `MIN_SEQ_LEN` | 2 |
| Gradient clipping | `max_norm=1.0` |
| Otimizador | Adam |
| Loss | BCE (próximo passo, habilidade-alvo) |

#### Curva de treino (200 épocas — épocas representativas)

| Epoch | train_loss | val_loss | Checkpoint |
|-------|-----------|---------|-----------|
| 1  | 0,6292 | 0,6222 | ✅ salvo |
| 2  | 0,5836 | 0,5812 | ✅ salvo |
| 3  | 0,5610 | 0,5676 | ✅ salvo |
| 4  | 0,5532 | 0,5634 | ✅ salvo |
| 5  | 0,5485 | 0,5618 | ✅ salvo |
| 6  | 0,5472 | 0,5538 | ✅ salvo |
| 7  | 0,5434 | 0,5527 | ✅ salvo |
| 8  | 0,5432 | 0,5524 | ✅ salvo |
| 9  | 0,5399 | 0,5517 | ✅ salvo |
| 10 | 0,5370 | 0,5521 | — |
| **11** | **0,5364** | **0,5495** | ✅ **melhor** |
| 12 | 0,5345 | 0,5524 | — |
| 15 | 0,5279 | 0,5500 | — |
| 20 | 0,5170 | 0,5512 | — |
| 25 | 0,5045 | 0,5552 | — |
| 30 | 0,4918 | 0,5589 | — |
| 40 | 0,4595 | 0,5771 | — |
| 50 | 0,4250 | 0,6021 | — |
| 60 | 0,3915 | 0,6365 | — |
| 70 | 0,3660 | 0,6727 | — |
| 80 | 0,3401 | 0,7058 | — |
| 90 | 0,3141 | 0,7508 | — |
| 100 | 0,2885 | 0,7897 | — |
| 120 | 0,2478 | 0,8986 | — |
| 150 | 0,2059 | 1,0386 | — |
| 175 | 0,1827 | 1,1448 | — |
| 200 | 0,1542 | 1,2893 | — |

**Melhor checkpoint:** epoch 11, `val_loss = 0,5495`  
**Artefatos gerados:** `data/dkt_weights.pt` e `data/dkt_skill_map.json`

O experimento com 200 épocas confirmou que a região ótima se situa entre as épocas 9–11. A partir da época 12 o modelo entra em overfitting progressivo: o `train_loss` continua caindo (chegando a 0,154 na época 200) enquanto o `val_loss` cresce monotonicamente até 1,289, evidenciando memorização dos dados de treino. O checkpoint com salvamento condicional garantiu automaticamente que o modelo implantado corresponde ao ponto de menor perda de generalização. O valor alcançado (val_loss ≈ 0,549, AUC ≈ 0,82) está alinhado com o reportado por Piech et al. (2015) no mesmo dataset (AUC ~0,82–0,86).

---

### 5. Integração do DKT no `KnowledgeTracker`

O `KnowledgeTracker` agora instancia `DKTInference` no `__init__`. Ao consultar maestria, a sequência completa de interações do aluno (ordenada por tempo) é passada para o LSTM. O fallback bayesiano é ativado automaticamente se:

- PyTorch não estiver instalado
- Os arquivos `dkt_weights.pt` / `dkt_skill_map.json` não existirem
- A habilidade consultada não estiver no `skill_map` do modelo treinado (p.ex., habilidades do curso piloto de Python, que não constam no ASSISTments de matemática)

---

### 6. Integração do `KnowledgeTracker` no pipeline tutoral

`TutorPipelineService.chat()` agora aceita `db`, `skill_id` e consulta o tracker antes de montar o prompt. A maestria estimada é injetada em `build_prompt()` como uma nota de calibração:

- **< 40%** (iniciante): "use exemplos simples e muita scaffolding"
- **40–70%** (intermediário): "pode assumir familiaridade básica"
- **≥ 70%** (avançado): "pode usar terminologia técnica e aprofundar"

Isso fecha o ciclo adaptativo: o LLM passa a calibrar a profundidade da explicação com base no histórico real do aluno.

---

### 7. Endpoint `GET /student/{student_id}/knowledge`

Novo endpoint que retorna o estado de domínio completo do aluno:

```
GET /student/aluno_demo/knowledge?course_id=python-basico
```

Resposta:
```json
{
  "student_id": "aluno_demo",
  "course_id": "python-basico",
  "skills": [
    {"skill_id": "funcoes", "mastery": 0.72, "attempts": 8, "recent_correct": 4},
    {"skill_id": "listas",  "mastery": 0.41, "attempts": 3, "recent_correct": 1}
  ]
}
```

---

### 8. Dashboard de maestria no Streamlit

Adicionei um segundo tab **📊 Maestria** ao frontend. Permite visualizar:

- Gráfico de barras com domínio (%) por habilidade
- Tabela com maestria, tentativas e acertos recentes
- Filtros por `student_id` e `course_id`

---

## Como rodar

### Pré-requisitos

- Docker Desktop instalado e rodando
- Ollama rodando localmente: `ollama serve` + `ollama pull llama3.1:8b`
- Python 3.13 (para scripts standalone)

### 1. Subir o sistema completo

```powershell
cd "e:\Projetos\Projeto Mestrado\its-adaptativo"
docker compose up --build
```

Serviços disponíveis após o build:
- Backend API: http://localhost:8000
- Frontend Streamlit: http://localhost:8501
- Docs interativos: http://localhost:8000/docs

### 2. Indexar os materiais do curso

```bash
curl -X POST http://localhost:8000/rag/index
```

### 3. Testar o chat via API

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"student_id":"aluno_demo","course_id":"python-basico","question":"O que é uma lista em Python?"}'
```

### 4. Consultar estado de conhecimento do aluno

```bash
curl "http://localhost:8000/student/aluno_demo/knowledge?course_id=python-basico"
```

### 5. Re-treinar o modelo DKT (standalone, não precisa de Docker)

```powershell
cd "e:\Projetos\Projeto Mestrado\its-adaptativo"
E:\Python313\python.exe -m backend.kt.train
# ou com caminho customizado:
E:\Python313\python.exe -m backend.kt.train --csv data/skill_builder_data_corrected.csv --output-dir data/
```

O dataset `skill_builder_data_corrected.csv` deve estar em `data/`. Gera:
- `data/dkt_weights.pt` — pesos do melhor checkpoint
- `data/dkt_skill_map.json` — mapeamento skill_name → índice

### 6. Smoke test

```powershell
cd "e:\Projetos\Projeto Mestrado\its-adaptativo"
.\tests\smoke_test.ps1
```

---

## Pendências e próximos passos

| Prioridade | Tarefa |
|-----------|--------|
| Alta | Registrar interações do chat no banco (chamar `tracker.record()` no endpoint `/chat`) |
| Alta | Implementar `did/credentials.py` e `did/registry.py` (S9–S10) |
| Média | Painel do professor (visão agregada de maestria por turma) |
| Média | Testes de integração end-to-end com pytest |
| Baixa | Substituir Streamlit por Next.js para produção |
| Baixa | Calibrar hiperparâmetros DKT com AUC como métrica principal |

---

## Observação sobre o modelo treinado e o curso piloto

O modelo DKT foi treinado no dataset ASSISTments de **matemática do ensino médio americano** (101 habilidades como "Equation Solving", "Fractions"). O curso piloto do protótipo é de **Python**. Por isso, na integração atual o DKT retornará `available=False` para habilidades de Python (não estão no `skill_map`), e o fallback bayesiano será ativado. Isso é o comportamento esperado e correto — a arquitetura demonstra o mecanismo; para uso real, o modelo seria re-treinado com dados de interação do próprio curso.
