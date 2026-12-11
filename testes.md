# Testes do ITS Adaptativo

A suíte atual usa o PyTorch real, os três pesos do CodeBench e SQLite descartável. O teste de interface usa o Streamlit AppTest e encaminha os pedidos para o FastAPI em memória. A suíte unitária controla o contexto e a geração. Os resultados agregados da avaliação com Ollama estão no [suplemento da pesquisa](https://doi.org/10.5281/zenodo.25075568).

## Integração do CodeBench

Os testes de `tests/test_codebench.py` cobrem o mapa dos oito módulos, integridade dos pesos, perfis sintéticos, limiares de ajuda, mudança de módulo, temas sem cobertura, registros separados do chat, erros de Python, notas parciais, concorrência, isolamento por estudante e curso, credenciais, interface e encaminhamentos para revisão. Verifique também `README.md` para a política do protótipo. As seções dos experimentos de 2026 com ASSISTments são históricas.

## Como executar

Na raiz do repositório, com as dependências instaladas, execute a suíte completa.

```powershell
python -m pytest tests/ -q
```

Testes individuais:

```powershell
python -m pytest tests/test_kt.py -q          # Knowledge Tracing + portabilidade
python -m pytest tests/test_did.py -q         # DID e credenciais verificáveis
python -m pytest tests/test_guardrails.py -q  # Guardrails do pipeline tutoral
python -m pytest tests/test_rag.py -q         # Chunking do RAG
```

Para executar apenas os testes de identidade e credenciais sem pytest, use `python -m tests.test_did` na raiz do repositório.

---

## 1. `test_did.py` — Identidade descentralizada e credenciais verificáveis

Cobre a camada DID (`backend/did/`): geração de DIDs `did:web`, montagem de Verifiable Credentials (VCs) e regras de emissão.

| Teste | O que verifica |
|---|---|
| `test_tables_created` | As tabelas `issued_credentials` e `student_interactions` são criadas corretamente pelo `Base.metadata.create_all`. |
| `test_build_skill_credential_structure` | O VC gerado segue a estrutura W3C: `type = ["VerifiableCredential", "SkillMasteryCredential"]`, emissor `did:web:`, campo `issuanceDate` e nível `competent` para maestria 0.85. |
| `test_build_skill_credential_proficient` | Maestria 0.95 gera nível `proficient` no `credentialSubject`. |
| `test_student_did` | O DID do aluno tem o formato `did:web:<domínio>:students:<student_id>`. |
| `test_issuer_did_document` | O DID Document do emissor (servido em `/.well-known/did.json`) contém `id`, `verificationMethod` e `assertionMethod`. |
| `test_issue_if_eligible_below_threshold` | **Não** emite VC quando a maestria está abaixo do limiar de 0.8. |
| `test_issue_if_eligible_above_threshold` | Emite VC acima do limiar, persiste no banco e o `credential_json` é JSON válido com estrutura W3C. |
| `test_issue_if_eligible_idempotent` | Chamadas repetidas para o mesmo aluno/skill/curso **não** reemitem o VC (idempotência) — apenas 1 registro no banco. |
| `test_schemas_chat_request_optional_fields` | O chat aceita `skill_id` opcional, ativa a adaptação por padrão, aceita `adaptive=false` e rejeita o campo `correct`. |
| `test_schemas_credential_response` | O schema `CredentialResponse` valida e expõe os campos da credencial emitida. |
| `test_schemas_issue_credential_request` | O schema `IssueCredentialRequest` valida os campos obrigatórios. |

## 2. `test_kt.py` — Knowledge Tracing e portabilidade do modelo de conhecimento

Cobre o `KnowledgeTracker` (`backend/kt/tracker.py`) com o *fallback* heurístico bayesiano (DKT desabilitado nos testes) e a exportação/importação assinada do modelo (`backend/did/portability.py`).

### Heurística bayesiana de fallback

| Teste | O que verifica |
|---|---|
| `test_estimate_mastery_prior_neutro` | Sem histórico o prior é 0.5; com 1 acerto a estimativa é $(2 \cdot 0{,}5 + 1)/3 \approx 0{,}667$. |
| `test_estimate_mastery_converge_para_taxa_observada` | Com muitas observações (98 acertos) a estimativa converge para a taxa observada (0.99). |
| `test_estimate_mastery_erros_reduzem` | Sequência só de erros reduz a estimativa (~0.167 após 4 erros). |

### Tracker: registro e consulta

| Teste | O que verifica |
|---|---|
| `test_record_and_get_mastery` | Registrar interações (2 acertos, 1 erro) e consultar a maestria produz o valor esperado (0.6). |
| `test_get_mastery_sem_historico_retorna_prior` | Aluno sem histórico retorna o prior neutro 0.5. |
| `test_knowledge_state_agrupa_por_skill` | `get_knowledge_state` agrupa interações por habilidade, com contagem de tentativas por skill. |

### Portabilidade DID: snapshots como estado inicial (cold start)

| Teste | O que verifica |
|---|---|
| `test_snapshot_usado_como_cold_start` | Snapshot importado de outra instituição vira o estado inicial quando **não** há interações locais (mitigação de *cold start*). |
| `test_historico_local_prevalece_sobre_snapshot` | Quando existem interações locais, a heurística local **prevalece** sobre o snapshot importado. |

### Exportação/importação do modelo de conhecimento

| Teste | O que verifica |
|---|---|
| `test_export_import_roundtrip` | `export_knowledge_model` gera documento `KnowledgeModelExport`; a importação cria os snapshots (`imported=2`) e a reimportação atualiza em vez de duplicar (`updated=2`). |
| `test_import_rejeita_documento_invalido` | Documento com `type` diferente de `KnowledgeModelExport` é rejeitado com `ValueError`. |
| `test_import_detecta_adulteracao` | Documento assinado (Ed25519, JWS destacado) e depois adulterado (maestria elevada de 0.85 para 0.99) é importado com `verified=False`, tanto no resultado quanto no snapshot persistido. O documento íntegro verifica com `verified=True`. Pulado se o pacote `cryptography` não estiver disponível. |

## 3. `test_guardrails.py` — Guardrails do pipeline tutoral (verificadores i–v)

Cobre os cinco verificadores de `backend/tutor/guardrails.py` que protegem a resposta do LLM antes de chegar ao aluno, e o roteamento IITL (*Instructor-In-The-Loop*).

### (i) Fidelidade ao contexto

| Teste | O que verifica |
|---|---|
| `test_fidelity_lexical_overlap_ok` | Resposta com sobreposição lexical suficiente com o contexto recuperado **não** gera alerta (método `lexical`). |
| `test_fidelity_lexical_overlap_low` | Resposta sem relação com o contexto gera alerta de fidelidade. |
| `test_fidelity_with_embeddings` | Quando um `embed_fn` está disponível, a verificação usa similaridade de embeddings (método `embedding`). |
| `test_fidelity_skipped_without_context` | Sem contexto recuperado, a verificação é pulada (método `skipped`) sem alerta. |

### (ii) Confiança do retrieval

| Teste | O que verifica |
|---|---|
| `test_retrieval_confidence_ok` | Distâncias abaixo do limiar não geram alerta; retorna a melhor distância. |
| `test_retrieval_confidence_low` | Distância acima de `RETRIEVAL_DISTANCE_THRESHOLD` gera alerta. |
| `test_retrieval_confidence_empty_context` | Contexto vazio gera alerta (nada foi recuperado). |

### (iii) Solução direta (proteção do método socrático)

| Teste | O que verifica |
|---|---|
| `test_direct_solution_code_fence` | Resposta contendo bloco de código (```` ``` ````) é sinalizada como solução direta. |
| `test_direct_solution_def` | Resposta contendo definição de função (`def`) é sinalizada. |
| `test_direct_solution_clean` | Pergunta socrática sem código **não** é sinalizada. |

### (iv) Idioma

| Teste | O que verifica |
|---|---|
| `test_language_portuguese_ok` | Resposta em português não gera alerta. |
| `test_language_english_alert` | Resposta em inglês gera alerta de idioma. |
| `test_language_short_text_no_alert` | Textos muito curtos ("Ok!") não geram falso positivo. |

### (v) Roteador IITL

| Teste | O que verifica |
|---|---|
| `test_iitl_routes_with_two_alerts` | Resposta com 2+ alertas (idioma + fidelidade) é roteada para revisão do instrutor (`needs_instructor_review=True`). |
| `test_iitl_not_routed_when_clean` | Resposta limpa (fiel ao contexto, em português, sem código) não é roteada e não acumula alertas. |

## 4. `test_rag.py` — Chunking do RAG

Cobre a lógica pura de divisão de texto do `RAGService` (`backend/tutor/rag.py`), sem depender do ChromaDB real.

| Teste | O que verifica |
|---|---|
| `test_chunk_text_splits_large_content` | Texto de 260 palavras com `max_words=100` e `overlap=10` produz 3 *chunks*, com sobreposição correta entre eles. |

## 5. `smoke_test.ps1` — Teste de fumaça da API (integração)

Script PowerShell que valida o sistema **em execução** (requer o backend rodando, ex.: via `docker-compose` ou `start-dev.ps1`). Diferente dos testes unitários, exercita os endpoints HTTP reais:

1. **`GET /health`** — confirma `status=ok` e o ambiente configurado.
2. **`POST /rag/index`** — indexa os materiais do curso e valida a resposta (`indexed_files`, `skipped_files`, `total_chunks`).
3. **`POST /chat`** — envia uma pergunta real ("O que eh um objeto em python?") e valida que a resposta contém `response`, `context_used` e `timestamp`.

Uso:

```powershell
.\tests\smoke_test.ps1                          # defaults (localhost:8000)
.\tests\smoke_test.ps1 -ApiBase "http://host:8000" -CourseId "python-poo"
```

---

## Resumo da cobertura

| Área | Arquivo | Nº de testes | Tipo |
|---|---|---|---|
| DID / Verifiable Credentials | `test_did.py` | 11 | Unitário |
| Knowledge Tracing + portabilidade | `test_kt.py` | 11 | Unitário |
| Guardrails (i–v) + IITL | `test_guardrails.py` | 15 | Unitário |
| RAG (chunking) | `test_rag.py` | 1 | Unitário |
| API completa (health, index, chat) | `smoke_test.ps1` | 3 etapas | Integração/fumaça |

**Não coberto atualmente** (candidatos a testes futuros): rotas FastAPI de forma isolada (`api/routes.py`), classificador de intenção (`tutor/classifier.py`), pipeline tutoral completo (`tutor/pipeline.py`), prompts socráticos (`tutor/socratic.py`) e o treinamento do DKT (`kt/train.py`).
