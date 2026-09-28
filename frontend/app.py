from __future__ import annotations

from datetime import datetime
import os

import httpx
import streamlit as st


st.set_page_config(page_title="ITS Adaptativo - Tutor", page_icon="💬", layout="wide")
st.title("ITS Adaptativo - Chat Tutor")
st.caption("Interface teste para inspecao do contexto recuperado via RAG.")

with st.sidebar:
    st.header("Configuracao")
    default_api_base = os.getenv("BACKEND_URL", "http://localhost:8000")
    if "api_base" not in st.session_state:
        st.session_state.api_base = default_api_base
    elif os.getenv("BACKEND_URL") and st.session_state.api_base.rstrip("/") in {
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    }:
        # Migrate old local default when app is running inside Docker.
        st.session_state.api_base = default_api_base
    api_base = st.text_input("Backend URL", key="api_base")
    student_id = st.text_input("student_id", value="aluno_demo")
    course_id = st.text_input("course_id", value="python-basico")
    st.markdown("---")

tab_chat, tab_mastery, tab_credentials, tab_teacher = st.tabs(
    ["💬 Chat", "📊 Maestria", "🎓 Credenciais", "👩‍🏫 Professor"]
)

with tab_chat:
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("context_used"):
                with st.expander("Debug: materiais recuperados (context_used)"):
                    for i, item in enumerate(msg["context_used"], start=1):
                        st.markdown(
                            f"**{i}. {item.get('title', 'sem_titulo')}**  "
                            f"(source: {item.get('source', '-')}, "
                            f"chunk: {item.get('chunk_index', '-')}, "
                            f"distance: {item.get('distance', '-')})"
                        )
                        st.write(item.get("document", ""))

    prompt = st.chat_input("Digite sua pergunta...")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        payload = {
            "student_id": student_id.strip() or "aluno_demo",
            "question": prompt,
            "course_id": course_id.strip() or "curso_demo",
        }

        with st.chat_message("assistant"):
            with st.spinner("Consultando tutor..."):
                assistant_text = ""
                context_used = []
                try:
                    with httpx.Client(timeout=90) as client:
                        response = client.post(f"{api_base.rstrip('/')}/chat", json=payload)
                        response.raise_for_status()
                        data = response.json()

                    assistant_text = data.get("response", "Sem resposta do tutor.")
                    context_used = data.get("context_used", [])
                    intent = data.get("intent", "")
                    ts = data.get("timestamp")
                    if ts:
                        try:
                            parsed = datetime.fromisoformat(ts.replace("Z", "+00:00"))
                            st.caption(f"timestamp: {parsed.isoformat()}")
                        except ValueError:
                            st.caption(f"timestamp: {ts}")
                    if intent:
                        st.caption(f"intencao detectada: `{intent}`")
                except Exception as exc:
                    assistant_text = (
                        "Falha ao chamar o backend /chat. "
                        "Verifique se a API esta rodando e se a URL esta correta.\n\n"
                        f"Erro: {exc}"
                    )

                st.markdown(assistant_text)
                if context_used:
                    with st.expander("Debug: materiais recuperados (context_used)"):
                        for i, item in enumerate(context_used, start=1):
                            st.markdown(
                                f"**{i}. {item.get('title', 'sem_titulo')}**  "
                                f"(source: {item.get('source', '-')}, "
                                f"chunk: {item.get('chunk_index', '-')}, "
                                f"distance: {item.get('distance', '-')})"
                            )
                            st.write(item.get("document", ""))

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": assistant_text,
                "context_used": context_used,
            }
        )


with tab_mastery:
    st.subheader("Dominio de habilidades por aluno")
    st.caption("Consulta o estado de conhecimento via DKT (ou heuristica de fallback).")

    col1, col2 = st.columns([1, 1])
    with col1:
        m_student = st.text_input("student_id", value=student_id, key="m_student")
    with col2:
        m_course = st.text_input("course_id", value=course_id, key="m_course")

    if st.button("Atualizar"):
        url = (
            f"{api_base.rstrip('/')}/student/{m_student.strip()}/knowledge"
            f"?course_id={m_course.strip()}"
        )
        try:
            with httpx.Client(timeout=15) as client:
                resp = client.get(url)
                resp.raise_for_status()
                knowledge = resp.json()

            skills = knowledge.get("skills", [])
            if not skills:
                st.info("Nenhuma interacao registrada para este aluno neste curso.")
            else:
                # Ordena por maestria decrescente para visualizacao
                skills_sorted = sorted(skills, key=lambda s: s["mastery"], reverse=True)
                skill_names = [s["skill_id"] for s in skills_sorted]
                mastery_vals = [round(s["mastery"] * 100, 1) for s in skills_sorted]

                import pandas as pd
                df = pd.DataFrame({
                    "Habilidade": skill_names,
                    "Dominio (%)": mastery_vals,
                    "Tentativas": [s["attempts"] for s in skills_sorted],
                    "Acertos recentes": [s["recent_correct"] for s in skills_sorted],
                })

                st.bar_chart(df.set_index("Habilidade")["Dominio (%)"])
                st.dataframe(df, use_container_width=True, hide_index=True)
        except Exception as exc:
            st.error(f"Falha ao buscar dados: {exc}")


with tab_credentials:
    st.subheader("Credenciais emitidas (Verifiable Credentials)")
    st.caption(
        "VCs emitidos automaticamente quando o aluno atinge domínio ≥ 80% em uma habilidade."
    )

    c_student = st.text_input("student_id", value=student_id, key="c_student")

    if st.button("Buscar credenciais"):
        url = f"{api_base.rstrip('/')}/student/{c_student.strip()}/credentials"
        try:
            with httpx.Client(timeout=15) as client:
                resp = client.get(url)
                resp.raise_for_status()
                credentials = resp.json()

            if not credentials:
                st.info("Nenhuma credencial emitida para este aluno ainda.")
            else:
                st.success(f"{len(credentials)} credencial(is) encontrada(s).")
                for vc in credentials:
                    with st.container(border=True):
                        col_a, col_b = st.columns([2, 1])
                        with col_a:
                            st.markdown(f"**Habilidade:** `{vc['skill_id']}`")
                            st.markdown(f"**Curso:** `{vc['course_id']}`")
                            st.markdown(f"**Subject DID:** `{vc['subject_did']}`")
                        with col_b:
                            mastery_pct = round(vc["mastery_at_issuance"] * 100, 1)
                            st.metric("Domínio na emissão", f"{mastery_pct}%")
                            st.caption(f"Emitido em: {vc['issued_at'][:19].replace('T', ' ')}")
                        with st.expander("Ver JSON completo do VC"):
                            import json as _json
                            try:
                                vc_parsed = _json.loads(vc["credential_json"])
                                st.json(vc_parsed)
                            except Exception:
                                st.code(vc["credential_json"])
        except Exception as exc:
            st.error(f"Falha ao buscar credenciais: {exc}")


with tab_teacher:
    st.subheader("Painel do professor")
    st.caption(
        "Visão agregada de maestria por habilidade na turma e fila de revisão "
        "docente (IITL) com respostas sinalizadas pelos guardrails."
    )

    t_course = st.text_input("course_id", value=course_id, key="t_course")

    col_overview, col_queue = st.columns([1, 1])

    with col_overview:
        st.markdown("### Maestria da turma")
        if st.button("Atualizar visão da turma"):
            url = f"{api_base.rstrip('/')}/teacher/course/{t_course.strip()}/overview"
            try:
                with httpx.Client(timeout=30) as client:
                    resp = client.get(url)
                    resp.raise_for_status()
                    overview = resp.json()

                st.metric("Alunos", overview.get("total_students", 0))
                st.metric("Interações", overview.get("total_interactions", 0))
                skills = overview.get("skills", [])
                if not skills:
                    st.info("Nenhuma interação registrada neste curso.")
                else:
                    import pandas as pd
                    df = pd.DataFrame({
                        "Habilidade": [s["skill_id"] for s in skills],
                        "Domínio médio (%)": [round(s["avg_mastery"] * 100, 1) for s in skills],
                        "Alunos": [s["students"] for s in skills],
                        "Tentativas": [s["total_attempts"] for s in skills],
                    })
                    st.bar_chart(df.set_index("Habilidade")["Domínio médio (%)"])
                    st.dataframe(df, use_container_width=True, hide_index=True)
            except Exception as exc:
                st.error(f"Falha ao buscar visão da turma: {exc}")

    with col_queue:
        st.markdown("### Fila de revisão (IITL)")
        if st.button("Atualizar fila"):
            url = (
                f"{api_base.rstrip('/')}/teacher/review-queue"
                f"?course_id={t_course.strip()}&pending_only=true"
            )
            try:
                with httpx.Client(timeout=15) as client:
                    resp = client.get(url)
                    resp.raise_for_status()
                    queue = resp.json()

                if not queue:
                    st.success("Nenhuma resposta pendente de revisão.")
                else:
                    st.warning(f"{len(queue)} resposta(s) aguardando revisão docente.")
                    for item in queue:
                        with st.container(border=True):
                            st.markdown(f"**Aluno:** `{item['student_id']}`")
                            st.markdown(f"**Alertas:** `{item['alerts']}`")
                            st.markdown(f"**Pergunta:** {item['question']}")
                            with st.expander("Resposta do tutor"):
                                st.write(item["response"])
                            st.caption(f"Criado em: {item['created_at'][:19].replace('T', ' ')}")
            except Exception as exc:
                st.error(f"Falha ao buscar fila de revisão: {exc}")
