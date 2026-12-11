from __future__ import annotations

from datetime import datetime
import os

import httpx
import streamlit as st


st.set_page_config(page_title="Adaptive ITS - Tutor", page_icon="💬", layout="wide")
st.title("Adaptive ITS - Chat Tutor")
st.caption("Select a Python topic for hints. Only separate, graded exercise results update the prediction.")


@st.cache_data(ttl=90, show_spinner=False)
def module_catalog(base: str) -> dict[str, str]:
    response = httpx.get(f"{base.rstrip('/')}/student/modules", timeout=5)
    response.raise_for_status()
    return response.json()


def describe(policy):
    if policy.get("probability") is not None:
        return f"Next first submission · {policy['probability']:.1%} estimated chance of full marks · {policy['level']} hint"
    reasons = {
        "unmapped": "no supported topic selected",
        "disabled": "adaptation off",
        "no_temporal_evidence": "no validation data for matrices in the temporal test",
        "insufficient_history": "at least two different graded exercises in this topic are needed",
        "module_change": "the previous exercise was in another topic",
        "unavailable": "prediction model unavailable",
        "out_of_scope": "outside the course",
        "instructor_review": "a response was held for instructor review",
    }
    return "Neutral hint · " + reasons.get(policy.get("reason"), "no comparable history")


with st.sidebar:
    st.header("Settings")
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
    try:
        modules = module_catalog(api_base)
    except (httpx.HTTPError, ValueError):
        modules = {}
        st.warning("Topic catalog unavailable. Chat uses neutral hints.")
    topic = st.selectbox("Python topic", [None, *modules], format_func=lambda k: modules.get(k, "Other / unspecified"))
    adaptive = st.toggle("Adapt hints to graded practice", value=True)
    if topic:
        st.caption("Enter the first graded submission only. A chat message or test run is not a submission.")
        with st.form("practice_result"):
            item_id = st.text_input("Exercise ID", max_chars=120, help="Use a unique, stable ID for the exercise within this course.")
            outcome = st.selectbox("Judge result", ["Grade", "Python error"])
            grade = st.number_input("Grade (%) · ignored for Python errors", min_value=0.0, max_value=100.0, value=None)
            submitted = st.form_submit_button("Record first submission")
        if submitted:
            if not item_id.strip() or not student_id.strip() or not course_id.strip() or (outcome == "Grade" and grade is None):
                st.warning("Enter a student, course, exercise ID and judge result.")
            else:
                body = dict(student_id=student_id.strip(), course_id=course_id.strip(),
                            skill_id=topic, exercise_id=item_id.strip())
                if outcome == "Grade":
                    body["grade"] = grade
                else:
                    body["python_error"] = True
                try:
                    resp = httpx.post(f"{api_base.rstrip('/')}/student/submissions", json=body, timeout=15)
                    resp.raise_for_status()
                    if resp.json()["recorded"]:
                        st.success("First result recorded. Check Practice for the updated estimate.")
                    else:
                        st.info("Already recorded. The original result was preserved.")
                except (httpx.HTTPError, ValueError) as exc:
                    st.error(f"Could not confirm the submission. Retry with the same ID. {exc}")

tab_chat, tab_mastery, tab_credentials, tab_teacher = st.tabs(
    ["💬 Chat", "📊 Practice", "🎓 Credentials", "👩‍🏫 Instructor"]
)

with tab_chat:
    context_key = (api_base, student_id.strip(), course_id.strip())
    if st.session_state.get("chat_context") != context_key:
        st.session_state.chat_context = context_key
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("policy"):
                st.caption(msg["policy"])
            if msg["role"] == "assistant" and msg.get("context_used"):
                with st.expander("Retrieved curriculum passages (context_used)"):
                    for i, item in enumerate(msg["context_used"], start=1):
                        st.markdown(
                            f"**{i}. {item.get('title', 'untitled')}**  "
                            f"(source: {item.get('source', '-')}, "
                            f"chunk: {item.get('chunk_index', '-')}, "
                            f"distance: {item.get('distance', '-')})"
                        )
                        st.write(item.get("document", ""))

    prompt = st.chat_input("Ask your question...")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        payload = {
            "student_id": student_id.strip() or "aluno_demo",
            "question": prompt,
            "course_id": course_id.strip() or "curso_demo",
            "skill_id": topic,
            "adaptive": adaptive,
        }

        with st.chat_message("assistant"):
            with st.spinner("Consulting the tutor..."):
                assistant_text = ""
                policy_text = ""
                context_used = []
                try:
                    with httpx.Client(timeout=90) as client:
                        response = client.post(f"{api_base.rstrip('/')}/chat", json=payload)
                        response.raise_for_status()
                        data = response.json()

                    assistant_text = data.get("response", "No response from the tutor.")
                    context_used = data.get("context_used", [])
                    if data.get("generation") == "insufficient_context":
                        policy_text = (
                            "Planned support · " + describe(data.get("guidance", {}))
                            + ". No supporting material found. The draft was held for review."
                        )
                    elif data.get("generation") in ("ollama", "review_hint", "out_of_scope"):
                        policy_text = describe(data.get("guidance", {}))
                        if (data.get("guardrails") or {}).get("details", {}).get("strategy_retained"):
                            policy_text += " · A guided activity replaced the draft pending review."
                    else:
                        policy_text = "Local language model unavailable."
                    st.caption(policy_text)
                    intent = data.get("intent", "")
                    ts = data.get("timestamp")
                    if ts:
                        try:
                            parsed = datetime.fromisoformat(ts.replace("Z", "+00:00"))
                            st.caption(f"timestamp: {parsed.isoformat()}")
                        except ValueError:
                            st.caption(f"timestamp: {ts}")
                    if intent:
                        intent_label = {
                            "duvida_conceitual": "Conceptual question",
                            "pedido_de_solucao": "Request for a solution",
                            "erro_de_codigo": "Code error",
                            "fora_de_escopo": "Out of scope",
                        }.get(intent, intent)
                        st.caption(f"Detected intent: {intent_label}")
                except Exception as exc:
                    assistant_text = (
                        "Could not reach the backend /chat endpoint. "
                        "Check that the API is running and the URL is correct.\n\n"
                        f"Error: {exc}"
                    )

                st.markdown(assistant_text)
                if context_used:
                    with st.expander("Retrieved curriculum passages (context_used)"):
                        for i, item in enumerate(context_used, start=1):
                            st.markdown(
                                f"**{i}. {item.get('title', 'untitled')}**  "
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
                "policy": policy_text,
            }
        )


with tab_mastery:
    st.subheader("First submissions by topic")
    st.caption("CodeBench estimates full marks on the next first submission. These estimates never issue credentials.")

    col1, col2 = st.columns([1, 1])
    with col1:
        m_student = st.text_input("student_id", value=student_id, key="m_student")
    with col2:
        m_course = st.text_input("course_id", value=course_id, key="m_course")

    if st.button("Refresh practice"):
        url = (
            f"{api_base.rstrip('/')}/student/{m_student.strip()}/knowledge"
            f"?course_id={m_course.strip()}"
        )
        try:
            with httpx.Client(timeout=15) as client:
                resp = client.get(url)
                resp.raise_for_status()
                knowledge = resp.json()

            practice = knowledge.get("practice", [])
            if practice:
                st.dataframe([{
                    "Topic": modules.get(r["module"], r["module"]),
                    "Exercises": r["exercises"],
                    "Full marks": r["correct"],
                    "Next hint (if enabled)": describe(r["guidance"]),
                } for r in practice], use_container_width=True, hide_index=True)
            else:
                st.info("No first submissions recorded for this course.")
            skills = knowledge.get("skills", [])
            if skills:
                st.subheader("Separate legacy and imported skill records")
                # Ordena por maestria decrescente para visualizacao
                skills_sorted = sorted(skills, key=lambda s: s["mastery"], reverse=True)
                skill_names = [s["skill_id"] for s in skills_sorted]
                mastery_vals = [round(s["mastery"] * 100, 1) for s in skills_sorted]

                import pandas as pd
                df = pd.DataFrame({
                    "Skill": skill_names,
                    "Mastery (%)": mastery_vals,
                    "Attempts": [s["attempts"] for s in skills_sorted],
                    "Recent correct": [s["recent_correct"] for s in skills_sorted],
                })

                st.bar_chart(df.set_index("Skill")["Mastery (%)"])
                st.dataframe(df, use_container_width=True, hide_index=True)
        except Exception as exc:
            st.error(f"Could not retrieve mastery data: {exc}")


with tab_credentials:
    st.subheader("Issued verifiable credentials")
    st.caption(
        "Only the separate credential workflow issues credentials. CodeBench estimates are excluded."
    )

    c_student = st.text_input("student_id", value=student_id, key="c_student")

    if st.button("Fetch credentials"):
        url = f"{api_base.rstrip('/')}/student/{c_student.strip()}/credentials"
        try:
            with httpx.Client(timeout=15) as client:
                resp = client.get(url)
                resp.raise_for_status()
                credentials = resp.json()

            if not credentials:
                st.info("No credentials have been issued for this student yet.")
            else:
                st.success(f"Credentials found: {len(credentials)}.")
                for vc in credentials:
                    with st.container(border=True):
                        col_a, col_b = st.columns([2, 1])
                        with col_a:
                            st.markdown(f"**Skill:** `{vc['skill_id']}`")
                            st.markdown(f"**Course:** `{vc['course_id']}`")
                            st.markdown(f"**Subject DID:** `{vc['subject_did']}`")
                        with col_b:
                            mastery_pct = round(vc["mastery_at_issuance"] * 100, 1)
                            st.metric("Mastery at issuance", f"{mastery_pct}%")
                            st.caption(f"Issued at: {vc['issued_at'][:19].replace('T', ' ')}")
                        with st.expander("View full VC JSON"):
                            import json as _json
                            try:
                                vc_parsed = _json.loads(vc["credential_json"])
                                st.json(vc_parsed)
                            except Exception:
                                st.code(vc["credential_json"])
        except Exception as exc:
            st.error(f"Could not retrieve credentials: {exc}")


with tab_teacher:
    st.subheader("Instructor dashboard")
    st.caption(
        "Class skill mastery and the instructor review queue (IITL) "
        "for responses flagged by guardrails."
    )

    t_course = st.text_input("course_id", value=course_id, key="t_course")

    col_overview, col_queue = st.columns([1, 1])

    with col_overview:
        st.markdown("### Practice and legacy records")
        if st.button("Refresh class overview"):
            url = f"{api_base.rstrip('/')}/teacher/course/{t_course.strip()}/overview"
            try:
                with httpx.Client(timeout=30) as client:
                    resp = client.get(url)
                    resp.raise_for_status()
                    overview = resp.json()

                st.metric("Students in legacy records", overview.get("total_students", 0))
                st.metric("Legacy interactions", overview.get("total_interactions", 0))
                st.caption(f"Python practice · {overview.get('practice_students', 0)} students · {overview.get('practice_exercises', 0)} first submissions")
                skills = overview.get("skills", [])
                if not skills:
                    st.info("No legacy skill records in this course.")
                else:
                    import pandas as pd
                    df = pd.DataFrame({
                        "Skill": [s["skill_id"] for s in skills],
                        "Mean mastery (%)": [round(s["avg_mastery"] * 100, 1) for s in skills],
                        "Students": [s["students"] for s in skills],
                        "Attempts": [s["total_attempts"] for s in skills],
                    })
                    st.bar_chart(df.set_index("Skill")["Mean mastery (%)"])
                    st.dataframe(df, use_container_width=True, hide_index=True)
            except Exception as exc:
                st.error(f"Could not retrieve class overview: {exc}")

    with col_queue:
        st.markdown("### Review queue (IITL)")
        if st.button("Refresh review queue"):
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
                    st.success("No responses pending review.")
                else:
                    st.warning(f"Responses awaiting instructor review: {len(queue)}.")
                    for item in queue:
                        with st.container(border=True):
                            st.markdown(f"**Student:** `{item['student_id']}`")
                            st.markdown(f"**Alerts:** `{item['alerts']}`")
                            st.markdown(f"**Question:** {item['question']}")
                            with st.expander("Tutor response"):
                                st.write(item["response"])
                            st.caption(f"Created at: {item['created_at'][:19].replace('T', ' ')}")
            except Exception as exc:
                st.error(f"Could not retrieve review queue: {exc}")
