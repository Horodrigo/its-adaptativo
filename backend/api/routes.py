from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.api.schemas import (
    ChatRequest,
    ChatResponse,
    SubmissionRequest,
    SubmissionResponse,
    CourseOverviewResponse,
    CredentialResponse,
    IndexResponse,
    IssueCredentialRequest,
    KnowledgeImportRequest,
    KnowledgeImportResponse,
    KnowledgeStateResponse,
    ReviewQueueItem,
    SearchRequest,
    SearchResponseItem,
    SkillOverviewItem,
    SkillStateResponse,
)
from backend.db.session import get_db
from backend.db.models import FirstSubmission
from backend.kt.codebench import MODULES, LABELS
from backend.tutor.pipeline import TutorPipelineService
from backend.tutor.rag import RAGService


router = APIRouter(prefix="/rag", tags=["rag"])
chat_router = APIRouter(tags=["chat"])
student_router = APIRouter(prefix="/student", tags=["student"])
did_router = APIRouter(prefix="/did", tags=["did"])
teacher_router = APIRouter(prefix="/teacher", tags=["teacher"])
# Instancia unica do servico RAG para reuso entre requisicoes.
rag_service = RAGService()
pipeline_service = TutorPipelineService(rag_service=rag_service)
tracker = pipeline_service.tracker


@router.post("/index", response_model=IndexResponse)
def index_course_materials(db: Session = Depends(get_db)) -> IndexResponse:
    # Indexa ou reindexa materiais e devolve um resumo da operacao.
    result = rag_service.index_materials(db)
    return IndexResponse(**result)


@router.post("/search", response_model=list[SearchResponseItem])
def search_course_materials(payload: SearchRequest) -> list[SearchResponseItem]:
    # Consulta semantica no indice vetorial.
    results = rag_service.search(query=payload.query, limit=payload.limit)
    return [
        # Mapeia o formato interno para o schema de resposta da API.
        SearchResponseItem(
            source=item.metadata["source"],
            title=item.metadata["title"],
            chunk_index=item.metadata["chunk_index"],
            distance=item.distance,
            document=item.document,
        )
        for item in results
    ]


@chat_router.post("/chat", response_model=ChatResponse)
def tutor_chat(payload: ChatRequest, db: Session = Depends(get_db)) -> ChatResponse:
    result = pipeline_service.chat(
        student_id=payload.student_id,
        question=payload.question,
        course_id=payload.course_id,
        skill_id=payload.skill_id,
        db=db,
        adaptive=payload.adaptive,
    )
    return ChatResponse(**result)


@student_router.get("/modules")
def practice_modules() -> dict[str, str]:
    return dict(zip(MODULES, LABELS))


@student_router.post("/submissions", response_model=SubmissionResponse)
def submit_exercise(payload: SubmissionRequest, db: Session = Depends(get_db)) -> SubmissionResponse:
    """O primeiro envio recebido prevalece mesmo quando uma retransmissão traz outra nota."""
    row, recorded = tracker.submit(
        db=db, student_id=payload.student_id, course_id=payload.course_id,
        exercise_id=payload.exercise_id, skill_id=payload.skill_id, correct=payload.grade == 100,
    )
    return SubmissionResponse(recorded=recorded, exercise_id=row.exercise_id,
                              module=row.module, correct=row.correct)


@student_router.get("/{student_id}/knowledge", response_model=KnowledgeStateResponse)
def get_student_knowledge(
    student_id: str,
    course_id: str,
    db: Session = Depends(get_db),
) -> KnowledgeStateResponse:
    """Retorna o estado de domínio de todas as habilidades do aluno no curso."""
    state = tracker.get_knowledge_state(
        db=db, student_id=student_id, course_id=course_id
    )
    practice = tracker.practice(db=db, student_id=student_id, course_id=course_id)
    return KnowledgeStateResponse(
        practice=practice,
        student_id=state.student_id,
        course_id=state.course_id,
        skills=[
            SkillStateResponse(
                skill_id=s.skill_id,
                mastery=s.mastery,
                attempts=s.attempts,
                recent_correct=s.recent_correct,
            )
            for s in sorted(state.skills.values(), key=lambda s: s.skill_id)
        ],
    )


@student_router.get("/{student_id}/credentials", response_model=list[CredentialResponse])
def get_student_credentials(
    student_id: str, db: Session = Depends(get_db)
) -> list[CredentialResponse]:
    """Lista todos os VCs emitidos para o aluno."""
    from backend.db.models import IssuedCredential
    rows = (
        db.query(IssuedCredential)
        .filter(IssuedCredential.student_id == student_id)
        .order_by(IssuedCredential.issued_at.desc())
        .all()
    )
    return [
        CredentialResponse(
            id=r.id,
            subject_did=r.subject_did,
            student_id=r.student_id,
            skill_id=r.skill_id,
            course_id=r.course_id,
            mastery_at_issuance=r.mastery_at_issuance,
            issued_at=r.issued_at.isoformat(),
            credential_json=r.credential_json,
        )
        for r in rows
    ]


@did_router.get("/document", response_model=dict)
def issuer_did_document() -> dict:
    """Retorna o DID Document do ITS (issuer). Equivalente a /.well-known/did.json."""
    from backend.did.registry import get_issuer_did_document
    return get_issuer_did_document()


@did_router.post("/credential/issue", response_model=CredentialResponse | dict)
def issue_credential_manual(
    payload: IssueCredentialRequest, db: Session = Depends(get_db)
) -> CredentialResponse | dict:
    """Emite VC manualmente para teste (ex.: via curl ou Swagger UI).

    Em produção o tracker emite automaticamente ao atingir domínio >= 0.8.
    """
    from backend.did.credentials import issue_if_eligible
    mastery = tracker.get_mastery(
        db=db,
        student_id=payload.student_id,
        skill_id=payload.skill_id,
        course_id=payload.course_id,
    )
    record = issue_if_eligible(
        db=db,
        student_id=payload.student_id,
        skill_id=payload.skill_id,
        course_id=payload.course_id,
        mastery=mastery,
    )
    if record is None:
        return {"detail": "Não elegível ou VC já emitido", "mastery": mastery}
    return CredentialResponse(
        id=record.id,
        subject_did=record.subject_did,
        student_id=record.student_id,
        skill_id=record.skill_id,
        course_id=record.course_id,
        mastery_at_issuance=record.mastery_at_issuance,
        issued_at=record.issued_at.isoformat(),
        credential_json=record.credential_json,
    )


@student_router.get("/{student_id}/knowledge/export", response_model=dict)
def export_student_knowledge(
    student_id: str,
    course_id: str,
    db: Session = Depends(get_db),
) -> dict:
    """Exporta o modelo de conhecimento do aluno como documento portavel (DID)."""
    from backend.did.portability import export_knowledge_model

    state = tracker.get_knowledge_state(db=db, student_id=student_id, course_id=course_id)
    skills = [
        {"skill_id": s.skill_id, "mastery": s.mastery, "attempts": s.attempts}
        for s in state.skills.values()
    ]
    return export_knowledge_model(
        student_id=student_id, course_id=course_id, skills=skills
    )


@student_router.post(
    "/{student_id}/knowledge/import", response_model=KnowledgeImportResponse
)
def import_student_knowledge(
    student_id: str,
    payload: KnowledgeImportRequest,
    db: Session = Depends(get_db),
) -> KnowledgeImportResponse:
    """Importa um modelo de conhecimento exportado por outra instância (DID)."""
    from backend.did.portability import import_knowledge_model

    try:
        result = import_knowledge_model(db=db, student_id=student_id, document=payload.document)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    return KnowledgeImportResponse(**result)


@teacher_router.get("/course/{course_id}/overview", response_model=CourseOverviewResponse)
def course_overview(course_id: str, db: Session = Depends(get_db)) -> CourseOverviewResponse:
    """Painel do professor: visão agregada de maestria por habilidade na turma."""
    from backend.db.models import StudentInteraction

    student_ids = [
        row[0]
        for row in db.query(StudentInteraction.student_id)
        .filter(StudentInteraction.course_id == course_id)
        .distinct()
        .all()
    ]
    total_interactions = (
        db.query(StudentInteraction)
        .filter(StudentInteraction.course_id == course_id)
        .count()
    )

    # Agrega o histórico legado, sem converter previsões do juiz em domínio
    per_skill: dict[str, dict] = {}
    for sid in student_ids:
        state = tracker.get_knowledge_state(db=db, student_id=sid, course_id=course_id)
        for skill in state.skills.values():
            agg = per_skill.setdefault(
                skill.skill_id, {"masteries": [], "attempts": 0}
            )
            agg["masteries"].append(skill.mastery)
            agg["attempts"] += skill.attempts

    skills = [
        SkillOverviewItem(
            skill_id=skill_id,
            students=len(agg["masteries"]),
            avg_mastery=round(sum(agg["masteries"]) / len(agg["masteries"]), 4),
            total_attempts=agg["attempts"],
        )
        for skill_id, agg in sorted(per_skill.items())
    ]
    practice = db.query(FirstSubmission).filter_by(course_id=course_id)
    return CourseOverviewResponse(
        practice_exercises=practice.count(),
        practice_students=practice.with_entities(FirstSubmission.student_id).distinct().count(),
        course_id=course_id,
        total_students=len(student_ids),
        total_interactions=total_interactions,
        skills=skills,
    )


@teacher_router.get("/review-queue", response_model=list[ReviewQueueItem])
def review_queue(
    course_id: str | None = None,
    pending_only: bool = True,
    db: Session = Depends(get_db),
) -> list[ReviewQueueItem]:
    """Fila IITL: respostas sinalizadas pelos guardrails para revisão docente."""
    from backend.db.models import InstructorReviewItem

    query = db.query(InstructorReviewItem)
    if course_id:
        query = query.filter(InstructorReviewItem.course_id == course_id)
    if pending_only:
        query = query.filter(InstructorReviewItem.reviewed.is_(False))
    rows = query.order_by(InstructorReviewItem.created_at.desc()).limit(100).all()
    return [
        ReviewQueueItem(
            id=r.id,
            student_id=r.student_id,
            course_id=r.course_id,
            question=r.question,
            response=r.response,
            alerts=r.alerts,
            reviewed=r.reviewed,
            created_at=r.created_at.isoformat(),
        )
        for r in rows
    ]


@teacher_router.post("/review-queue/{item_id}/resolve", response_model=dict)
def resolve_review_item(item_id: int, db: Session = Depends(get_db)) -> dict:
    """Marca um item da fila IITL como revisado pelo docente."""
    from backend.db.models import InstructorReviewItem

    item = db.query(InstructorReviewItem).filter(InstructorReviewItem.id == item_id).first()
    if item is None:
        raise HTTPException(status_code=404, detail="Item não encontrado")
    item.reviewed = True
    db.commit()
    return {"id": item_id, "reviewed": True}
