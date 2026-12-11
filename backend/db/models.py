from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, Float, Integer, String, Text, UniqueConstraint, func
from sqlalchemy.orm import Mapped, mapped_column

from backend.db.base import Base


class IndexedMaterial(Base):
	__tablename__ = "indexed_materials"

	id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
	source_path: Mapped[str] = mapped_column(String(500), unique=True, nullable=False)
	title: Mapped[str] = mapped_column(String(255), nullable=False)
	content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
	chunk_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
	content_preview: Mapped[str] = mapped_column(Text, nullable=False)
	created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
	updated_at: Mapped[datetime] = mapped_column(
		DateTime(timezone=True),
		server_default=func.now(),
		onupdate=func.now(),
		nullable=False,
	)


class StudentInteraction(Base):
	"""Registra cada resposta do aluno a uma questão de uma habilidade.

	Campos:
	- student_id: identificador opaco do aluno (não PII direta).
	- skill_id: habilidade avaliada (ex.: "python-funcoes", "python-listas").
	- course_id: curso ao qual a interação pertence.
	- correct: True se o aluno respondeu/demonstrou domínio, False caso contrário.
	- response_time_ms: tempo de resposta em milissegundos (opcional, útil para DKT).
	- created_at: timestamp UTC da interação.
	"""

	__tablename__ = "student_interactions"

	id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
	student_id: Mapped[str] = mapped_column(String(120), nullable=False, index=True)
	skill_id: Mapped[str] = mapped_column(String(120), nullable=False, index=True)
	course_id: Mapped[str] = mapped_column(String(120), nullable=False)
	correct: Mapped[bool] = mapped_column(Boolean, nullable=False)
	response_time_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
	created_at: Mapped[datetime] = mapped_column(
		DateTime(timezone=True), server_default=func.now(), nullable=False
	)


class FirstSubmission(Base):
    """Primeiro resultado informado ao servidor para cada exercício do curso."""
    __tablename__ = "codebench_first_submissions"
    __table_args__ = (UniqueConstraint("student_id", "course_id", "exercise_id",
                                       name="uq_first_submission"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    student_id: Mapped[str] = mapped_column(String(120), nullable=False)
    course_id: Mapped[str] = mapped_column(String(120), nullable=False, index=True)
    exercise_id: Mapped[str] = mapped_column(String(120), nullable=False)
    module: Mapped[str] = mapped_column(String(32), nullable=False)
    correct: Mapped[bool] = mapped_column(Boolean, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False
    )


class IssuedCredential(Base):
	"""Armazena VCs emitidos quando aluno atinge domínio >= 0.8 em uma habilidade."""

	__tablename__ = "issued_credentials"

	id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
	# DID do aluno (subject)
	subject_did: Mapped[str] = mapped_column(String(300), nullable=False, index=True)
	student_id: Mapped[str] = mapped_column(String(120), nullable=False, index=True)
	skill_id: Mapped[str] = mapped_column(String(120), nullable=False)
	course_id: Mapped[str] = mapped_column(String(120), nullable=False)
	# Nível de domínio no momento da emissão
	mastery_at_issuance: Mapped[float] = mapped_column(Float, nullable=False)
	# JSON completo do VC (W3C VC Data Model)
	credential_json: Mapped[str] = mapped_column(Text, nullable=False)
	issued_at: Mapped[datetime] = mapped_column(
		DateTime(timezone=True), server_default=func.now(), nullable=False
	)


class KnowledgeSnapshot(Base):
	"""Estado de domínio importado de outra instância via DID (portabilidade).

	Usado pelo KnowledgeTracker como estado inicial para habilidades sem
	histórico local de interações (mitigação de cold start).
	"""

	__tablename__ = "knowledge_snapshots"

	id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
	student_id: Mapped[str] = mapped_column(String(120), nullable=False, index=True)
	course_id: Mapped[str] = mapped_column(String(120), nullable=False)
	skill_id: Mapped[str] = mapped_column(String(120), nullable=False)
	mastery: Mapped[float] = mapped_column(Float, nullable=False)
	# DID do issuer de origem do modelo importado
	source_did: Mapped[str] = mapped_column(String(300), nullable=False)
	# True se a assinatura do documento importado foi verificada
	verified: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
	imported_at: Mapped[datetime] = mapped_column(
		DateTime(timezone=True), server_default=func.now(), nullable=False
	)


class InstructorReviewItem(Base):
	"""Fila de revisão docente (IITL): respostas sinalizadas pelos guardrails."""

	__tablename__ = "instructor_review_queue"

	id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
	student_id: Mapped[str] = mapped_column(String(120), nullable=False, index=True)
	course_id: Mapped[str] = mapped_column(String(120), nullable=False, index=True)
	question: Mapped[str] = mapped_column(Text, nullable=False)
	response: Mapped[str] = mapped_column(Text, nullable=False)
	# Lista de alertas emitidos pelos verificadores (CSV simples)
	alerts: Mapped[str] = mapped_column(String(300), nullable=False)
	reviewed: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
	created_at: Mapped[datetime] = mapped_column(
		DateTime(timezone=True), server_default=func.now(), nullable=False
	)
