from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    query: str = Field(min_length=3, max_length=500)
    limit: int = Field(default=3, ge=1, le=10)


class SearchResponseItem(BaseModel):
    source: str
    title: str
    chunk_index: int
    distance: float
    document: str


class IndexResponse(BaseModel):
    indexed_files: int
    skipped_files: int
    total_chunks: int


class ChatRequest(BaseModel):
    student_id: str = Field(min_length=1, max_length=120)
    question: str = Field(min_length=3, max_length=2000)
    course_id: str = Field(min_length=1, max_length=120)
    # Campos opcionais para registrar interação no tracker após a resposta
    skill_id: str | None = Field(default=None, max_length=120)
    correct: bool | None = Field(default=None)


class ChatContextItem(BaseModel):
    source: str
    title: str
    chunk_index: int
    distance: float
    document: str


class ChatResponse(BaseModel):
    response: str
    intent: str
    context_used: list[ChatContextItem]
    guardrails: dict | None = None
    timestamp: str


class SkillStateResponse(BaseModel):
    skill_id: str
    mastery: float
    attempts: int
    recent_correct: int


class KnowledgeStateResponse(BaseModel):
    student_id: str
    course_id: str
    skills: list[SkillStateResponse]


class CredentialResponse(BaseModel):
    id: int
    subject_did: str
    student_id: str
    skill_id: str
    course_id: str
    mastery_at_issuance: float
    issued_at: str  # ISO 8601
    credential_json: str  # JSON do VC completo


class IssueCredentialRequest(BaseModel):
    student_id: str = Field(min_length=1, max_length=120)
    skill_id: str = Field(min_length=1, max_length=120)
    course_id: str = Field(min_length=1, max_length=120)


class KnowledgeImportRequest(BaseModel):
    """Documento KnowledgeModelExport gerado por outra instância do ITS."""

    document: dict


class KnowledgeImportResponse(BaseModel):
    imported: int
    updated: int
    verified: bool


class SkillOverviewItem(BaseModel):
    skill_id: str
    students: int
    avg_mastery: float
    total_attempts: int


class CourseOverviewResponse(BaseModel):
    course_id: str
    total_students: int
    total_interactions: int
    skills: list[SkillOverviewItem]


class ReviewQueueItem(BaseModel):
    id: int
    student_id: str
    course_id: str
    question: str
    response: str
    alerts: str
    reviewed: bool
    created_at: str
