from pydantic import BaseModel, ConfigDict, Field, StrictBool, model_validator

from backend.kt.codebench import module_for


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


class CourseRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    student_id: str = Field(min_length=1, max_length=120)
    course_id: str = Field(min_length=1, max_length=120)


class ChatRequest(CourseRequest):
    question: str = Field(min_length=3, max_length=2000)
    skill_id: str | None = Field(default=None, max_length=120)
    adaptive: StrictBool = True


class SubmissionRequest(CourseRequest):
    exercise_id: str = Field(min_length=1, max_length=120)
    skill_id: str = Field(min_length=1, max_length=120)
    grade: float | None = Field(default=None, strict=True, ge=0, le=100, allow_inf_nan=False)
    python_error: StrictBool = False

    @model_validator(mode="after")
    def validate_result(self):
        if (self.grade is not None) == self.python_error:
            raise ValueError("Provide a grade from 0 to 100 or a Python error, exclusively.")
        if module_for(self.skill_id) is None:
            raise ValueError("Unsupported Python module.")
        return self


class SubmissionResponse(BaseModel):
    recorded: bool
    exercise_id: str
    module: str
    correct: bool


class HintPolicy(BaseModel):
    module: str | None
    level: str
    reason: str
    probability: float | None


class ModulePractice(BaseModel):
    module: str
    exercises: int
    correct: int
    guidance: HintPolicy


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
    guidance: HintPolicy
    generation: str


class SkillStateResponse(BaseModel):
    skill_id: str
    mastery: float
    attempts: int
    recent_correct: int


class KnowledgeStateResponse(BaseModel):
    student_id: str
    course_id: str
    skills: list[SkillStateResponse]
    practice: list[ModulePractice]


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
    practice_exercises: int
    practice_students: int


class ReviewQueueItem(BaseModel):
    id: int
    student_id: str
    course_id: str
    question: str
    response: str
    alerts: str
    reviewed: bool
    created_at: str
