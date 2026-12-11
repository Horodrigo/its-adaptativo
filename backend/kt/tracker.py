from __future__ import annotations

from dataclasses import dataclass, field
from sqlalchemy.exc import IntegrityError

from sqlalchemy.orm import Session

from backend.config import get_settings
from backend.db.models import FirstSubmission, KnowledgeSnapshot, StudentInteraction
from backend.kt.model import DKTInference
from backend.kt.codebench import CodeBenchEnsemble, Guidance, guidance, module_for


@dataclass
class SkillState:
    """Estado de domínio de uma habilidade para um aluno."""

    skill_id: str
    # Probabilidade de domínio estimada: 0.0 (não domina) a 1.0 (domina plenamente).
    mastery: float
    # Total de tentativas registradas para esta habilidade.
    attempts: int
    # Acertos nas últimas interações (janela de 5).
    recent_correct: int


@dataclass
class KnowledgeState:
    """Estado de conhecimento completo de um aluno em um curso."""

    student_id: str
    course_id: str
    skills: dict[str, SkillState] = field(default_factory=dict)


_DEFAULT_MASTERY = 0.5  # Crença inicial neutra (prior bayesiana simples)
_WINDOW = 5             # Janela de interações recentes para o cálculo heurístico


class KnowledgeTracker:
    """Mantém a prática de Python separada do histórico de credenciais."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self._dkt = CodeBenchEnsemble(self.settings.codebench_dir, loader=DKTInference)

    @staticmethod
    def submit(*, db: Session, student_id: str, course_id: str, exercise_id: str,
               skill_id: str, correct: bool) -> tuple[FirstSubmission, bool]:
        module = module_for(skill_id)
        if not module or not exercise_id.strip() or type(correct) is not bool:
            raise ValueError("Exercício, módulo ou resultado inválido")
        identity = dict(student_id=student_id, course_id=course_id, exercise_id=exercise_id.strip())
        row = FirstSubmission(**identity, module=module, correct=correct)
        db.add(row)
        try:
            db.commit()
        except IntegrityError:
            # A restrição do banco também protege dois envios simultâneos.
            db.rollback()
            first = db.query(FirstSubmission).filter_by(**identity).one_or_none()
            if first is None:
                raise
            return first, False
        db.refresh(row)
        return row, True

    @staticmethod
    def history(*, db: Session, student_id: str, course_id: str) -> list[tuple[str, bool]]:
        rows = (db.query(FirstSubmission).filter_by(student_id=student_id, course_id=course_id)
                .order_by(FirstSubmission.created_at, FirstSubmission.id).all())
        return [(r.module, r.correct) for r in rows]

    def practice(self, *, db: Session, student_id: str, course_id: str) -> list[dict]:
        history = self.history(db=db, student_id=student_id, course_id=course_id)
        rows = []
        for module in dict.fromkeys(k for k, _ in history):
            outcomes = [y for k, y in history if k == module]
            policy = guidance(self._dkt, history, module, self.settings.codebench_adaptation)
            rows.append(dict(module=module, exercises=len(outcomes), correct=sum(outcomes),
                             guidance=vars(policy)))
        return rows

    def hint(self, *, db: Session, student_id: str, course_id: str, skill_id: str | None,
             enabled: bool = True) -> Guidance:
        active = enabled and self.settings.codebench_adaptation
        history = self.history(db=db, student_id=student_id, course_id=course_id) if active else []
        return guidance(self._dkt, history, skill_id, active)

    def record(
        self,
        *,
        db: Session,
        student_id: str,
        skill_id: str,
        course_id: str,
        correct: bool,
        response_time_ms: int | None = None,
    ) -> StudentInteraction:
        """Persiste uma interação no banco e retorna o objeto criado."""
        interaction = StudentInteraction(
            student_id=student_id,
            skill_id=skill_id,
            course_id=course_id,
            correct=correct,
            response_time_ms=response_time_ms,
        )
        db.add(interaction)
        db.commit()
        db.refresh(interaction)

        # Tenta emitir VC automaticamente se o domínio atingiu o limiar após esta interação
        mastery_now = self.get_mastery(
            db=db, student_id=student_id, skill_id=skill_id, course_id=course_id
        )
        from backend.did.credentials import issue_if_eligible  # import local para evitar ciclo
        issue_if_eligible(
            db=db,
            student_id=student_id,
            skill_id=skill_id,
            course_id=course_id,
            mastery=mastery_now,
        )

        return interaction

    def get_knowledge_state(
        self, *, db: Session, student_id: str, course_id: str
    ) -> KnowledgeState:
        """Retorna o estado de conhecimento atual do aluno no curso."""
        rows: list[StudentInteraction] = (
            db.query(StudentInteraction)
            .filter(
                StudentInteraction.student_id == student_id,
                StudentInteraction.course_id == course_id,
            )
            .order_by(StudentInteraction.created_at, StudentInteraction.id)
            .all()
        )

        # Agrupa histórico por habilidade para o fallback heurístico
        history_by_skill: dict[str, list[bool]] = {}
        for row in rows:
            history_by_skill.setdefault(row.skill_id, []).append(row.correct)

        # A estimativa descritiva legada continua isolada das probabilidades do juiz.
        skill_states: dict[str, SkillState] = {}
        for skill_id, history in history_by_skill.items():
            mastery = self._estimate_mastery(history)
            skill_states[skill_id] = SkillState(
                skill_id=skill_id,
                mastery=mastery,
                attempts=len(history),
                recent_correct=sum(history[-_WINDOW:]),
            )

        # Portabilidade DID: habilidades importadas sem historico local entram
        # com a maestria do snapshot como estado inicial (mitigacao de cold start).
        snapshots: list[KnowledgeSnapshot] = (
            db.query(KnowledgeSnapshot)
            .filter(
                KnowledgeSnapshot.student_id == student_id,
                KnowledgeSnapshot.course_id == course_id,
                KnowledgeSnapshot.verified.is_(True),
            )
            .all()
        )
        for snap in snapshots:
            if snap.skill_id not in skill_states:
                skill_states[snap.skill_id] = SkillState(
                    skill_id=snap.skill_id,
                    mastery=snap.mastery,
                    attempts=0,
                    recent_correct=0,
                )

        return KnowledgeState(
            student_id=student_id,
            course_id=course_id,
            skills=skill_states,
        )

    def get_mastery(
        self, *, db: Session, student_id: str, skill_id: str, course_id: str
    ) -> float:
        """Atalho: retorna apenas a probabilidade de domínio de uma habilidade específica."""
        rows: list[StudentInteraction] = (
            db.query(StudentInteraction)
            .filter(
                StudentInteraction.student_id == student_id,
                StudentInteraction.course_id == course_id,
            )
            .order_by(StudentInteraction.created_at, StudentInteraction.id)
            .all()
        )
        if not rows:
            return self._snapshot_mastery(
                db=db, student_id=student_id, skill_id=skill_id, course_id=course_id
            )

        skill_history = [r.correct for r in rows if r.skill_id == skill_id]
        if not skill_history:
            return self._snapshot_mastery(
                db=db, student_id=student_id, skill_id=skill_id, course_id=course_id
            )
        return self._estimate_mastery(skill_history)

    @staticmethod
    def _snapshot_mastery(
        *, db: Session, student_id: str, skill_id: str, course_id: str
    ) -> float:
        """Retorna maestria de snapshot importado via DID, ou o prior neutro."""
        snap = (
            db.query(KnowledgeSnapshot)
            .filter(
                KnowledgeSnapshot.student_id == student_id,
                KnowledgeSnapshot.course_id == course_id,
                KnowledgeSnapshot.skill_id == skill_id,
                KnowledgeSnapshot.verified.is_(True),
            )
            .first()
        )
        return snap.mastery if snap is not None else _DEFAULT_MASTERY

    @staticmethod
    def _estimate_mastery(history: list[bool]) -> float:
        """Heurística v1: média ponderada entre prior (0.5) e taxa de acerto observada.

        Peso do prior diminui conforme o número de tentativas aumenta,
        convergindo para a taxa de acerto real com dados suficientes.
        O peso máximo do prior é 2 (equivalente a 2 tentativas neutras fictícias).
        """
        prior_weight = 2
        observed_correct = sum(history)
        total = len(history)
        return (prior_weight * _DEFAULT_MASTERY + observed_correct) / (prior_weight + total)
