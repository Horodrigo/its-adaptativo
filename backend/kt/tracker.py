from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from sqlalchemy.orm import Session

from backend.config import get_settings
from backend.db.models import KnowledgeSnapshot, StudentInteraction
from backend.kt.model import DKTInference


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
    """Registra interações e estima domínio por habilidade.

    Usa DKTInference quando os pesos treinados estão disponíveis;
    caso contrário, cai automaticamente na heurística bayesiana simples.
    """

    def __init__(self) -> None:
        _settings = get_settings()
        self._dkt = DKTInference(
            weights_path=Path(_settings.dkt_weights_path),
            skill_map_path=Path(_settings.dkt_skill_map_path),
        )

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
            .order_by(StudentInteraction.created_at)
            .all()
        )

        # Agrupa histórico por habilidade para o fallback heurístico
        history_by_skill: dict[str, list[bool]] = {}
        for row in rows:
            history_by_skill.setdefault(row.skill_id, []).append(row.correct)

        # Tenta usar DKT (sequência completa ordenada por tempo)
        dkt_preds: dict[str, float] = {}
        if self._dkt.available and rows:
            seq = [(r.skill_id, r.correct) for r in rows]
            dkt_preds = self._dkt.predict(seq)

        skill_states: dict[str, SkillState] = {}
        for skill_id, history in history_by_skill.items():
            mastery = (
                dkt_preds[skill_id]
                if skill_id in dkt_preds
                else self._estimate_mastery(history)
            )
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
            .order_by(StudentInteraction.created_at)
            .all()
        )
        if not rows:
            return self._snapshot_mastery(
                db=db, student_id=student_id, skill_id=skill_id, course_id=course_id
            )

        # Usa DKT com sequência completa e extrai a habilidade desejada
        if self._dkt.available:
            seq = [(r.skill_id, r.correct) for r in rows]
            preds = self._dkt.predict(seq)
            if skill_id in preds:
                return preds[skill_id]

        # Fallback: heurística só com interações dessa habilidade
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
