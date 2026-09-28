"""Testes do módulo de Knowledge Tracing (tracker, heurística, portabilidade).

Executa sem Docker usando SQLite em memória e stubs para torch/chromadb.
"""
from __future__ import annotations

import os
import sys
import unittest.mock as mock

# Stubs para dependências pesadas não disponíveis fora do container
sys.modules.setdefault("torch", mock.MagicMock())
_chromadb_stub = mock.MagicMock()
sys.modules.setdefault("chromadb", _chromadb_stub)
sys.modules.setdefault("chromadb.utils", _chromadb_stub.utils)
sys.modules.setdefault("sentence_transformers", mock.MagicMock())

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")
os.environ.setdefault("DKT_WEIGHTS_PATH", "noop")
os.environ.setdefault("DKT_SKILL_MAP_PATH", "noop")

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.db.base import Base
from backend.db.models import KnowledgeSnapshot, StudentInteraction  # noqa: F401
from backend.kt.tracker import KnowledgeTracker

_engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
Base.metadata.create_all(_engine)
_Session = sessionmaker(bind=_engine)


def make_db():
    return _Session()


def make_tracker() -> KnowledgeTracker:
    tracker = KnowledgeTracker()
    # Garante fallback heurístico (sem DKT) nos testes
    tracker._dkt.available = False
    return tracker


# --- Heurística bayesiana de fallback ---------------------------------------

def test_estimate_mastery_prior_neutro():
    # Sem histórico o prior é 0.5; com 1 acerto: (2*0.5 + 1) / 3 = 0.6667
    assert KnowledgeTracker._estimate_mastery([True]) == (2 * 0.5 + 1) / 3


def test_estimate_mastery_converge_para_taxa_observada():
    history = [True] * 98
    m = KnowledgeTracker._estimate_mastery(history)
    assert m == (2 * 0.5 + 98) / 100  # 0.99


def test_estimate_mastery_erros_reduzem():
    m = KnowledgeTracker._estimate_mastery([False, False, False, False])
    assert m == (2 * 0.5) / 6  # ~0.167


# --- Tracker: registro e consulta -------------------------------------------

def test_record_and_get_mastery():
    db = make_db()
    tracker = make_tracker()
    for correct in [True, True, False]:
        tracker.record(
            db=db,
            student_id="kt_aluno1",
            skill_id="listas",
            course_id="py",
            correct=correct,
        )
    mastery = tracker.get_mastery(
        db=db, student_id="kt_aluno1", skill_id="listas", course_id="py"
    )
    # (2*0.5 + 2) / (2+3) = 0.6
    assert abs(mastery - 0.6) < 1e-9
    db.close()


def test_get_mastery_sem_historico_retorna_prior():
    db = make_db()
    tracker = make_tracker()
    mastery = tracker.get_mastery(
        db=db, student_id="kt_sem_historico", skill_id="x", course_id="py"
    )
    assert mastery == 0.5
    db.close()


def test_knowledge_state_agrupa_por_skill():
    db = make_db()
    tracker = make_tracker()
    tracker.record(db=db, student_id="kt_a2", skill_id="funcoes", course_id="py", correct=True)
    tracker.record(db=db, student_id="kt_a2", skill_id="listas", course_id="py", correct=False)
    state = tracker.get_knowledge_state(db=db, student_id="kt_a2", course_id="py")
    assert set(state.skills.keys()) == {"funcoes", "listas"}
    assert state.skills["funcoes"].attempts == 1
    db.close()


# --- Portabilidade DID: snapshots como estado inicial ------------------------

def test_snapshot_usado_como_cold_start():
    db = make_db()
    tracker = make_tracker()
    db.add(
        KnowledgeSnapshot(
            student_id="kt_migrado",
            course_id="py",
            skill_id="funcoes",
            mastery=0.77,
            source_did="did:web:outra-instituicao",
            verified=True,
        )
    )
    db.commit()

    # Sem interações locais: snapshot vira o estado inicial
    mastery = tracker.get_mastery(
        db=db, student_id="kt_migrado", skill_id="funcoes", course_id="py"
    )
    assert mastery == 0.77

    state = tracker.get_knowledge_state(db=db, student_id="kt_migrado", course_id="py")
    assert state.skills["funcoes"].mastery == 0.77
    assert state.skills["funcoes"].attempts == 0
    db.close()


def test_historico_local_prevalece_sobre_snapshot():
    db = make_db()
    tracker = make_tracker()
    db.add(
        KnowledgeSnapshot(
            student_id="kt_misto",
            course_id="py",
            skill_id="listas",
            mastery=0.9,
            source_did="did:web:outra",
            verified=False,
        )
    )
    db.commit()
    tracker.record(db=db, student_id="kt_misto", skill_id="listas", course_id="py", correct=False)

    mastery = tracker.get_mastery(
        db=db, student_id="kt_misto", skill_id="listas", course_id="py"
    )
    # Heurística local: (2*0.5 + 0) / 3 = 0.333..., não o 0.9 do snapshot
    assert abs(mastery - (1.0 / 3.0)) < 1e-9
    db.close()


# --- Exportação/importação do modelo de conhecimento -------------------------

def test_export_import_roundtrip():
    from backend.did.portability import export_knowledge_model, import_knowledge_model

    db = make_db()
    doc = export_knowledge_model(
        student_id="kt_export",
        course_id="py",
        skills=[
            {"skill_id": "funcoes", "mastery": 0.81, "attempts": 5},
            {"skill_id": "listas", "mastery": 0.42, "attempts": 3},
        ],
    )
    assert doc["type"] == "KnowledgeModelExport"
    assert len(doc["skills"]) == 2

    result = import_knowledge_model(db=db, student_id="kt_import", document=doc)
    assert result["imported"] == 2
    assert result["updated"] == 0

    # Reimportação atualiza em vez de duplicar
    result2 = import_knowledge_model(db=db, student_id="kt_import", document=doc)
    assert result2["imported"] == 0
    assert result2["updated"] == 2
    db.close()


def test_import_rejeita_documento_invalido():
    import pytest

    from backend.did.portability import import_knowledge_model

    db = make_db()
    with pytest.raises(ValueError):
        import_knowledge_model(
            db=db, student_id="x", document={"type": "OutraCoisa"}
        )
    db.close()


def test_import_detecta_adulteracao():
    """Documento assinado e depois adulterado deve resultar em verified=False."""
    import pytest

    from backend.did.keys import signing_available
    from backend.did.portability import export_knowledge_model, import_knowledge_model

    if not signing_available():
        pytest.skip("Pacote 'cryptography' indisponível — assinatura não testável")

    db = make_db()
    doc = export_knowledge_model(
        student_id="kt_tamper",
        course_id="py",
        skills=[{"skill_id": "funcoes", "mastery": 0.85, "attempts": 6}],
    )
    assert "proof" in doc, "Documento deveria ter sido assinado"

    # Documento nao alterado: assinatura confere
    result_ok = import_knowledge_model(db=db, student_id="kt_tamper_ok", document=doc)
    assert result_ok["verified"] is True

    # Adulteração pos-assinatura: eleva a maestria de 0.85 para 0.99
    doc["skills"][0]["mastery"] = 0.99
    result_tampered = import_knowledge_model(
        db=db, student_id="kt_tamper_bad", document=doc
    )
    assert result_tampered["verified"] is False, (
        "Adulteração não detectada: verified deveria ser False"
    )
    # O snapshot ainda é importado, mas marcado como não verificado
    snap = (
        db.query(KnowledgeSnapshot)
        .filter(KnowledgeSnapshot.student_id == "kt_tamper_bad")
        .first()
    )
    assert snap is not None
    assert snap.verified is False
    db.close()
