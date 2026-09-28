"""Testes unitários do módulo DID (did:web + Verifiable Credentials).

Executa sem Docker usando SQLite em memória e stubs para torch/chromadb.
"""
from __future__ import annotations

import json
import os
import sys
import unittest.mock as mock

# Stubs para dependências pesadas não disponíveis fora do container
sys.modules.setdefault("torch", mock.MagicMock())
sys.modules.setdefault("chromadb", mock.MagicMock())
sys.modules.setdefault("sentence_transformers", mock.MagicMock())

# Aponta settings para SQLite em memória
os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")
os.environ.setdefault("CHROMA_PATH", "noop")
os.environ.setdefault("COURSE_MATERIALS_PATH", "noop")
os.environ.setdefault("DKT_WEIGHTS_PATH", "noop")
os.environ.setdefault("DKT_SKILL_MAP_PATH", "noop")

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.db.base import Base
from backend.db.models import IssuedCredential, StudentInteraction  # noqa: F401

# Engine SQLite em memória compartilhada pela sessão de teste
_engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
Base.metadata.create_all(_engine)
_Session = sessionmaker(bind=_engine)


def make_db():
    return _Session()


# ---------------------------------------------------------------------------
# Testes
# ---------------------------------------------------------------------------

def test_tables_created():
    with _engine.connect() as conn:
        names = _engine.dialect.get_table_names(conn)
    assert "issued_credentials" in names, f"tabela issued_credentials ausente: {names}"
    assert "student_interactions" in names


def test_build_skill_credential_structure():
    from backend.did.credentials import build_skill_credential

    vc = build_skill_credential(
        student_id="aluno1", skill_id="python-funcoes", course_id="py-basico", mastery=0.85
    )
    assert vc["type"] == ["VerifiableCredential", "SkillMasteryCredential"]
    assert vc["credentialSubject"]["masteryLevel"] == "competent"
    assert "did:web:" in vc["issuer"]
    assert "issuanceDate" in vc


def test_build_skill_credential_proficient():
    from backend.did.credentials import build_skill_credential

    vc = build_skill_credential(
        student_id="a", skill_id="sk", course_id="c", mastery=0.95
    )
    assert vc["credentialSubject"]["masteryLevel"] == "proficient"


def test_student_did():
    from backend.did.registry import student_did

    did = student_did("joao_silva")
    assert "students:joao_silva" in did
    assert did.startswith("did:web:")


def test_issuer_did_document():
    from backend.did.registry import get_issuer_did_document

    doc = get_issuer_did_document()
    assert doc["id"].startswith("did:web:")
    assert "verificationMethod" in doc
    assert "assertionMethod" in doc


def test_issue_if_eligible_below_threshold():
    from backend.did.credentials import issue_if_eligible

    db = make_db()
    result = issue_if_eligible(
        db=db, student_id="below", skill_id="sk1", course_id="c1", mastery=0.5
    )
    assert result is None, "Não deve emitir VC abaixo de 0.8"
    db.close()


def test_issue_if_eligible_above_threshold():
    from backend.did.credentials import issue_if_eligible

    db = make_db()
    result = issue_if_eligible(
        db=db, student_id="above", skill_id="sk2", course_id="c1", mastery=0.85
    )
    assert result is not None
    assert result.skill_id == "sk2"
    assert result.mastery_at_issuance == 0.85
    assert "did:web:" in result.subject_did
    # credential_json deve ser JSON válido com estrutura W3C
    vc_dict = json.loads(result.credential_json)
    assert vc_dict["type"][0] == "VerifiableCredential"
    db.close()


def test_issue_if_eligible_idempotent():
    from backend.did.credentials import issue_if_eligible

    db = make_db()
    # Primeira emissão
    r1 = issue_if_eligible(
        db=db, student_id="idempotent", skill_id="sk3", course_id="c1", mastery=0.82
    )
    assert r1 is not None
    # Segunda chamada — não deve reemitir
    r2 = issue_if_eligible(
        db=db, student_id="idempotent", skill_id="sk3", course_id="c1", mastery=0.95
    )
    assert r2 is None, "Idempotência violada: VC reemitido para o mesmo aluno/skill/curso"
    count = db.query(IssuedCredential).filter(
        IssuedCredential.student_id == "idempotent",
        IssuedCredential.skill_id == "sk3",
    ).count()
    assert count == 1
    db.close()


def test_schemas_chat_request_optional_fields():
    
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "schemas",
        r"e:\Projetos\Projeto Mestrado\its-adaptativo\backend\api\schemas.py",
    )
    schemas = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(schemas)
    ChatRequest = schemas.ChatRequest

    req = ChatRequest(student_id="a", question="ola mundo", course_id="c", skill_id="sk", correct=True)
    assert req.skill_id == "sk"
    assert req.correct is True

    req2 = ChatRequest(student_id="a", question="ola mundo", course_id="c")
    assert req2.skill_id is None
    assert req2.correct is None


def test_schemas_credential_response():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "schemas",
        r"e:\Projetos\Projeto Mestrado\its-adaptativo\backend\api\schemas.py",
    )
    schemas = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(schemas)
    CredentialResponse = schemas.CredentialResponse

    cr = CredentialResponse(
        id=1, subject_did="did:web:x", student_id="a", skill_id="sk",
        course_id="c", mastery_at_issuance=0.85,
        issued_at="2026-06-13T00:00:00+00:00", credential_json="{}"
    )
    assert cr.mastery_at_issuance == 0.85


def test_schemas_issue_credential_request():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "schemas",
        r"e:\Projetos\Projeto Mestrado\its-adaptativo\backend\api\schemas.py",
    )
    schemas = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(schemas)
    IssueCredentialRequest = schemas.IssueCredentialRequest

    icr = IssueCredentialRequest(student_id="a", skill_id="sk", course_id="c")
    assert icr.course_id == "c"


# ---------------------------------------------------------------------------
# Runner simples sem pytest
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    tests = [
        test_tables_created,
        test_build_skill_credential_structure,
        test_build_skill_credential_proficient,
        test_student_did,
        test_issuer_did_document,
        test_issue_if_eligible_below_threshold,
        test_issue_if_eligible_above_threshold,
        test_issue_if_eligible_idempotent,
        test_schemas_chat_request_optional_fields,
        test_schemas_credential_response,
        test_schemas_issue_credential_request,
    ]
    passed = 0
    failed = 0
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
            passed += 1
        except Exception as exc:
            print(f"  FAIL  {t.__name__}: {exc}")
            failed += 1

    print(f"\n{passed} passed, {failed} failed")
    sys.exit(0 if failed == 0 else 1)
