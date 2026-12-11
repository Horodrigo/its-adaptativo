"""Integração do DKT real com banco descartável. Nenhum serviço externo é necessário."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
import os
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool
from fastapi.testclient import TestClient

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")
from backend.db.models import FirstSubmission, StudentInteraction, IssuedCredential
from backend.db.base import Base
from backend.db.session import get_db
from backend.kt.codebench import CodeBenchEnsemble, MODULES, guidance, module_for
from backend.kt.tracker import KnowledgeTracker
from backend.tutor.classifier import StudentIntent
from backend.main import app
from backend.api.routes import pipeline_service as pipeline, tracker

B = dict(student_id="demo", course_id="python", skill_id="python-listas")
MODELS = Path(__file__).resolve().parents[1]/"data"/"codebench"


@pytest.fixture
def service(monkeypatch):
    engine = create_engine("sqlite://", connect_args={"check_same_thread":False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    def isolated():
        with Session(engine) as db:
            yield db
    app.dependency_overrides[get_db] = isolated
    prompts = []
    def fake_generate(text):
        prompts.append(text)
        return "Think about an index. What would the first position be?"
    monkeypatch.setattr(pipeline.rag_service, "search", lambda **kw: [])
    monkeypatch.setattr(pipeline.classifier, "classify", lambda value: StudentIntent.DUVIDA_CONCEITUAL)
    monkeypatch.setattr(pipeline, "_safe_embed_fn", lambda: None)
    monkeypatch.setattr(pipeline, "call_ollama", fake_generate)
    monkeypatch.setattr(tracker.settings, "codebench_adaptation", True)
    client = TestClient(app)
    try:
        yield client, prompts, engine
    finally:
        client.close()
        app.dependency_overrides.pop(get_db)
        engine.dispose()


def send(client, item, grade=100, **kw):
    payload=dict(B,exercise_id=item,**kw)
    if grade is not None:
        payload["grade"]=grade
    return client.post("/student/submissions",json=payload)


def ask(client, **kw):
    return client.post("/chat",json=dict(B,question="How do I use list indices?",**kw))


def test_map_and_unmapped(service):
    client,_,_=service
    assert tuple(client.get("/student/modules").json())==MODULES
    assert [module_for(k) for k in ["introdução","python-variáveis","if", "if-elif",
            "while", "python-listas","for","matriz"]]==list(MODULES)
    for k in ["python-funcoes","POO","recursão","python-basico","loops","",None]:
        assert module_for(k) is None
        assert ask(client,skill_id=k).json()["guidance"]["reason"]=="unmapped"


def test_submissions_do_not_mix_chat_and_grades(service):
    c,prompts,engine=service
    assert ask(c,correct=True).status_code==422
    for _ in range(3):
        assert ask(c).json()["guidance"]["reason"]=="insufficient_history"
    assert send(c,"  e1  ",99.99).json()==dict(recorded=True,exercise_id="e1",module="vetores_strings",correct=False)
    assert not send(c,"e1",100,skill_id="for").json()["recorded"]
    assert not send(c,"e2",None,python_error=True).json()["correct"]
    assert send(c,"e3").json()["correct"]
    for bad in [{"grade":-1},{"grade":101},{"grade":"100"},{"grade":True},{"grade":1,"python_error":True},
                {"grade":None},{"grade":None,"python_error":"yes"},{"grade":0,"skill_id":"POO"}]:
        assert send(c,"bad",**bad).status_code==422
    assert send(c,"   ").status_code==422
    with Session(engine) as db:
        assert db.query(FirstSubmission).count()==3
        assert db.query(StudentInteraction).count()==db.query(IssuedCredential).count()==0
    state=c.get("/student/demo/knowledge?course_id=python").json()
    assert state["skills"]==[] and state["practice"][0]["correct"]==1
    policy=state["practice"][0]["guidance"]
    assert policy==ask(c).json()["guidance"] and policy["probability"] is not None
    assert c.get("/teacher/course/python/overview").json()["practice_exercises"]==3
    assert "Student: demo" not in prompts[-1]


@pytest.mark.parametrize("outcomes,level", [([0]*5,"guided"),([1,0,1,0,1],"standard"),([1]*5,"challenge")])
def test_policy_by_profile_and_disabled(service, outcomes, level):
    c,prompts,engine=service
    for i,y in enumerate(outcomes):
        assert send(c,str(i),y*100).json()["recorded"]
    active=ask(c).json()
    control=ask(c,adaptive=False).json()
    assert active["guidance"]["level"]==level
    assert active["guidance"]["probability"]==pytest.approx(
        tracker._dkt.predict([("vetores_strings",bool(x)) for x in outcomes])["vetores_strings"])
    assert control["guidance"]==dict(module="vetores_strings",reason="disabled",level="neutral",probability=None)
    assert prompts[-2]!=prompts[-1]
    assert "mastery" not in prompts[-2] and "%" not in prompts[-2]
    assert ask(c,skill_id="for").json()["guidance"]["reason"]=="module_change"
    assert ask(c,skill_id="matrizes").json()["guidance"]["reason"]=="no_temporal_evidence"
    assert ask(c,student_id="other").json()["guidance"]["probability"] is None
    assert ask(c,course_id="other").json()["guidance"]["probability"] is None
    assert send(c,"0",student_id="other").json()["recorded"]
    assert send(c,"0",course_id="other").json()["recorded"]
    with Session(engine) as db:
        assert db.query(FirstSubmission).count()==7


def test_unavailable_out_of_scope_and_backoff(service, monkeypatch):
    c,_,_=service
    send(c,"a"); send(c,"b")
    monkeypatch.setattr(tracker._dkt,"available",False)
    assert ask(c).json()["guidance"]["reason"]=="unavailable"
    monkeypatch.setattr(tracker.settings,"codebench_adaptation",False)
    assert ask(c).json()["guidance"]["reason"]=="disabled"
    monkeypatch.setattr(pipeline,"call_ollama",lambda prompt: None)
    assert ask(c).json()["generation"]=="unavailable"
    monkeypatch.setattr(pipeline.classifier,"classify",lambda value: StudentIntent.FORA_DE_ESCOPO)
    assert ask(c).json()["guidance"]["reason"]=="out_of_scope"


def test_legacy_data_and_order(service):
    c,_,engine=service
    stamp=datetime.now(timezone.utc)
    with Session(engine) as db:
        db.add(StudentInteraction(**B,correct=True))
        for i,offset in enumerate([1,0,0]):
            db.add(FirstSubmission(student_id="demo",course_id="python",exercise_id=str(i),
                module=("for","while","introducao")[i],correct=True,created_at=stamp+timedelta(seconds=offset)))
        db.commit()
        assert tracker.history(db=db,student_id="demo",course_id="python")==[
            ("while",True),("introducao",True),("for",True)]
    assert ask(c,skill_id="for").json()["guidance"]["reason"]=="insufficient_history"


def test_concurrent_first_submission(tmp_path):
    engine=create_engine("sqlite:///"+(tmp_path/"race.db").as_posix())
    Base.metadata.create_all(engine)
    def submit(y):
        with Session(engine) as db:
            row,created=KnowledgeTracker.submit(db=db,**B,exercise_id="same",correct=y)
            return row.correct,created
    with ThreadPoolExecutor(2) as pool:
        results=list(pool.map(submit,[False,True]))
    assert sum(x[1] for x in results)==1 and results[0][0]==results[1][0]
    engine.dispose()


def test_ensemble_integrity_and_unknown(tmp_path):
    default=CodeBenchEnsemble(MODELS)
    assert default.available and len(default.members)==3
    assert default.predict([])==default.predict([("other",False)])=={}
    assert not CodeBenchEnsemble(tmp_path).available
    shutil.copytree(MODELS,tmp_path/"bad")
    shutil.copyfile(tmp_path/"bad/dkt_43.pt",tmp_path/"bad/dkt_42.pt")
    assert not CodeBenchEnsemble(tmp_path/"bad").available
    (tmp_path/"bad/mapa.json").write_text("{}",encoding="utf8")
    assert not CodeBenchEnsemble(tmp_path/"bad").available
    default.members[1]=SimpleNamespace(predict=lambda h:{k:float("nan") for k in MODULES})
    assert default.predict([("for",True)])=={}


def test_thresholds():
    for val,level in [(0.39999,"guided"),(0.4,"standard"),(0.69999,"standard"),(0.7,"challenge")]:
        model=SimpleNamespace(predict=lambda hist:{"for":val})
        assert guidance(model,[("for",False)]*2,"for").level==level


def test_code_blocks_are_removed():
    text=pipeline.postprocess_remove_direct_solutions("Try this\n"+chr(96)*3+"python\nprint(42)\n"+chr(96)*3+"\nWhy?")
    assert "print(42)" not in text



def test_streamlit_to_api(service, monkeypatch):
    """Aciona os widgets de verdade e despacha os pedidos para a API em memória."""
    from contextlib import nullcontext
    import httpx
    from streamlit.testing.v1 import AppTest
    c, prompts, engine = service
    monkeypatch.setenv("BACKEND_URL", "http://testserver")
    monkeypatch.setattr(httpx, "get", c.get)
    monkeypatch.setattr(httpx, "post", c.post)
    monkeypatch.setattr(httpx, "Client", lambda **kw: nullcontext(c))
    ui = AppTest.from_file(str(MODELS.parents[1]/"frontend"/"app.py"), default_timeout=25)
    ui.run()
    assert not ui.exception and not ui.error
    ui.selectbox[0].select("while").run()
    def control(widgets, label):
        return next(w for w in widgets if w.label == label)
    for item in ["task-1", "task-2", "task-2"]:
        control(ui.text_input, "Exercise ID").set_value(item)
        ui.number_input[0].set_value(100.0)
        control(ui.button, "Record first submission").click().run()
        assert not ui.exception and not ui.error
    ui.chat_input[0].set_value("How should my while loop end?").run()
    assert not ui.error and not ui.exception and "Python topic: While loops" in prompts[-1]
    assert any("estimated chance" in s.value for s in ui.caption)
    ui.toggle[0].set_value(False).run()
    ui.chat_input[0].set_value("How should my while loop end?").run()
    assert any("adaptation off" in s.value for s in ui.caption)
    control(ui.button, "Refresh practice").click().run()
    assert not ui.exception and not ui.error and len(ui.dataframe) == 1
    assert ui.dataframe[0].value.iloc[0]["Exercises"] == 2
    with Session(engine) as db:
        assert db.query(FirstSubmission).count() == 2


@pytest.mark.parametrize("skill,answer,flag", [
    ("while", "If not, the loop will run one time too many.", "revisar_parada_while"),
    ("listas", "Using len(my_list) can be inefficient for large lists.", "revisar_custo_len"),
    ("for", "For [1, 2, 2, 3], what is the next value after 2?", "revisar_ocorrencia_for"),
])
def test_instructor_review_keeps_original_off_student_screen(service, monkeypatch, skill, answer, flag):
    client, _, engine = service
    monkeypatch.setattr(pipeline, "call_ollama", lambda prompt: answer)
    data=ask(client,skill_id=skill).json()
    assert data["generation"]=="review_hint" and answer not in data["response"]
    assert data["guidance"]["level"]=="neutral" and data["response"].endswith("?")
    assert flag in data["guardrails"]["alerts"] and data["guardrails"]["needs_instructor_review"]
    queue=client.get("/teacher/review-queue?course_id=python").json()
    assert queue[0]["response"]==answer and flag in queue[0]["alerts"]
    assert not client.get("/student/demo/knowledge?course_id=python").json()["practice"]


def test_review_portuguese_and_negative_controls():
    from backend.tutor.guardrails import concept_review
    assert concept_review("while","O laço vai rodar uma vez a mais.","pt")[0]=="revisar_parada_while"
    assert concept_review("vetores_strings","Usar len é ineficiente em listas grandes.","pt")[0]=="revisar_custo_len"
    assert concept_review("for","For [1, 2, 3], what is the next value after 2?","en") is None
    assert concept_review("while","What is the value before the next test?", "en") is None
    assert concept_review("vetores_strings","In a list, len takes constant time.", "en") is None
