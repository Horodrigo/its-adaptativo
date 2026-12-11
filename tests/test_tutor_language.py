from backend.tutor.classifier import StudentIntent
from backend.tutor.socratic import build_prompt


def test_prompt_response_language():
    for language, expected in (("en", "English"), ("pt", "Brazilian Portuguese")):
        prompt = build_prompt(
            student_id="demo", course_id="demo", question="How do loops work?",
            context_items=[], intent=StudentIntent.DUVIDA_CONCEITUAL,
            mastery=0.6, language=language,
        )
        assert f"Respond only in {expected}" in prompt
        assert f"Write an educational response in {expected}" in prompt
        assert "60%" in prompt
        assert "Do not provide the complete solution" in prompt
