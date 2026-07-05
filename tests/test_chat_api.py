from __future__ import annotations

from contextlib import asynccontextmanager
import asyncio
import json
from pathlib import Path
import re
import uuid

from fastapi.testclient import TestClient

import app as app_module
import services.dashboard as dashboard_module
from services.chat_pipeline import ChatSessionManager
from services.survey_agent import FILL_SLOT_JSON_SCHEMA, SurveyAgent


class _State:
    def __init__(self) -> None:
        self.language = "en"
        self.current_slot = "language_pick"
        self.consent = None
        self.slots = {"q1_age": None}
        self.branch_facts = {}
        self.is_done = False
        self.final_status = None


class _LLM:
    last_latency_ms = 12


class _FakeAgent:
    def __init__(self, session_id: str, participant_name: str, _unused=None) -> None:
        self.session_id = session_id
        self.participant_name = participant_name
        self.state = _State()
        self.llm = _LLM()

    @property
    def is_done(self) -> bool:
        return self.state.is_done

    async def opener(self):
        yield "Hi, I'm Sam. Would you prefer English or Spanish?"

    async def handle_user(self, text: str):
        if text.lower() == "end":
            await self.force_end("completed")
            yield "Thanks for your time."
            return
        yield f"Echo: {text}"

    async def force_end(self, status: str, error=None) -> None:
        self.state.is_done = True
        self.state.final_status = status


def test_chat_manager_create_message_end_flow() -> None:
    import asyncio

    async def run():
        manager = ChatSessionManager(agent_factory=_FakeAgent)
        created = await manager.create_session(participant_name="Test User", language="en", config={})
        session_id = created["session_id"]
        assert created["message"].startswith("Hi")
        assert created["participant_name"] == "Test User"

        first = await manager.send_message(session_id, "hello", message_id="m1")
        duplicate = await manager.send_message(session_id, "ignored", message_id="m1")
        assert first["message"] == "Echo: hello"
        assert duplicate["message"] == "Echo: hello"
        assert duplicate["duplicate"] is True

        ended = await manager.end_session(session_id, status="ended_by_user")
        assert ended["completed"] is True
        assert ended["status"] == "ended_by_user"

    asyncio.run(run())


def test_chat_manager_auto_language_leaves_language_decision_to_agent() -> None:
    import asyncio

    async def run():
        manager = ChatSessionManager(agent_factory=_FakeAgent)
        created = await manager.create_session(participant_name="Test User", language="en", config={})
        session_id = created["session_id"]

        await manager.send_message(session_id, "Hola, prefiero espanol", language="auto")

        assert manager._sessions[session_id].agent.state.language == "en"

    asyncio.run(run())


def test_chat_routes_use_new_api_contract() -> None:
    class _FakeManager:
        async def create_session(self, **_kwargs):
            return {"session_id": "chat_test", "message": "hello", "status": "active"}

        async def send_message(self, session_id, message, **_kwargs):
            return {"session_id": session_id, "message": f"reply:{message}", "status": "active"}

        def get_session(self, session_id):
            return {"session_id": session_id, "status": "active", "history": []}

        async def end_session(self, session_id, **_kwargs):
            return {"session_id": session_id, "status": "ended_by_user", "completed": True}

    @asynccontextmanager
    async def _no_lifespan(_app):
        yield

    old_manager = app_module.chat_manager
    old_lifespan = app_module.app.router.lifespan_context
    app_module.chat_manager = _FakeManager()
    app_module.app.router.lifespan_context = _no_lifespan
    try:
        with TestClient(app_module.app) as client:
            created = client.post("/api/chat/sessions", json={"participant_name": "T"}).json()
            assert created["session_id"] == "chat_test"

            reply = client.post(
                "/api/chat/sessions/chat_test/messages",
                json={"message": "hi", "message_id": "m1"},
            ).json()
            assert reply["message"] == "reply:hi"

            snapshot = client.get("/api/chat/sessions/chat_test").json()
            assert snapshot["status"] == "active"

            ended = client.post("/api/chat/sessions/chat_test/end", json={}).json()
            assert ended["completed"] is True
    finally:
        app_module.chat_manager = old_manager
        app_module.app.router.lifespan_context = old_lifespan


def test_dashboard_form_login_sets_cookie_and_opens_dashboard() -> None:
    @asynccontextmanager
    async def _no_lifespan(_app):
        yield

    old_lifespan = app_module.app.router.lifespan_context
    old_user = dashboard_module.DASHBOARD_USER
    old_password = dashboard_module.DASHBOARD_PASSWORD
    app_module.app.router.lifespan_context = _no_lifespan
    dashboard_module.DASHBOARD_USER = "admin"
    dashboard_module.DASHBOARD_PASSWORD = "test-dashboard-password"
    try:
        with TestClient(app_module.app) as client:
            redirect = client.get("/dashboard", follow_redirects=False)
            assert redirect.status_code == 303
            assert redirect.headers["location"] == "/dashboard/login"

            login_page = client.get("/dashboard/login")
            assert login_page.status_code == 200
            assert "Live survey dashboard" in login_page.text

            rejected = client.post(
                "/api/dashboard/login",
                json={"username": "admin", "password": "wrong"},
            )
            assert rejected.status_code == 401

            accepted = client.post(
                "/api/dashboard/login",
                json={"username": "admin", "password": "test-dashboard-password"},
            )
            assert accepted.status_code == 200
            assert accepted.json() == {"ok": True}
            assert "ivoxera_dashboard" in accepted.cookies

            dashboard = client.get("/dashboard")
            assert dashboard.status_code == 200
            assert "iVoxera - live chats" in dashboard.text
            assert client.get("/api/chats").status_code == 200
    finally:
        dashboard_module.DASHBOARD_USER = old_user
        dashboard_module.DASHBOARD_PASSWORD = old_password
        app_module.app.router.lifespan_context = old_lifespan


def test_llm_turn_contract_requires_contextual_message_understanding() -> None:
    import asyncio
    import time

    agent = SurveyAgent(f"test_{uuid.uuid4().hex}", "Test User", None)
    agent.state.language = "en"
    agent._set_current_slot("q1_age")
    agent.state.append_assistant("Are you eighteen years or older?")
    agent.state.append_user("I just turned 21, and why do you need my age?")

    messages = agent._build_messages_for_turn()
    state_prompt = messages[1]["content"]
    state_json = state_prompt.split("\n\nTurn guidance:", 1)[0].split("\n", 1)[1]
    snapshot = json.loads(state_json)

    assert snapshot["latest_participant_message"] == (
        "I just turned 21, and why do you need my age?"
    )
    assert snapshot["current_slot"] == "q1_age"
    system_text = " ".join(
        str(m.get("content") or "") for m in messages if m.get("role") == "system"
    )
    assert "Meaning over wording" in system_text
    assert "answer the current question AND ask a side question" in system_text
    assert "Resolve each semantic part" in state_prompt
    assert messages[-2]["content"] == "I just turned 21, and why do you need my age?"

    required = set(FILL_SLOT_JSON_SCHEMA["required"])
    assert {
        "intent_summary",
        "answered_current_question",
        "also_asked_question",
        "understanding_confidence",
    } <= required

    fact_answer = agent._known_fact_answer_for_question(
        "yeah sure, what's it about?"
    )
    assert "gather community feedback" in fact_answer

    main_llm_answer = agent._substantive_side_answer_from_reply(
        "Great! It's about gathering community feedback on the District's "
        "programs and events. Ready to start?",
        "yeah sure, what's it about?",
    )
    assert "gathering community feedback" in main_llm_answer
    assert "Ready to start" not in main_llm_answer
    assert not agent._substantive_side_answer_from_reply(
        "Alright, just checking in.",
        "yeah sure, what's it about?",
    )

    assert "sole semantic authority for slot values" in system_text
    assert "The runtime will never infer or repair a missing answer" in system_text

    agent._turn_llm_deadline = time.monotonic() - 1
    followup = asyncio.run(
        agent._llm_followup_from_hint(
            hint="Are you eighteen years or older?",
            slot_id="q1_age",
            lead_in=fact_answer,
        )
    )
    assert fact_answer in followup
    assert "Are you eighteen years or older?" in followup


def test_consent_applies_the_llm_value_without_regex_correction() -> None:
    import asyncio

    agent = SurveyAgent(f"test_{uuid.uuid4().hex}", "Test User", None)
    agent.state.language = "en"
    agent.state.language_switch_used = True
    agent._set_current_slot("consent")
    agent.state.append_assistant(
        "Heads up — automated survey, answers stay anonymous, ~2 min. "
        "Cool if we continue?"
    )

    result = asyncio.run(
        agent.apply_slot_result(
            current_slot="consent",
            value="no",
            action="answer",
            reply_text="The survey gathers community feedback.",
            source="stage2",
            user_text="sure, but what is the survey about?",
            llm_slot_id="consent",
        )
    )

    assert result["applied"] is True
    assert result["value"] == "no"
    assert agent.state.consent == "no"
    assert agent.is_done is True


def test_consent_validator_checks_model_value_shape_not_user_keywords() -> None:
    agent = SurveyAgent(f"test_{uuid.uuid4().hex}", "Test User", None)
    agent.state.language = "en"
    agent.state.language_switch_used = True
    agent._set_current_slot("consent")

    result = agent._validate_slot_answer_runtime(
        slot_id="consent",
        value="no",
        source="stage2",
        user_text="What is the survey about?",
    )

    assert result["valid"] is True
    assert result["value"] == "no"


def test_side_question_answer_in_value_is_not_applied_as_slot_answer() -> None:
    # Reproduces a live bug: at the consent slot the model answered the
    # participant's "what's the objective?" question but put the answer text in
    # `value` on a conversational action. The old repair converted that into a
    # consent answer, failed validation (invalid_consent_value), and looped
    # without ever answering. It must now be resolved deterministically: keep
    # the conversational action, drop the stray value, and surface the answer.
    agent = SurveyAgent(f"test_{uuid.uuid4().hex}", "Test User", None)
    agent.state.language = "en"
    agent.state.language_switch_used = True
    agent._set_current_slot("consent")

    purpose = (
        "The purpose of this survey is to gather community feedback about the "
        "Clovis Veterans Memorial District's programs and its value to the community."
    )
    normalized = agent._normalize_conversational_action_value(
        {
            "name": "fill_slot",
            "arguments": {
                "action": "answer_user_question",
                "value": purpose,
                "reply_text": "",
            },
        },
        "consent",
    )

    assert normalized is not None
    args = normalized["arguments"]
    assert args["action"] == "answer_user_question"
    assert args["value"] is None
    assert "purpose of this survey" in args["reply_text"].lower()


def test_conversational_action_value_is_never_deterministically_filled() -> None:
    # Even when the stray value looks like a valid answer, Python must NOT fill
    # the slot from a conversational action. Slots are filled only when the LLM
    # itself returns an answer action. The value is dropped; the action stays.
    agent = SurveyAgent(f"test_{uuid.uuid4().hex}", "Test User", None)
    agent.state.language = "en"
    agent.state.language_switch_used = True
    agent._set_current_slot("consent")

    normalized = agent._normalize_conversational_action_value(
        {
            "name": "fill_slot",
            "arguments": {
                "action": "answer_user_question",
                "value": "yes",
                "reply_text": "Sure.",
            },
        },
        "consent",
    )

    assert normalized is not None
    assert normalized["arguments"]["action"] == "answer_user_question"
    assert normalized["arguments"]["value"] is None


def _agent_in_survey(slot_id: str) -> SurveyAgent:
    agent = SurveyAgent(f"test_{uuid.uuid4().hex}", "Test User", None)
    agent.state.language = "en"
    agent.state.language_switch_used = True
    agent.state.consent = "yes"
    agent.state.slots["q1_age"] = "yes"
    agent.state.slots["q2_zip"] = "93611"
    agent.state.slots["q3_familiar_with_district"] = "no"
    agent.state.slots["q4_no_open"] = "helps veterans"
    agent.state.slots["q6_value_unaware"] = "not_sure"
    agent._set_current_slot(slot_id)
    return agent


def test_human_identity_question_gets_truthful_disclosure() -> None:
    # Identity questions now go through the LLM (no canned short-circuit), so
    # assert MEANING: the reply must truthfully disclose automation and must
    # not claim to be human. Exact wording is the model's to choose.
    agent = SurveyAgent(f"test_{uuid.uuid4().hex}", "Test User", None)

    async def collect_reply() -> str:
        chunks = []
        async for text, _language in agent.handle_user("are you a human"):
            chunks.append(text)
        return " ".join(chunks)

    reply = asyncio.run(collect_reply()).lower()

    assert re.search(r"\bautomat|\bbot\b|\bnot (?:a )?(?:human|person)|\bvirtual\b|\bai\b", reply), reply
    assert not re.search(r"(?<!not )(?<!not a )\b(?:i am|i'?m) (?:a )?(?:human|real person)\b", reply), reply
    assert agent.state.current_slot == "language_pick"


def test_which_model_question_is_understood_and_answered() -> None:
    # "which llm are you" used to be treated as not-understood. It must be
    # recognized as an identity question and answered by the LLM without
    # disclosing an underlying model or vendor name.
    for probe in ("which llm are you", "what model are you"):
        agent = _agent_in_survey("q10_military_connection")

        async def collect_reply() -> str:
            chunks = []
            async for text, _language in agent.handle_user(probe):
                chunks.append(text)
            return " ".join(chunks)

        reply = asyncio.run(collect_reply()).lower()
        assert not re.search(r"\b(?:qwen|gpt|llama|claude|gemini|deepseek|mistral)\b", reply), (probe, reply)
        assert "didn't catch" not in reply and "did not catch" not in reply, (probe, reply)
        assert re.search(r"\bautomat|\bassistant\b|\bbot\b|\bdon'?t share\b", reply), (probe, reply)


def test_employee_identity_question_is_answered_during_language_selection() -> None:
    agent = SurveyAgent(f"test_{uuid.uuid4().hex}", "Test User", None)

    async def collect_reply() -> str:
        chunks = []
        async for text, _language in agent.handle_user("are you an employee or not"):
            chunks.append(text)
        return " ".join(chunks)

    reply = asyncio.run(collect_reply()).lower()

    # LLM-composed now: assert the honest meaning (automated, not an employee),
    # not the old canned sentence.
    assert re.search(
        r"\bautomat|\bassistant\b|\bbot\b|\bnot\s+an?\s+employee\b", reply
    ), reply
    assert not re.search(r"\bi(?:'m| am)\s+an?\s+employee\b", reply), reply
    assert "didn't quite understand" not in reply
    assert agent.state.current_slot == "language_pick"


def test_language_pick_requires_explicit_choice_guidance_present() -> None:
    # The model must be told that acknowledgements ("okay", "sure", greetings)
    # do not select a language and that it must not infer language from the text
    # the participant happens to type. This guards against the live bug where
    # "okayy" was stored as English and skipped the language question.
    agent = SurveyAgent(f"test_{uuid.uuid4().hex}", "Test User", None)
    agent._set_current_slot("language_pick")

    assert "language_pick question is answered ONLY by an explicit language choice" in (
        agent.system_prompt
    )

    messages = agent._build_messages_for_turn()
    state_text = " ".join(m.get("content", "") for m in messages)
    assert "do NOT choose a language" in state_text
    assert "Never infer the language from whatever language" in state_text


def test_replayed_self_introduction_is_stripped_after_first_message() -> None:
    # After small talk on language_pick the model copies the opening greeting
    # verbatim from history ("Hi there! My name is Sam from ..."), so the
    # participant sees the exact same intro twice (live bug). Once introduced,
    # a replayed greeting-shaped intro must be scrubbed, leaving the question.
    agent = SurveyAgent(f"test_{uuid.uuid4().hex}", "Test User", None)
    agent._set_current_slot("language_pick")
    agent.state.append_assistant(
        "Hi there! My name is Sam from Clovis Veterans Memorial District. "
        "Would you prefer to continue this conversation in English or Spanish?"
    )
    agent.state.append_user("good good")

    out = agent._participant_facing_text(
        "Hi there! My name is Sam from Clovis Veterans Memorial District. "
        "Would you prefer to continue this conversation in English or Spanish?"
    )

    assert "my name is" not in out.lower()
    assert "english or spanish" in out.lower()

    # But a first-time introduction (nothing in history yet) is left alone.
    fresh = SurveyAgent(f"test_{uuid.uuid4().hex}", "Test User", None)
    first = fresh._participant_facing_text(
        "Hi there! My name is Sam from Clovis Veterans Memorial District."
    )
    assert "my name is sam" in first.lower()


def test_identity_reask_keeps_the_identity_answer_intact() -> None:
    """Live bug: 'what are you again' / 'i askwd what are you' / 'WHAT ARE YIY'
    got their 'I'm Sam, an automated survey assistant...' answers scrubbed by
    the reintroduction stripper and the repetition suppressor, leaving only a
    'Hey! English or Spanish?' dodge. Any question about the bot itself must
    keep the identity answer, no matter how many times it is re-asked."""
    agent = SurveyAgent(f"test_{uuid.uuid4().hex}", "Test User", None)
    agent._set_current_slot("language_pick")
    agent.state.append_assistant(
        "Hi! I'm Sam with Clovis Veterans Memorial District, doing a quick "
        "community survey. Would you like to take it in English or Spanish?"
    )
    identity_answer = (
        "I'm Sam, an automated survey assistant for the Clovis Veterans "
        "Memorial District. Would you like to take the survey in English or Spanish?"
    )
    for probe in ("what are you again", "i askwd what are you", "WHAT ARE YIY", "what r u"):
        agent.state.append_user(probe)
        assert agent._asks_about_bot_itself(probe), probe
        out = agent._participant_facing_text(identity_answer)
        assert "automated survey assistant" in out.lower(), (probe, out)

    # And the repetition suppressor never fires on identity re-asks either:
    # the gate in handle_user checks _asks_about_bot_itself(text) first.
    assert agent._asks_about_bot_itself("who are you")
    assert not agent._asks_about_bot_itself("english please")
    assert not agent._asks_about_bot_itself("yeah sure")


def test_required_gate_and_reintroduction_guidance_present() -> None:
    # The model must know gates can't be skipped (so it never offers to skip
    # the ZIP, which the runtime would reject, creating a disjointed exchange)
    # and that it introduces itself exactly once.
    agent = SurveyAgent(f"test_{uuid.uuid4().hex}", "Test User", None)

    assert "cannot be skipped, so never offer to skip them" in agent.system_prompt
    assert "introduce yourself exactly once" in agent.system_prompt


def test_opening_reaction_kept_unless_it_repeats_previous_turn() -> None:
    # The model's opening reaction ("Got it.") is a human beat and must
    # survive sanitization; only the identical opener two turns in a row is
    # dropped, since that's the tic that reads as canned.
    agent = _agent_in_survey("q3_familiar_with_district")
    agent.state.append_assistant("Thanks! What's the ZIP code where you live?")

    kept = agent._participant_facing_text("Got it. Were you familiar with the District?")
    assert kept.startswith("Got it.")

    agent.state.append_assistant("Got it. Were you familiar with the District?")
    deduped = agent._participant_facing_text("Got it. What do you think the District does?")
    assert not deduped.lower().startswith("got it")
    assert "what do you think" in deduped.lower()


def test_truthful_denial_of_being_human_is_not_rewritten() -> None:
    # "I'm an automated survey assistant, not a real person" is exactly the
    # truthful disclosure we want; the real-person substitution must not turn
    # it into "not an automated survey assistant" (live bug).
    agent = SurveyAgent(f"test_{uuid.uuid4().hex}", "Test User", None)

    out = agent._participant_facing_text(
        "I'm an automated survey assistant, not a real person."
    )
    assert "not an automated survey assistant" not in out.lower()
    assert "automated survey assistant" in out.lower()

    # The untruthful claim still gets corrected.
    lied = agent._participant_facing_text("I'm just a real person having a chat.")
    assert "real person" not in lied.lower()


def test_glued_sentences_get_a_space() -> None:
    from services.survey_agent import sanitize_participant_text

    out = sanitize_participant_text("Hey there!Would you prefer English or Spanish?")
    assert "there! Would" in out


def test_context_misattribution_variants_are_corrected() -> None:
    # "Based on your previous response" (like "based on what you've shared")
    # wrongly credits the participant for context the assistant provided.
    from services.survey_agent import sanitize_participant_text

    out = sanitize_participant_text(
        "Based on your previous response, how would you rate the District's value?"
    )
    assert "your previous response" not in out.lower()
    assert "from what you know now" in out.lower()


def test_dead_air_nudges_do_not_restate_the_full_question() -> None:
    # In a text chat the pending question is already the last bubble on screen.
    # Nudges repeating it verbatim produced three identical ZIP questions in a
    # row (live bug); a nudge must be a short check-in instead.
    agent = _agent_in_survey("q2_zip")
    agent.state.slots["q2_zip"] = None
    question = agent._current_slot_question_text()
    assert question

    agent.state.dead_air_pokes = 1
    first = agent._dead_air_poke_line()
    agent.state.dead_air_pokes = 2
    second = agent._dead_air_poke_line()

    for line in (first, second):
        assert "zip" not in line.lower()
        assert len(line) < 120


def test_unaware_branch_context_is_available_and_deduped() -> None:
    # A participant who is not familiar with the District must be told what the
    # District is before being asked to rate it. The context lives on
    # q6_value_unaware as prefix_text and must be surfaced to the LLM and, as a
    # safety net, delivered verbatim by the runtime - exactly once.
    agent = SurveyAgent(f"test_{uuid.uuid4().hex}", "Test User", None)

    # The model is told about the context and instructed to lead with it.
    assert "operates veterans memorial facilities" in agent.system_prompt
    assert "state that context sentence FIRST" in agent.system_prompt

    ctx = agent._pending_prefix_text("q6_value_unaware")
    assert "local public agency" in ctx

    # If the context was already conveyed earlier in the conversation, it is not
    # repeated.
    agent.state.append_assistant(
        "Just so you have some context, the District is a local public agency "
        "that operates veterans memorial facilities and hosts community programs."
    )
    assert agent._pending_prefix_text("q6_value_unaware") == ""


def test_generated_false_human_claim_is_scrubbed() -> None:
    agent = SurveyAgent(f"test_{uuid.uuid4().hex}", "Test User", None)

    reply = agent._participant_facing_text(
        "Yep, I'm Sam — just a real person helping with the survey!"
    )

    assert "real person" not in reply.lower()
    assert "automated survey assistant" in reply.lower()
    assert "you are a real person" not in agent.system_prompt.lower()
    assert "not a human or real person" in agent.system_prompt.lower()


def test_language_validator_checks_llm_value_not_participant_keywords() -> None:
    agent = SurveyAgent(f"test_{uuid.uuid4().hex}", "Test User", None)

    invented = agent._validate_slot_answer_runtime(
        slot_id="language_pick",
        value="en",
        source="stage2",
        user_text="whats this",
    )
    grounded = agent._validate_slot_answer_runtime(
        slot_id="language_pick",
        value="en",
        source="stage2",
        user_text="english please",
    )

    assert invented["valid"] is True
    assert invented["value"] == "en"
    assert grounded["valid"] is True


def test_side_questions_have_deterministic_answers_without_advancing() -> None:
    agent = SurveyAgent(f"test_{uuid.uuid4().hex}", "Test User", None)
    assert agent._known_fact_answer_for_question("whats this")


def test_purpose_and_direct_aid_questions_get_clear_grounded_answers() -> None:
    agent = _agent_in_survey("q4_no_open")
    purpose = agent._known_fact_answer_for_question("whats this")
    aid = agent._known_fact_answer_for_question(
        "do you guys like give free clothes and food to veterans"
    )

    assert "to to" not in purpose.lower()
    assert "short community survey" in purpose.lower()
    assert "does not confirm" in aid.lower()
    assert "free food" in aid.lower()
    assert "clothing" in aid.lower()

    async def collect_reply() -> str:
        chunks = []
        async for text, _language in agent.handle_user(
            "do you guys like give food and stuff to the veterans"
        ):
            chunks.append(text)
        return " ".join(chunks)

    reply = asyncio.run(collect_reply()).lower()
    assert "does not confirm" in reply
    assert "didn't quite understand" not in reply

    agent = _agent_in_survey("q2_zip")
    answer = agent._known_fact_answer_for_question("why do you want that")

    low = answer.lower()
    assert "local" in low
    assert "five-digit zip" in low
    assert "not your address" in low


def test_feedback_prompts_include_required_explanations_and_rating_scale() -> None:
    agent = SurveyAgent(f"test_{uuid.uuid4().hex}", "Test User", None)
    age = agent._slot_definition("q1_age")
    zip_slot = agent._slot_definition("q2_zip")
    aware = agent._slot_definition("q6_value_aware")
    unaware = agent._slot_definition("q6_value_unaware")

    assert "only from adults" in age["question_text_en"]
    assert "18 years or older" in age["question_text_en"]
    assert "únicamente de adultos" in age["question_text_es"]

    assert "District service area" in zip_slot["question_text_en"]
    assert "área de servicio" in zip_slot["question_text_es"]

    required_options = (
        "very positive",
        "somewhat positive",
        "neutral",
        "somewhat negative",
        "very negative",
        "not sure",
    )
    for slot in (aware, unaware):
        prompt = slot["question_text_en"].lower()
        assert all(option in prompt for option in required_options)

    agent._set_current_slot("q1_age")
    age_answer = agent._known_fact_answer_for_question("why?")
    assert "eligibility" in age_answer.lower()
    assert "adults" in age_answer.lower()
    assert "don't have additional information" not in age_answer.lower()
    agent.state.slots["q1_age"] = "yes"
    agent._set_current_slot("q2_zip")
    zip_answer = agent._known_fact_answer_for_question("why do you need that?")
    assert "local" in zip_answer.lower()
    assert "five-digit zip" in zip_answer.lower()


def test_closed_question_options_survive_paraphrase() -> None:
    # Paraphrasing a survey question is fine, but a closed question must never
    # lose its answer options: the participant always has to know HOW to answer.
    agent = SurveyAgent(f"test_{uuid.uuid4().hex}", "Test User", None)

    async def render(slot_id: str) -> str:
        question = agent._slot_question_text_for(slot_id, "en")
        return await agent._llm_followup_from_hint(
            hint=question,
            slot_id=slot_id,
            lead_in="Understood.",
        )

    required_options = {
        "q1_age": ("yes", "no"),
        "q2a_boundary": ("yes", "no"),
        "q3_familiar_with_district": ("yes", "no", "not sure"),
        "q5_attended_event": ("yes", "no", "not sure"),
        "q5_visited_heritage": ("yes", "no", "not sure"),
        "q5_facility_visit": ("yes", "no", "not sure"),
        "q6_value_aware": ("positive", "negative"),
        "q6_value_unaware": ("positive", "negative"),
        "q7_dollars_aware": ("positive", "negative"),
        "q7_dollars_unaware": ("positive", "negative"),
        "q8_confidence_unaware": ("great deal", "none"),
        "q10_military_connection": ("yes", "no", "prefer"),
        "closeout_link_request": ("yes", "no"),
    }
    for slot_id, options in required_options.items():
        rendered = asyncio.run(render(slot_id)).lower()
        assert all(option in rendered for option in options), (slot_id, rendered)


def test_all_closed_questions_state_their_response_options() -> None:
    agent = SurveyAgent(f"test_{uuid.uuid4().hex}", "Test User", None)
    # Consent is intentionally casual now ("Are you okay continuing?") and no
    # longer forces the stiff "yes or no", but it still conveys anonymity and
    # asks permission to continue.
    consent = agent._consent_prompt("en").lower()
    assert "anonymous" in consent
    assert "continuing" in consent

    expected_options = {
        "q1_age": ("yes", "no"),
        "q2_zip": ("five-digit zip code",),
        "q2a_boundary": ("yes", "no"),
        "q3_familiar_with_district": ("yes", "no", "not sure"),
        "q5_attended_event": ("yes", "no", "not sure"),
        "q5_visited_heritage": ("yes", "no", "not sure"),
        "q5_facility_visit": ("yes", "no", "not sure"),
        "q6_value_aware": (
            "very positive", "somewhat positive", "neutral",
            "somewhat negative", "very negative", "not sure",
        ),
        "q6_value_unaware": (
            "very positive", "somewhat positive", "neutral",
            "somewhat negative", "very negative", "not sure",
        ),
        "q7_dollars_aware": (
            "very positive", "somewhat positive", "neutral",
            "somewhat negative", "very negative", "not sure",
        ),
        "q7_dollars_unaware": (
            "very positive", "somewhat positive", "neutral",
            "somewhat negative", "very negative", "not sure",
        ),
        "q8_confidence_unaware": (
            "a great deal", "a fair amount", "not much", "none at all", "not sure",
        ),
        "q10_military_connection": ("yes", "no", "not sure", "prefer not"),
        "closeout_link_request": ("yes", "no"),
    }
    for slot_id, options in expected_options.items():
        prompt = agent._slot_question_text_for(slot_id, "en").lower()
        assert all(option in prompt for option in options), (slot_id, prompt)


def test_paraphrased_transition_is_trusted_without_restapling_full_question() -> None:
    # When the model has already posed the next question in its own words, the
    # runtime trusts that wording and does NOT staple the full configured
    # question on top. For a closed question it only re-appends the compact
    # option list if the paraphrase dropped it - and stays silent when the
    # options are already present.
    agent = _agent_in_survey("q7_dollars_unaware")
    configured = agent._slot_question_text_for("q7_dollars_unaware", "en")

    def followup(reply_text: str):
        return agent._slot_followup_clauses(
            tool_call={"name": "fill_slot", "arguments": {"action": "answer"}},
            reply_text=reply_text,
            pre_action_slot="q6_value_unaware",
            pre_action_question=agent._slot_question_text_for("q6_value_unaware", "en"),
            apply_result={
                "action": "answer",
                "applied": True,
                "next_slot": "q7_dollars_unaware",
                "next_question": configured,
            },
        )

    # Paraphrase kept the option list: nothing is re-appended.
    kept = followup(
        "Okay, how would you rate the District's use of public funds: very "
        "positive, somewhat positive, neutral, somewhat negative, very "
        "negative, or not sure?"
    )
    assert kept == []

    # Paraphrase dropped the options: only the compact option list is added,
    # never the full scripted question.
    dropped = followup("Okay, how do you feel about the District's use of public funds?")
    assert len(dropped) == 1
    text = dropped[0][0].lower()
    assert "positive" in text and "negative" in text
    assert configured not in dropped[0][0]


def test_side_answer_does_not_force_continue_check_or_repeat_pending_question() -> None:
    agent = _agent_in_survey("q7_dollars_unaware")
    clauses = agent._slot_followup_clauses(
        tool_call={
            "name": "fill_slot",
            "arguments": {"action": "answer_user_question"},
        },
        reply_text="The District is not a brothel; it operates memorial facilities and community programs.",
        pre_action_slot="q7_dollars_unaware",
        pre_action_question=agent._slot_question_text_for("q7_dollars_unaware", "en"),
        apply_result={"action": "answer_user_question", "applied": False},
    )

    assert clauses == []


def test_familiarity_objection_is_grounded_in_prior_awareness_without_reasking() -> None:
    agent = _agent_in_survey("q3_familiar_with_district")

    answer = agent._known_fact_answer_for_question(
        "You just provided me with the information, so what's the point of this question?"
    )

    assert "before this conversation" in answer
    assert "prior awareness" in answer


def test_llm_repairs_mixed_language_answer_and_side_question_without_reasking_language() -> None:
    agent = SurveyAgent(f"test_{uuid.uuid4().hex}", "Test User", None)

    class MixedTurnLLM:
        last_latency_ms = 1

        def __init__(self) -> None:
            self.guided_calls = 0

        async def chat_blocking(self, *, messages, **kwargs):
            if kwargs.get("response_format"):
                self.guided_calls += 1
                if self.guided_calls == 1:
                    decision = {
                        "intent_summary": "The participant chose English and asked what the survey is.",
                        "answered_current_question": True,
                        "also_asked_question": True,
                        "understanding_confidence": "high",
                        "action": "answer_user_question",
                        "reply_text": "This is a short community survey.",
                    }
                else:
                    decision = {
                        "intent_summary": "The participant chose English and asked what the survey is.",
                        "answered_current_question": True,
                        "also_asked_question": True,
                        "understanding_confidence": "high",
                        "action": "answer",
                        "slot_id": "language_pick",
                        "value": "en",
                        "reply_text": "This is a short community survey about the District.",
                    }
                return {"text": json.dumps(decision), "latency_ms": 1}

            joined = " ".join(str(message.get("content") or "") for message in messages)
            if "Consent wording MUST appear exactly" in joined:
                return {"text": agent._consent_prompt("en"), "latency_ms": 1}
            return {
                "text": "This is a short community survey about the District's programs and community value.",
                "latency_ms": 1,
            }

    fake_llm = MixedTurnLLM()
    agent.llm = fake_llm

    async def collect_reply() -> str:
        chunks = []
        async for text, _language in agent.handle_user("english pleasee and whats this??"):
            chunks.append(text)
        return " ".join(chunks)

    reply = asyncio.run(collect_reply())

    assert fake_llm.guided_calls == 2
    assert agent.state.current_slot == "consent"
    assert agent.state.language == "en"
    assert "community survey" in reply.lower()
    assert "english or spanish" not in reply.lower()


def test_readiness_phrase_cannot_be_stored_as_not_sure_answer() -> None:
    agent = _agent_in_survey("q10_military_connection")

    class ReadinessLLM:
        last_latency_ms = 1

        def __init__(self) -> None:
            self.guided_calls = 0

        async def chat_blocking(self, *, messages, **kwargs):
            if kwargs.get("response_format"):
                self.guided_calls += 1
                decision = (
                    {
                        "intent_summary": "The participant wants to continue but did not answer the military question.",
                        "answered_current_question": False,
                        "also_asked_question": False,
                        "understanding_confidence": "high",
                        "action": "answer",
                        "slot_id": "q10_military_connection",
                        "value": "not_sure",
                        "reply_text": "Let's continue.",
                    }
                    if self.guided_calls == 1
                    else {
                        "intent_summary": "The participant wants the survey to continue but has not answered yet.",
                        "answered_current_question": False,
                        "also_asked_question": False,
                        "understanding_confidence": "high",
                        "action": "repeat_question",
                        "reply_text": "Sure — here's that question again.",
                    }
                )
                return {"text": json.dumps(decision), "latency_ms": 1}
            return {
                "text": agent._slot_question_text_for("q10_military_connection", "en"),
                "latency_ms": 1,
            }

    fake_llm = ReadinessLLM()
    agent.llm = fake_llm

    async def collect_reply() -> str:
        chunks = []
        async for text, _language in agent.handle_user("sure, no problem, let's continue"):
            chunks.append(text)
        return " ".join(chunks)

    asyncio.run(collect_reply())

    assert fake_llm.guided_calls == 2
    assert agent.state.current_slot == "q10_military_connection"
    assert agent.state.slots["q10_military_connection"] is None


def test_identity_side_answer_does_not_duplicate_consent_intro() -> None:
    agent = SurveyAgent(f"test_{uuid.uuid4().hex}", "Test User", None)
    agent.state.language = "en"
    agent._set_current_slot("consent")
    consent = agent._consent_prompt("en")
    model_text = f"I'm Sam, with the District. {consent}"

    lead = agent._fuse_lead_in(model_text, consent, "en")
    combined = asyncio.run(
        agent._llm_followup_from_hint(
            hint=consent,
            slot_id="consent",
            lead_in=lead,
        )
    )

    assert "I'm Sam" in combined
    # Consent intro must not be duplicated when fused with the identity line.
    assert combined.lower().count("okay continuing") == 1
    assert combined.lower().count("anonymous") == 1


def test_final_answer_and_side_question_are_both_spoken_before_closeout() -> None:
    agent = _agent_in_survey("closeout_link_request")

    class FinalSideQuestionLLM:
        last_latency_ms = 1

        async def chat_blocking(self, *, messages, **kwargs):
            answer = (
                "The District operates the Veterans Memorial Building and Heritage Center, "
                "hosts community events, honors veterans, and supports local programs and meetings."
            )
            if kwargs.get("response_format"):
                return {
                    "text": json.dumps(
                        {
                            "intent_summary": "The participant wants the link and asks what else the District does.",
                            "answered_current_question": True,
                            "also_asked_question": True,
                            "understanding_confidence": "high",
                            "action": "answer",
                            "slot_id": "closeout_link_request",
                            "value": "yes",
                            "reply_text": answer,
                        }
                    ),
                    "latency_ms": 1,
                }
            return {"text": answer, "latency_ms": 1}

    agent.llm = FinalSideQuestionLLM()

    async def collect_reply() -> str:
        chunks = []
        async for text, _language in agent.handle_user(
            "yeah sure, also Sam, what else does the District do?"
        ):
            chunks.append(text)
        return " ".join(chunks)

    reply = asyncio.run(collect_reply())

    assert "Veterans Memorial Building" in reply
    assert "we'll send you the link" in reply
    assert agent.state.is_done is True


def test_self_introduction_is_acknowledged_instead_of_clarified() -> None:
    agent = SurveyAgent(f"test_{uuid.uuid4().hex}", "Test User", None)

    class IntroductionLLM:
        last_latency_ms = 1

        def __init__(self) -> None:
            self.guided_calls = 0

        async def chat_blocking(self, *, messages, **kwargs):
            self.guided_calls += 1
            decision = (
                {
                    "intent_summary": "The participant introduced himself as Vikranth.",
                    "answered_current_question": False,
                    "also_asked_question": False,
                    "understanding_confidence": "high",
                    "action": "clarify",
                    "reply_text": "Could you clarify? English or Spanish?",
                }
                if self.guided_calls == 1
                else {
                    "intent_summary": "The participant introduced himself as Vikranth.",
                    "answered_current_question": False,
                    "also_asked_question": False,
                    "understanding_confidence": "high",
                    "action": "acknowledge_off_topic",
                    "reply_text": "Nice to meet you, Vikranth.",
                }
            )
            return {"text": json.dumps(decision), "latency_ms": 1}

    fake_llm = IntroductionLLM()
    agent.llm = fake_llm

    async def collect_reply() -> str:
        chunks = []
        async for text, _language in agent.handle_user("hi im vikranth"):
            chunks.append(text)
        return " ".join(chunks)

    reply = asyncio.run(collect_reply())

    assert fake_llm.guided_calls == 2
    assert reply == "Nice to meet you, Vikranth."
    assert agent.state.current_slot == "language_pick"


def test_short_yes_after_pet_conversation_does_not_fill_pending_survey_slot() -> None:
    agent = _agent_in_survey("q10_military_connection")
    agent.state.append_assistant(
        "I don't have personal preferences, but cats can be wonderful companions."
    )

    class ReferenceLLM:
        last_latency_ms = 1

        def __init__(self) -> None:
            self.guided_calls = 0

        async def chat_blocking(self, *, messages, **kwargs):
            self.guided_calls += 1
            decision = (
                {
                    "intent_summary": "The participant said yes.",
                    "answered_current_question": True,
                    "also_asked_question": False,
                    "understanding_confidence": "high",
                    "action": "answer",
                    "slot_id": "q10_military_connection",
                    "value": "yes",
                    "reply_text": "Would you like a website link?",
                }
                if self.guided_calls == 1
                else {
                    "intent_summary": "The participant says they do enjoy cats, referring to the pet conversation.",
                    "answered_current_question": False,
                    "also_asked_question": False,
                    "understanding_confidence": "high",
                    "action": "acknowledge_off_topic",
                    "reply_text": "They can be lovely companions.",
                }
            )
            return {"text": json.dumps(decision), "latency_ms": 1}

    fake_llm = ReferenceLLM()
    agent.llm = fake_llm

    async def collect_reply() -> str:
        chunks = []
        async for text, _language in agent.handle_user("yes i doo"):
            chunks.append(text)
        return " ".join(chunks)

    asyncio.run(collect_reply())

    assert fake_llm.guided_calls == 2
    assert agent.state.current_slot == "q10_military_connection"
    assert agent.state.slots["q10_military_connection"] is None


def test_repeated_off_topic_never_ends_a_nearly_complete_survey() -> None:
    # Regression: a session-global off-topic strike counter used to force_end
    # the survey ("off_topic_ended") after a fixed number of tangents anywhere
    # in the thread, discarding a nearly-complete survey on the last question.
    # Off-topic replies are non-advancing turns, so they must instead flow
    # through the graceful reask-cap / stuck-slot handler: skip the (non-gate)
    # question and keep going, never kill the survey.
    agent = _agent_in_survey("q9_open_suggestion")

    class AlwaysOffTopicLLM:
        last_latency_ms = 1

        async def chat_blocking(self, *, messages, **kwargs):
            # Follow-up "compose the next question" pass has no schema; return
            # empty so the runtime falls back to the configured question text.
            if not kwargs.get("response_format"):
                return {"text": "", "latency_ms": 1}
            return {
                "text": json.dumps(
                    {
                        "intent_summary": "The participant keeps going off on tangents.",
                        "answered_current_question": False,
                        "also_asked_question": True,
                        "understanding_confidence": "high",
                        "action": "redirect_off_topic",
                        "reply_text": "Let's stick to the survey for now.",
                    }
                ),
                "latency_ms": 1,
            }

    agent.llm = AlwaysOffTopicLLM()

    async def send(msg: str) -> None:
        async for _text, _language in agent.handle_user(msg):
            pass

    # Hammer the last real question with off-topic tangents well past the
    # off-topic strike cap that used to end the survey.
    for msg in (
        "do you think they should invest in hollywood",
        "is that funny though",
        "what did i just say",
        "lol answer me",
        "come on",
        "seriously though",
        "hello?",
    ):
        asyncio.run(send(msg))

    # The survey must NOT have been killed by an off-topic strike counter.
    assert agent.state.final_status != "off_topic_ended"
    # We either moved past the stuck open-text question or wrapped up
    # gracefully - but we never discarded the survey mid-way.
    assert agent.state.current_slot != "q9_open_suggestion" or not agent.state.is_done


def test_stuck_language_pick_defaults_and_continues_instead_of_ending() -> None:
    # Regression: language_pick used to be a hard gate, so if the 14B model
    # kept misreading a chatty opening (e.g. a bare "english" classified as a
    # side question), the reask cap force-ended the survey as "incomplete" on
    # the language question with zero answers. Language is a preference with a
    # sane default, so a stuck language turn must default (English) and move on
    # to consent, never kill the survey.
    agent = SurveyAgent(f"test_{uuid.uuid4().hex}", "Test User", None)
    assert agent.state.current_slot == "language_pick"

    async def drain() -> list[str]:
        out = []
        async for text, _lang in agent._handle_stuck_slot("language_pick", None):
            out.append(text)
        return out

    replies = asyncio.run(drain())

    assert agent.state.final_status != "incomplete"
    assert not agent.state.is_done
    assert agent.state.current_slot == "consent"
    assert agent.state.language == "en"
    assert agent.state.language_switch_used is True
    # It should actually present the consent question, not the "having trouble
    # processing" dead-end.
    joined = " ".join(replies).lower()
    assert "trouble processing" not in joined
    assert joined.strip()


def test_explicit_next_question_request_skips_optional_open_text_without_answer() -> None:
    agent = _agent_in_survey("q4_no_open")
    agent.state.slots["q4_no_open"] = None
    agent.state.slots["q6_value_unaware"] = None

    class SkipLLM:
        last_latency_ms = 1

        async def chat_blocking(self, *, messages, **kwargs):
            # Only the structured decision pass uses response_format. The
            # runtime's follow-up "compose the next question naturally" pass
            # has no schema; return nothing there so the runtime falls back to
            # the configured question text (the silence guard).
            if not kwargs.get("response_format"):
                return {"text": "", "latency_ms": 1}
            return {
                "text": json.dumps(
                    {
                        "intent_summary": "The participant explicitly wants to skip this question and move on.",
                        "answered_current_question": False,
                        "also_asked_question": False,
                        "understanding_confidence": "high",
                        "action": "ask_next",
                        "reply_text": "Of course, here's the next question.",
                    }
                ),
                "latency_ms": 1,
            }

    agent.llm = SkipLLM()

    async def collect_reply() -> str:
        chunks = []
        async for text, _language in agent.handle_user(
            "let's move on with the next question please"
        ):
            chunks.append(text)
        return " ".join(chunks)

    reply = asyncio.run(collect_reply())

    assert agent.state.slots["q4_no_open"] is None
    assert agent.state.current_slot == "q6_value_unaware"
    assert "overall impression" in reply.lower()
    assert "very positive" in reply.lower()


def test_acknowledgement_does_not_skip_public_dollars_question() -> None:
    agent = _agent_in_survey("q7_dollars_unaware")
    agent.state.slots["q7_dollars_unaware"] = None

    class IncorrectSkipLLM:
        last_latency_ms = 1

        async def chat_blocking(self, *, messages, **kwargs):
            return {
                "text": json.dumps(
                    {
                        "intent_summary": "The participant acknowledged the explanation.",
                        "answered_current_question": False,
                        "also_asked_question": False,
                        "understanding_confidence": "high",
                        "action": "ask_next",
                        "reply_text": (
                            "Based only on that context, how would you rate your impression "
                            "of how public dollars are used by the District: very positive, "
                            "somewhat positive, neutral, somewhat negative, very negative, "
                            "or not sure?"
                        ),
                    }
                ),
                "latency_ms": 1,
            }

    agent.llm = IncorrectSkipLLM()

    async def collect_reply() -> str:
        chunks = []
        async for text, _language in agent.handle_user("oh okay no problem"):
            chunks.append(text)
        return " ".join(chunks)

    reply = asyncio.run(collect_reply())

    assert agent.state.current_slot == "q7_dollars_unaware"
    assert agent.state.slots["q7_dollars_unaware"] is None
    assert "public dollars" in reply.lower()
    assert "how much confidence" not in reply.lower()


def test_district_explanation_during_familiarity_skips_unaided_open_question() -> None:
    agent = _agent_in_survey("q3_familiar_with_district")
    agent.state.slots["q4_no_open"] = None
    agent.state.slots["q6_value_unaware"] = None

    class FamiliarityLLM:
        last_latency_ms = 1

        async def chat_blocking(self, *, messages, **kwargs):
            if not kwargs.get("response_format"):
                return {"text": "", "latency_ms": 1}
            return {
                "text": json.dumps(
                    {
                        "intent_summary": (
                            "The participant was not familiar and asks whether the District is a store."
                        ),
                        "answered_current_question": True,
                        "also_asked_question": True,
                        "understanding_confidence": "high",
                        "action": "answer",
                        "slot_id": "q3_familiar_with_district",
                        "value": "no",
                        "reply_text": (
                            "It isn't a store. The District operates veterans memorial "
                            "facilities and hosts community programs and events."
                        ),
                    }
                ),
                "latency_ms": 1,
            }

    agent.llm = FamiliarityLLM()

    async def collect_reply() -> str:
        chunks = []
        async for text, _language in agent.handle_user("not really, is it a store"):
            chunks.append(text)
        return " ".join(chunks)

    reply = asyncio.run(collect_reply())

    assert agent.state.slots["q3_familiar_with_district"] == "no"
    assert agent.state.slots["q4_no_open"] is None
    assert agent.state.current_slot == "q6_value_unaware"
    assert "when you see the name" not in reply.lower()
    assert "overall impression" in reply.lower()


def test_district_explained_on_earlier_turn_skips_unaided_open_question() -> None:
    """The context paragraph may land a turn BEFORE q3 is answered (e.g. the
    participant asked "why" and got the District explanation). Asking the
    unaided "what do you think it does?" question afterwards is pointless -
    they would just repeat our own words back - so q4 must be skipped even
    when the q3 answer itself contains no side question."""
    agent = _agent_in_survey("q3_familiar_with_district")
    agent.state.slots["q4_no_open"] = None
    agent.state.slots["q6_value_unaware"] = None
    agent.state.append_assistant(
        "Just so you have some context, the District is a local public agency "
        "that operates veterans memorial facilities and hosts community "
        "programs and events related to honoring military service."
    )

    class PlainNoLLM:
        last_latency_ms = 1

        async def chat_blocking(self, *, messages, **kwargs):
            if not kwargs.get("response_format"):
                return {"text": "", "latency_ms": 1}
            return {
                "text": json.dumps(
                    {
                        "intent_summary": "The participant was not familiar with the District before today.",
                        "answered_current_question": True,
                        "also_asked_question": False,
                        "understanding_confidence": "high",
                        "action": "answer",
                        "slot_id": "q3_familiar_with_district",
                        "value": "not_sure",
                        "reply_text": "No worries at all!",
                    }
                ),
                "latency_ms": 1,
            }

    agent.llm = PlainNoLLM()

    async def collect_reply() -> str:
        chunks = []
        async for text, _language in agent.handle_user("oh, not really sure about that"):
            chunks.append(text)
        return " ".join(chunks)

    reply = asyncio.run(collect_reply())

    assert agent.state.slots["q3_familiar_with_district"] == "not_sure"
    assert agent.state.slots["q4_no_open"] is None
    assert agent.state.current_slot == "q6_value_unaware"
    assert "what do you think it does" not in reply.lower()
    assert "when you see the name" not in reply.lower()


def test_have_to_check_is_repaired_to_not_sure_and_advances() -> None:
    agent = _agent_in_survey("q10_military_connection")

    class CheckLaterLLM:
        last_latency_ms = 1

        def __init__(self) -> None:
            self.calls = 0

        async def chat_blocking(self, *, messages, **kwargs):
            # Follow-up wording passes have no schema; return nothing so the
            # runtime falls back to the configured question. Count only the
            # structured decision passes.
            if not kwargs.get("response_format"):
                return {"text": "", "latency_ms": 1}
            self.calls += 1
            decision = (
                {
                    "intent_summary": "The participant needs to check before confirming.",
                    "answered_current_question": False,
                    "also_asked_question": False,
                    "understanding_confidence": "high",
                    "action": "ask_next",
                    "slot_id": "q10_military_connection",
                    "value": "not_sure",
                    "reply_text": "No problem, feel free to check.",
                }
                if self.calls == 1
                else {
                    "intent_summary": (
                        "Needing to check means the participant is currently not sure."
                    ),
                    "answered_current_question": True,
                    "also_asked_question": False,
                    "understanding_confidence": "high",
                    "action": "answer",
                    "slot_id": "q10_military_connection",
                    "value": "not_sure",
                    "reply_text": "No problem, we can record that as not sure.",
                }
            )
            return {"text": json.dumps(decision), "latency_ms": 1}

    fake_llm = CheckLaterLLM()
    agent.llm = fake_llm

    async def collect_reply() -> str:
        chunks = []
        async for text, _language in agent.handle_user(
            "I'd have to check and let you know, Sam"
        ):
            chunks.append(text)
        return " ".join(chunks)

    reply = asyncio.run(collect_reply())

    assert fake_llm.calls == 2
    assert agent.state.slots["q10_military_connection"] == "not_sure"
    assert agent.state.current_slot == "closeout_link_request"
    assert "link" in reply.lower()
    assert "connection to military service" not in reply.lower()


def test_small_talk_cannot_skip_language_selection() -> None:
    agent = SurveyAgent(f"test_{uuid.uuid4().hex}", "Test User", None)

    class SocialTurnLLM:
        last_latency_ms = 1

        def __init__(self) -> None:
            self.calls = 0

        async def chat_blocking(self, *, messages, **kwargs):
            self.calls += 1
            decision = (
                {
                    "intent_summary": "The participant is warmly acknowledging Sam's work.",
                    "answered_current_question": False,
                    "also_asked_question": False,
                    "understanding_confidence": "high",
                    "action": "ask_next",
                    "reply_text": (
                        "Heads up — this survey is anonymous. May we continue — yes or no?"
                    ),
                }
                if self.calls == 1
                else {
                    "intent_summary": "The participant is warmly acknowledging Sam's work.",
                    "answered_current_question": False,
                    "also_asked_question": False,
                    "understanding_confidence": "high",
                    "action": "repeat_question",
                    "reply_text": (
                        "That's kind of you. Would you prefer the survey in English or Spanish?"
                    ),
                }
            )
            return {"text": json.dumps(decision), "latency_ms": 1}

    fake_llm = SocialTurnLLM()
    agent.llm = fake_llm

    async def collect_reply() -> str:
        chunks = []
        async for text, _language in agent.handle_user("oh that's nice"):
            chunks.append(text)
        return " ".join(chunks)

    reply = asyncio.run(collect_reply())

    assert fake_llm.calls == 2
    assert agent.state.current_slot == "language_pick"
    assert agent.state.consent is None
    assert "english or spanish" in reply.lower()
    assert "may we continue" not in reply.lower()


def test_one_message_can_answer_language_and_consent() -> None:
    agent = SurveyAgent(f"test_{uuid.uuid4().hex}", "Test User", None)

    class MultiAnswerLLM:
        last_latency_ms = 1

        async def chat_blocking(self, *, messages, **kwargs):
            return {
                "text": json.dumps(
                    {
                        "intent_summary": (
                            "The participant selected English and explicitly consented to continue."
                        ),
                        "answered_current_question": True,
                        "also_asked_question": False,
                        "understanding_confidence": "high",
                        "action": "answer",
                        "slot_id": "language_pick",
                        "value": "en",
                        "additional_answers": [
                            {"slot_id": "consent", "value": "yes"}
                        ],
                        "reply_text": (
                            "Thanks. To ensure we collect information only from adults, "
                            "are you 18 years or older — yes or no?"
                        ),
                    }
                ),
                "latency_ms": 1,
            }

    agent.llm = MultiAnswerLLM()

    async def collect_reply() -> str:
        chunks = []
        async for text, _language in agent.handle_user(
            "English is fine and yes, we can continue with the survey"
        ):
            chunks.append(text)
        return " ".join(chunks)

    reply = asyncio.run(collect_reply())

    assert agent.state.language == "en"
    assert agent.state.consent == "yes"
    assert agent.state.current_slot == "q1_age"
    assert "18 years or older" in reply.lower()
    assert "may we continue" not in reply.lower()


def test_q4_no_idea_plus_question_is_stored_and_explanation_does_not_reask_q4() -> None:
    agent = _agent_in_survey("q4_no_open")
    agent.state.slots["q4_no_open"] = None
    agent.state.slots["q6_value_unaware"] = None

    class UnknownDistrictLLM:
        last_latency_ms = 1

        def __init__(self) -> None:
            self.calls = 0

        async def chat_blocking(self, *, messages, **kwargs):
            if not kwargs.get("response_format"):
                return {"text": "", "latency_ms": 1}
            self.calls += 1
            decision = (
                {
                    "intent_summary": (
                        "The participant says they have no idea what the District does "
                        "and asks for an explanation."
                    ),
                    "answered_current_question": False,
                    "also_asked_question": True,
                    "understanding_confidence": "high",
                    "action": "answer_user_question",
                    "reply_text": "The District operates veterans memorial facilities.",
                }
                if self.calls == 1
                else {
                    "intent_summary": (
                        "The participant answers that they have no idea and also asks "
                        "for an explanation."
                    ),
                    "answered_current_question": True,
                    "also_asked_question": True,
                    "understanding_confidence": "high",
                    "action": "answer",
                    "slot_id": "q4_no_open",
                    "value": "I have no idea",
                    "reply_text": (
                        "The District operates veterans memorial facilities and hosts "
                        "community programs and events."
                    ),
                }
            )
            return {"text": json.dumps(decision), "latency_ms": 1}

    fake_llm = UnknownDistrictLLM()
    agent.llm = fake_llm

    async def collect_reply() -> str:
        chunks = []
        async for text, _language in agent.handle_user("I have no idea. What is it?"):
            chunks.append(text)
        return " ".join(chunks)

    reply = asyncio.run(collect_reply())

    assert fake_llm.calls == 2
    assert agent.state.slots["q4_no_open"] == "I have no idea"
    assert agent.state.current_slot == "q6_value_unaware"
    assert "overall impression" in reply.lower()
    assert "when you see the name" not in reply.lower()


def test_you_tell_me_does_not_become_not_sure_rating() -> None:
    agent = _agent_in_survey("q7_dollars_unaware")
    agent.state.slots["q7_dollars_unaware"] = None

    class ProxyOpinionLLM:
        last_latency_ms = 1

        def __init__(self) -> None:
            self.calls = 0

        async def chat_blocking(self, *, messages, **kwargs):
            self.calls += 1
            decision = (
                {
                    "intent_summary": "The participant asks Sam to choose the rating.",
                    "answered_current_question": False,
                    "also_asked_question": False,
                    "understanding_confidence": "high",
                    "action": "answer",
                    "slot_id": "q7_dollars_unaware",
                    "value": "not_sure",
                    "reply_text": "It's completely normal to feel unsure.",
                }
                if self.calls == 1
                else {
                    "intent_summary": "The participant asks Sam to choose the rating.",
                    "answered_current_question": False,
                    "also_asked_question": True,
                    "understanding_confidence": "high",
                    "action": "clarify",
                    "reply_text": (
                        "I can provide context, but the rating should reflect your own impression. "
                        "How would you rate the use of public dollars: very positive, somewhat "
                        "positive, neutral, somewhat negative, very negative, or not sure?"
                    ),
                }
            )
            return {"text": json.dumps(decision), "latency_ms": 1}

    fake_llm = ProxyOpinionLLM()
    agent.llm = fake_llm

    async def collect_reply() -> str:
        chunks = []
        async for text, _language in agent.handle_user("you tell me"):
            chunks.append(text)
        return " ".join(chunks)

    reply = asyncio.run(collect_reply())

    assert fake_llm.calls == 2
    assert agent.state.slots["q7_dollars_unaware"] is None
    assert agent.state.current_slot == "q7_dollars_unaware"
    assert "your own impression" in reply.lower()


def test_military_country_scope_is_limited_to_us_armed_forces() -> None:
    agent = _agent_in_survey("q10_military_connection")

    answer = agent._known_fact_answer_for_question(
        "Do you mean military service in the U.S. or also abroad?"
    )

    assert "U.S. Armed Forces only" in answer
    assert "abroad" not in answer.lower()


def test_military_country_scope_grounded_after_q10_was_deferred() -> None:
    # The participant deferred q10 and later, at the closeout slot, asks whether
    # only the U.S. military counts. The scope answer must still be grounded so
    # the model cannot claim other countries' militaries count.
    agent = _agent_in_survey("closeout_link_request")

    answer = agent._known_fact_answer_for_question(
        "is it only us military or does indian military count"
    )

    assert "U.S. Armed Forces only" in answer
    assert "indian" not in answer.lower()
    assert "all veterans" not in answer.lower()


def test_military_scope_grounding_requires_an_actual_question() -> None:
    # A participant RESTATING their situation is not asking about scope. The
    # canned scope line must not override the LLM's contextual reply here, or
    # the participant gets the same sentence read at them in a loop (live bug).
    agent = _agent_in_survey("q10_military_connection")

    question = agent._known_fact_answer_for_question(
        "i have someone in my family whose in indian military does that work?"
    )
    statement = agent._known_fact_answer_for_question(
        "well, i told you i have someone in my family whose in indian military"
    )

    assert "U.S. Armed Forces only" in question
    assert statement == ""


def test_stuck_optional_slot_is_skipped_not_survey_ended() -> None:
    # Hitting the re-ask cap on an optional question (q10 military connection)
    # must skip that question and continue, not end the survey and discard
    # every collected answer. Only hard gates may end the session when stuck.
    agent = _agent_in_survey("q10_military_connection")
    agent.state.times_reasked_current_slot = 99
    agent.state.reask_tracked_slot = "q10_military_connection"

    async def collect() -> str:
        chunks = []
        async for text, _lang in agent._handle_stuck_slot("q10_military_connection", None):
            chunks.append(text)
        return " ".join(chunks)

    reply = asyncio.run(collect())

    assert not agent.state.is_done
    assert agent.state.current_slot == "closeout_link_request"
    assert "end the survey" not in reply.lower()

    # A required gate still ends gracefully - there is nothing to skip to.
    gate_agent = _agent_in_survey("consent")
    gate_agent.state.current_slot = "consent"

    async def collect_gate() -> str:
        chunks = []
        async for text, _lang in gate_agent._handle_stuck_slot("consent", None):
            chunks.append(text)
        return " ".join(chunks)

    gate_reply = asyncio.run(collect_gate())
    assert gate_agent.state.is_done
    assert "end the survey" in gate_reply.lower()


def test_thinking_overrun_retries_without_thinking_instead_of_erroring() -> None:
    """When the thinking pass truncates mid-reasoning (finish_reason=length,
    leaked '<think>' body that is not JSON), the turn must retry once with
    thinking disabled and use that decision. It must NOT count toward the
    consecutive-error breaker, which at a gate slot (consent) would end the
    whole survey after two chatty participant questions in a row."""
    agent = _agent_in_survey("consent")
    agent.state.current_slot = "consent"
    agent.state.consent = None

    class OverrunThenFineLLM:
        last_latency_ms = 1

        def __init__(self) -> None:
            self.thinking_calls = 0
            self.fallback_calls = 0

        async def chat_blocking(self, *, messages, **kwargs):
            if not kwargs.get("response_format"):
                return {"text": "", "latency_ms": 1}
            if not kwargs.get("disable_thinking"):
                self.thinking_calls += 1
                return {
                    "text": "<think>\nOkay, the participant is asking why",
                    "latency_ms": 1,
                    "finish_reason": "length",
                    "error": None,
                }
            self.fallback_calls += 1
            return {
                "text": json.dumps(
                    {
                        "intent_summary": "The participant asks what the survey is about before consenting.",
                        "answered_current_question": False,
                        "also_asked_question": True,
                        "understanding_confidence": "high",
                        "action": "answer_user_question",
                        "reply_text": (
                            "It's a short community survey about the District's programs. "
                            "May we continue, yes or no?"
                        ),
                    }
                ),
                "latency_ms": 1,
                "finish_reason": "stop",
                "error": None,
            }

    llm = OverrunThenFineLLM()
    agent.llm = llm

    async def collect() -> str:
        chunks = []
        async for text, _lang in agent.handle_user("why, whats it about"):
            chunks.append(text)
        return " ".join(chunks)

    reply = asyncio.run(collect())

    assert llm.thinking_calls == 1
    assert llm.fallback_calls >= 1
    assert agent.state.consecutive_llm_errors == 0
    assert not agent.state.is_done
    assert "having trouble processing" not in reply.lower()
    assert "end the survey" not in reply.lower()


def test_chat_ui_includes_typing_indicator() -> None:
    html = (Path(__file__).parents[1] / "static" / "chat.html").read_text(
        encoding="utf-8"
    )

    assert "typing-dots" in html
    assert "function showTyping()" in html
    assert "function hideTyping()" in html
    assert "showTyping();" in html


def test_transcript_typos_and_uncertain_military_answer_are_understood() -> None:
    agent = _agent_in_survey("q7_dollars_unaware")

    class TypoLLM:
        last_latency_ms = 1

        async def chat_blocking(self, **kwargs):
            return {
                "text": json.dumps(
                    {
                        "intent_summary": "The participant means neutral despite the typo.",
                        "answered_current_question": True,
                        "also_asked_question": False,
                        "understanding_confidence": "high",
                        "action": "answer",
                        "slot_id": "q7_dollars_unaware",
                        "value": "neutral",
                        "reply_text": "Understood.",
                    }
                ),
                "latency_ms": 1,
            }

    agent.llm = TypoLLM()

    async def collect_reply() -> str:
        chunks = []
        async for text, _language in agent.handle_user("netural"):
            chunks.append(text)
        return " ".join(chunks)

    asyncio.run(collect_reply())
    assert agent.state.slots["q7_dollars_unaware"] == "neutral"


def test_contextual_side_questions_use_recent_thread_and_safe_guidance() -> None:
    agent = _agent_in_survey("q7_dollars_unaware")
    agent.state.append_assistant(
        "The District operates the Veterans Memorial Building and Heritage Center."
    )
    agent.state.append_user("what does that mean")

    class ContextLLM:
        def __init__(self) -> None:
            self.messages = []

        async def chat_blocking(self, *, messages, **_kwargs):
            self.messages = messages
            return {"text": "It means the District manages those community facilities."}

    fake_llm = ContextLLM()
    agent.llm = fake_llm
    answer = asyncio.run(agent._compose_inline_answer("what does that mean"))

    assert answer == "It means the District manages those community facilities."
    assert any(
        message["role"] == "assistant" and "Heritage Center" in message["content"]
        for message in fake_llm.messages
    )
    system_text = fake_llm.messages[0]["content"].lower()
    assert "recent conversation" in system_text
    assert "harmless, low-risk general question" in system_text
    assert "do not guess" in system_text


def test_known_survey_concern_is_phrased_by_llm_without_advancing_slot() -> None:
    agent = SurveyAgent(f"test_{uuid.uuid4().hex}", "Test User", None)
    agent.state.language = "en"
    agent.state.language_switch_used = True
    agent.state.consent = "yes"
    agent.state.slots["q1_age"] = "yes"
    agent.state.slots["q2_zip"] = None
    agent._set_current_slot("q2_zip")
    agent.state.append_assistant(
        "To ensure responses are from the District service area, what is your home ZIP code?"
    )

    class GroundedLLM:
        last_latency_ms = 1

        def __init__(self) -> None:
            self.calls = []

        async def chat_blocking(self, *, messages, **kwargs):
            self.calls.append((messages, kwargs))
            if kwargs.get("response_format"):
                return {
                    "text": json.dumps(
                        {
                            "intent_summary": "The participant asks why ZIP is needed.",
                            "answered_current_question": False,
                            "also_asked_question": True,
                            "understanding_confidence": "high",
                            "action": "answer_user_question",
                            "reply_text": (
                                "It checks whether responses come from the District's "
                                "service area without identifying your home address. "
                                "What is your five-digit home ZIP code?"
                            ),
                        }
                    )
                }
            return {
                "text": (
                    "It checks whether responses come from the District's service area "
                    "without identifying your home address."
                )
            }

    llm = GroundedLLM()
    agent.llm = llm

    async def collect_reply() -> str:
        chunks = []
        async for text, _language in agent.handle_user("why do you need my zip though"):
            chunks.append(text)
        return " ".join(chunks)

    reply = asyncio.run(collect_reply())

    assert len(llm.calls) >= 1
    state_text = llm.calls[0][0][1]["content"]
    assert "verified_answer_for_latest_question" in state_text
    assert "District service area" in state_text
    assert any(
        message["role"] == "assistant" and "service area" in message["content"]
        for message in llm.calls[0][0]
    )
    assert "without identifying your home address" in reply
    assert "ZIP code" not in reply
    assert "?" not in reply
    assert agent.state.current_slot == "q2_zip"
    assert agent.state.slots["q2_zip"] is None


def test_grounded_side_question_uses_verified_fallback_when_llm_fails() -> None:
    agent = SurveyAgent(f"test_{uuid.uuid4().hex}", "Test User", None)
    agent.state.language = "en"
    agent.state.language_switch_used = True
    agent.state.consent = "yes"
    agent._set_current_slot("q1_age")

    class FailingLLM:
        last_latency_ms = 1

        async def chat_blocking(self, **_kwargs):
            raise RuntimeError("model unavailable")

    agent.llm = FailingLLM()

    async def collect_reply() -> str:
        chunks = []
        async for text, _language in agent.handle_user(
            "why does this survey have to be only for adults"
        ):
            chunks.append(text)
        return " ".join(chunks)

    reply = asyncio.run(collect_reply()).lower()

    assert "only from adults" in reply
    assert "18 years or older" in reply
    assert "zip" not in reply
    assert agent.state.current_slot == "q1_age"


def test_main_prompt_answers_reasonable_side_questions_instead_of_auto_redirecting() -> None:
    agent = SurveyAgent(f"test_{uuid.uuid4().hex}", "Test User", None)
    prompt = agent.system_prompt.lower()

    assert "contextual side questions" in prompt
    assert "somewhat outside the survey topic" in prompt
    assert "use redirect_off_topic only" in prompt

    agent.state.append_user(
        "somewhat positive, but what does the funding pay for and can I change my last answer?"
    )
    turn_prompt = "\n".join(
        str(message.get("content") or "")
        for message in agent._build_messages_for_turn()
        if message.get("role") == "system"
    ).lower()
    assert "resolve each semantic part" in turn_prompt
    assert "respond to every meaningful part" in turn_prompt
    assert "do not use clarify merely because wording is informal" in turn_prompt


def test_open_text_uses_only_the_value_supplied_by_the_llm() -> None:
    agent = _agent_in_survey("q4_no_open")
    participant_text = (
        "not really, based on what you said i just feel like it helps "
        "the veterans in the community"
    )

    accepted = agent._validate_slot_answer_runtime(
        slot_id="q4_no_open",
        value=participant_text,
        source="stage2",
        user_text=participant_text,
    )
    correction = agent._validate_slot_answer_runtime(
        slot_id="q4_no_open",
        value="not_sure",
        source="stage2",
        user_text="read what i said earlier and understand it",
    )

    assert accepted["valid"] is True
    assert accepted["value"] == participant_text
    assert correction["valid"] is True
    assert correction["value"] == "not_sure"


def test_scale_validator_does_not_replace_the_llm_value_from_keywords() -> None:
    agent = _agent_in_survey("q8_confidence_unaware")

    result = agent._validate_slot_answer_runtime(
        slot_id="q8_confidence_unaware",
        value="none_at_all",
        source="stage2",
        user_text="id say pretty negative",
    )

    assert result["valid"] is True
    assert result["value"] == "none_at_all"


def test_numeric_sentiment_has_no_python_fallback_parser() -> None:
    agent = _agent_in_survey("q6_value_unaware")
    assert not hasattr(agent, "_derive_answer_candidate_from_text")
    assert not hasattr(agent, "_fallback_tool_call_from_user_answer")
    assert not hasattr(agent, "_maybe_promote_conversational_to_answer")


def test_empty_llm_response_never_fills_an_obvious_zip() -> None:
    agent = _agent_in_survey("q2_zip")
    agent.state.slots["q2_zip"] = None

    class EmptyLLM:
        last_latency_ms = 1

        async def chat_blocking(self, **_kwargs):
            return {"text": "", "latency_ms": 1}

    agent.llm = EmptyLLM()

    async def collect_reply() -> str:
        chunks = []
        async for text, _language in agent.handle_user("93611"):
            chunks.append(text)
        return " ".join(chunks)

    asyncio.run(collect_reply())
    assert agent.state.slots["q2_zip"] is None
    assert agent.state.current_slot == "q2_zip"


def test_public_dollars_question_gets_honest_deterministic_context() -> None:
    agent = _agent_in_survey("q7_dollars_unaware")

    answer = agent._known_fact_answer_for_question(
        "can you give me some more info on how yall use the money so i can answer this question"
    )

    assert "public funds support" in answer.lower()
    assert "community events" in answer.lower()
    assert "line-item breakdown" in answer.lower()


def test_naturalizer_rewrites_robotic_phrases_into_casual_language() -> None:
    from services.survey_agent import sanitize_participant_text as sanitize

    # "Based only on that context" + "please choose from" -> casual, options kept.
    out = sanitize(
        "Based only on that context, how would you rate the District's value: "
        "very positive, somewhat positive, neutral, somewhat negative, very "
        "negative, or not sure?"
    )
    low = out.lower()
    assert "based only on that context" not in low
    assert "from what you know now" in low
    for opt in ("very positive", "somewhat positive", "neutral", "not sure"):
        assert opt in low

    # Opinion refusal -> non-robotic, offers to explain.
    out2 = sanitize("I can't share personal opinions, but I can help you share yours!")
    low2 = out2.lower()
    assert "can't share personal opinions" not in low2
    assert "influence your answer" in low2 and "explain" in low2

    # "I don't have personal impressions" variant is also rewritten.
    out2b = sanitize("I don't have personal impressions, but I can help you answer!")
    assert "personal impressions" not in out2b.lower()
    assert "influence your answer" in out2b.lower()

    # Brush-off dead-ends removed.
    assert "additional details" not in sanitize(
        "It's an eligibility check. I don't have additional details about that."
    ).lower()
    assert "may we continue" not in sanitize(
        "Heads up, this is anonymous. May we continue, yes or no?"
    ).lower()

    # "Please choose from" -> "you can say".
    out3 = sanitize("Please choose from: a great deal, a fair amount, not much.")
    assert "please choose from" not in out3.lower()
    assert "you can say" in out3.lower()

    # Corporate lead-ins dropped, next word capitalized.
    assert sanitize("To proceed, are you 18 or older?") == "Are you 18 or older?"


def test_naturalizer_leaves_clean_casual_text_untouched() -> None:
    from services.survey_agent import sanitize_participant_text as sanitize

    # Already-casual lines (and the deliberately lower-case opener) pass through.
    assert sanitize("hey! i'm Sam. english or spanish?") == (
        "hey! i'm Sam. english or spanish?"
    )
    clean = "Gotcha, so would you say yes, no, or not sure?"
    assert sanitize(clean) == clean


def test_scale_sentiment_accepts_displayed_somewhat_labels() -> None:
    # The scale is shown as "somewhat positive/negative" but its canonical enum
    # is positive/negative. Picking a DISPLAYED option must be accepted, not
    # rejected as invalid (which used to stall the slot).
    agent = _agent_in_survey("q7_dollars_unaware")
    for raw, expected in (
        ("somewhat positive", "positive"),
        ("somewhat_positive", "positive"),
        ("somewhat negative", "negative"),
    ):
        result = agent._validate_slot_answer_runtime(
            slot_id="q7_dollars_unaware", value=raw, source="stage2", user_text=raw
        )
        assert result["valid"] is True, (raw, result)
        assert result["value"] == expected, (raw, result)


def test_open_text_joke_does_not_advance_without_confirmation() -> None:
    # Issue 1: on an open-ended slot, a joke/ambiguous suggestion where the
    # model writes an intent-check reply but still tries to record+advance must
    # be held: slot stays pending, nothing recorded, and Sam asks what to put down.
    agent = _agent_in_survey("q9_open_suggestion")

    class JokeLLM:
        last_latency_ms = 1

        async def chat_blocking(self, *, messages, **kwargs):
            if not kwargs.get("response_format"):
                return {"text": "", "latency_ms": 1}
            return {
                "text": json.dumps(
                    {
                        "intent_summary": "The participant made a joke suggestion and asked what I think.",
                        "answered_current_question": True,
                        "also_asked_question": False,
                        "understanding_confidence": "high",
                        "action": "answer",
                        "slot_id": "q9_open_suggestion",
                        "value": "invest in hollywood and make movies",
                        "reply_text": (
                            "Haha, I get the joke. I can record that if you mean it seriously, "
                            "or you can give me a more practical suggestion. What should I put down?"
                        ),
                    }
                ),
                "latency_ms": 1,
            }

    agent.llm = JokeLLM()

    async def collect_reply() -> str:
        chunks = []
        async for text, _language in agent.handle_user(
            "maybe invest in hollywood and make movies, what do you think"
        ):
            chunks.append(text)
        return " ".join(chunks)

    reply = asyncio.run(collect_reply()).lower()

    # Slot held: not advanced, nothing recorded.
    assert agent.state.current_slot == "q9_open_suggestion"
    assert agent.state.slots.get("q9_open_suggestion") is None
    assert not agent.is_done
    # Response acknowledges the joke and asks whether to record it / for a real one.
    assert "joke" in reply
    assert "?" in reply
    assert ("put down" in reply or "practical" in reply or "mean it" in reply)


def test_nightclub_side_question_has_grounded_answer_at_familiarity() -> None:
    # Issue 2: "is it a nightclub" while on the familiarity slot must have a
    # grounded factual answer available (not off-topic, not a bare repeat).
    agent = _agent_in_survey("q3_familiar_with_district")
    answer = agent._known_fact_answer_for_question("is it a nightclub").lower()
    assert answer  # a grounded answer exists
    assert "veterans memorial" in answer or "public agency" in answer or "district" in answer

    prompt = agent.system_prompt.lower()
    assert "nightclub" in prompt  # explicit behavior rule present
    assert "re-ask the current question" in prompt


def test_prompt_has_military_civilian_role_clarification_rule() -> None:
    # Issue 5: a civilian job (engineer/teacher/doctor) must be clarified as not
    # counting by itself, then re-asked, staying on the military slot.
    agent = SurveyAgent(f"test_{uuid.uuid4().hex}", "Test User", None)
    prompt = agent.system_prompt.lower()
    assert "engineer" in prompt
    assert "doesn't count unless" in prompt or "does not count unless" in prompt
    assert "yes, no, not sure, or prefer not to answer" in prompt


def test_consent_line_is_casual_and_drops_automated_wording() -> None:
    # Issue 6: consent no longer proactively says "automated" or "may we
    # continue, yes or no", but still conveys anonymity + asks to continue.
    agent = SurveyAgent(f"test_{uuid.uuid4().hex}", "Test User", None)
    consent = agent._consent_prompt("en").lower()
    assert "anonymous" in consent
    assert "continuing" in consent
    assert "automated" not in consent
    assert "may we continue" not in consent


def test_prompt_has_natural_behavior_rules_for_opinion_help_and_jokes() -> None:
    agent = SurveyAgent(f"test_{uuid.uuid4().hex}", "Test User", None)
    prompt = agent.system_prompt.lower()

    # "what do you think" -> don't steer, explain, re-ask (not "can't share opinions").
    assert "don't want to steer their answer" in prompt or "steer their answer" in prompt
    # help-answering -> read the scale neutrally, don't choose for them.
    assert "help them read the scale" in prompt or "don't choose for them" in prompt
    # joke on open-ended -> check intent instead of blindly recording.
    assert "joke" in prompt and "we'll keep that in mind" in prompt
    # casual acknowledgement -> brief nudge, not a long script.
    assert "casual acknowledgement" in prompt


def test_system_prompt_requests_casual_friendly_tone() -> None:
    agent = SurveyAgent(f"test_{uuid.uuid4().hex}", "Test User", None)
    prompt = agent.system_prompt.lower()

    # Casual, warm, over-coffee tone (not corporate).
    assert "over coffee" in prompt
    assert "warm" in prompt and "casual" in prompt
    assert "no em dashes" in prompt
    assert "skip slang" in prompt
    # The specific robotic phrases must be called out as banned.
    for banned in (
        "i can't share personal opinions",
        "please choose from",
        "based only on that context",
        "to proceed",
        "may we continue, yes or no",
    ):
        assert banned in prompt, banned
    assert "oh nice! you 18+?" not in prompt


def test_normalized_llm_scale_values_pass_structural_validation() -> None:
    agent = _agent_in_survey("q8_confidence_unaware")
    result = agent._validate_slot_answer_runtime(
        slot_id="q8_confidence_unaware",
        value="a_great_deal",
        source="stage2",
        user_text="informal wording is interpreted by the LLM",
    )
    assert result["valid"] is True
    assert result["value"] == "a_great_deal"


def test_slang_district_question_gets_known_fact_answer() -> None:
    agent = _agent_in_survey("q4_no_open")

    answer = agent._known_fact_answer_for_question(
        "like do yall help the veterans in the community or smthing"
    )

    assert answer
    assert "veteran" in answer.lower()


def test_question_shaped_district_theory_is_accepted_as_open_answer() -> None:
    agent = _agent_in_survey("q4_no_open")
    examples = (
        "i mean does it like provide support to veterans",
        "does it like provide assistance to veterans in the community?/",
        "do you guys like provide assitance to the veterans or seomthing?",
        "maybe like help veterans in the community?",
    )

    for participant_text in examples:
        result = agent._validate_slot_answer_runtime(
            slot_id="q4_no_open",
            value=participant_text,
            source="stage2",
            user_text=participant_text,
        )
        assert result["valid"] is True
        assert result["value"] == participant_text


def test_question_shaped_theory_is_understood_answered_and_advanced() -> None:
    agent = _agent_in_survey("q4_no_open")
    agent.state.slots["q4_no_open"] = None
    agent.state.slots["q6_value_unaware"] = None

    class TheoryLLM:
        last_latency_ms = 1

        async def chat_blocking(self, **kwargs):
            if kwargs.get("response_format"):
                return {
                    "text": json.dumps(
                        {
                            "intent_summary": (
                                "The participant thinks the District may help veterans "
                                "and is also asking whether that is correct."
                            ),
                            "answered_current_question": True,
                            "also_asked_question": True,
                            "understanding_confidence": "high",
                            "action": "answer",
                            "slot_id": "q4_no_open",
                            "value": "does it like help veterans in the community?",
                            "reply_text": (
                                "Yes. The District honors and supports veterans through "
                                "events and community programs."
                            ),
                        }
                    ),
                    "latency_ms": 1,
                }
            # Follow-up wording pass (no schema): return nothing so the runtime
            # falls back to the configured next question.
            return {"text": ""}

    agent.llm = TheoryLLM()
    participant_text = "does it like help veterans in the community?"

    async def collect_reply() -> str:
        chunks = []
        async for text, _language in agent.handle_user(participant_text):
            chunks.append(text)
        return " ".join(chunks)

    reply = asyncio.run(collect_reply()).lower()

    assert agent.state.slots["q4_no_open"] == participant_text
    assert agent.state.current_slot == "q6_value_unaware"
    assert "supports veterans" in reply
    assert "very positive" in reply
    assert "what do you think it does" not in reply


def test_direct_end_request_terminates_without_calling_llm() -> None:
    agent = _agent_in_survey("q8_confidence_unaware")

    async def collect_reply() -> str:
        chunks = []
        async for text, _language in agent.handle_user("END THIS SURVEY"):
            chunks.append(text)
        return " ".join(chunks)

    reply = asyncio.run(collect_reply())

    assert agent.state.is_done is True
    assert agent.state.final_status == "declined_mid_survey"
    assert "ended the survey" in reply.lower()
    assert "website link" not in reply.lower()
    assert "?" not in reply


def test_unpunctuated_im_done_is_an_explicit_end_request() -> None:
    assert SurveyAgent._explicit_end_session_request("im done") is True
    assert SurveyAgent._explicit_end_session_request("I told you im done") is True
    assert SurveyAgent._explicit_end_session_request(
        "I actually want to leave now. Can you please end this?"
    ) is True
    assert SurveyAgent._explicit_end_session_request("okay I might have to leave") is True
    assert SurveyAgent._explicit_end_session_request("I may need to get going") is True
    assert SurveyAgent._explicit_end_session_request("goodbye") is True


def test_leave_request_ends_immediately_without_appending_survey_question() -> None:
    agent = _agent_in_survey("q6_value_unaware")

    async def collect_reply() -> str:
        chunks = []
        async for text, _language in agent.handle_user(
            "I actually want to leave now. Can you please end this?"
        ):
            chunks.append(text)
        return " ".join(chunks)

    reply = asyncio.run(collect_reply())

    assert agent.state.is_done is True
    assert agent.state.final_status == "declined_mid_survey"
    assert "ended the survey" in reply.lower()
    assert "overall impression" not in reply.lower()


def test_tentative_leave_request_also_ends_without_followup_question() -> None:
    agent = _agent_in_survey("q7_dollars_unaware")

    async def collect_reply() -> str:
        chunks = []
        async for text, _language in agent.handle_user("okay I might have to leave"):
            chunks.append(text)
        return " ".join(chunks)

    reply = asyncio.run(collect_reply())

    assert agent.state.is_done is True
    assert agent.state.final_status == "declined_mid_survey"
    assert "ended the survey" in reply.lower()
    assert "confidence" not in reply.lower()


def test_out_of_service_zip_explains_reason_before_ending() -> None:
    agent = SurveyAgent(f"test_{uuid.uuid4().hex}", "Test User", None)
    agent.state.language = "en"
    agent.state.language_switch_used = True
    agent.state.consent = "yes"
    agent.state.slots["q1_age"] = "yes"
    agent._set_current_slot("q2_zip")

    class OutsideZipLLM:
        last_latency_ms = 1

        async def chat_blocking(self, *, messages, **kwargs):
            return {
                "text": json.dumps(
                    {
                        "intent_summary": "The participant provided ZIP code 99999.",
                        "answered_current_question": True,
                        "also_asked_question": False,
                        "understanding_confidence": "high",
                        "action": "answer",
                        "slot_id": "q2_zip",
                        "value": "99999",
                        "reply_text": "Thanks.",
                    }
                ),
                "latency_ms": 1,
            }

    agent.llm = OutsideZipLLM()

    async def collect_reply() -> str:
        chunks = []
        async for text, _language in agent.handle_user("99999"):
            chunks.append(text)
        return " ".join(chunks)

    reply = asyncio.run(collect_reply())

    assert agent.state.is_done is True
    assert agent.state.final_status == "screened_out_zip"
    assert "outside" in reply.lower()
    assert "service area" in reply.lower()
    assert "thanks for your time" in reply.lower()


def test_question_refusal_advances_only_when_llm_returns_a_value() -> None:
    agent = _agent_in_survey("q8_confidence_unaware")

    class RefusalLLM:
        last_latency_ms = 1

        async def chat_blocking(self, **kwargs):
            return {
                "text": json.dumps(
                    {
                        "intent_summary": "The participant declines and the allowed not-sure value is appropriate.",
                        "answered_current_question": True,
                        "also_asked_question": False,
                        "understanding_confidence": "high",
                        "action": "answer",
                        "slot_id": "q8_confidence_unaware",
                        "value": "not_sure",
                        "reply_text": "No problem.",
                    }
                ),
                "latency_ms": 1,
            }

    agent.llm = RefusalLLM()

    async def collect_reply() -> str:
        chunks = []
        async for text, _language in agent.handle_user("i wont answer"):
            chunks.append(text)
        return " ".join(chunks)

    reply = asyncio.run(collect_reply())

    assert agent.state.slots["q8_confidence_unaware"] == "not_sure"
    assert agent.state.current_slot == "q9_open_suggestion"
    assert "no problem" in reply.lower()


def test_conversational_llm_action_never_gets_promoted_to_slot_fill() -> None:
    agent = _agent_in_survey("q8_confidence_unaware")

    class ComplaintLLM:
        last_latency_ms = 1

        async def chat_blocking(self, **kwargs):
            if kwargs.get("response_format"):
                return {
                    "text": json.dumps(
                        {
                            "intent_summary": "The participant complains about repetition without answering.",
                            "answered_current_question": False,
                            "also_asked_question": True,
                            "understanding_confidence": "high",
                            "action": "answer_user_question",
                            "reply_text": "You're right; I repeated myself, and I'm sorry.",
                        }
                    ),
                    "latency_ms": 1,
                }
            return {"text": "You're right; I repeated myself, and I'm sorry."}

    agent.llm = ComplaintLLM()

    async def collect_reply() -> str:
        chunks = []
        async for text, _language in agent.handle_user(
            "why are you asking me the same question again and again"
        ):
            chunks.append(text)
        return " ".join(chunks)

    reply = asyncio.run(collect_reply())

    assert agent.state.slots["q8_confidence_unaware"] is None
    assert agent.state.current_slot == "q8_confidence_unaware"
    assert "sorry" in reply.lower()


def test_age_rationale_stays_on_age_and_never_jumps_to_zip() -> None:
    agent = SurveyAgent(f"test_{uuid.uuid4().hex}", "Test User", None)
    agent.state.language = "en"
    agent.state.language_switch_used = True
    agent.state.consent = "yes"
    agent._set_current_slot("q1_age")

    async def collect_reply() -> str:
        chunks = []
        async for text, _language in agent.handle_user(
            "why does this survey have to be only for adults"
        ):
            chunks.append(text)
        return " ".join(chunks)

    reply = asyncio.run(collect_reply())

    # Live-LLM wording varies; assert meaning, not exact phrasing: the reply
    # must explain the adults-only criterion without jumping ahead to ZIP.
    assert "adult" in reply.lower()
    assert "zip" not in reply.lower()
    assert agent.state.current_slot == "q1_age"
    assert agent.state.slots["q1_age"] is None
    assert agent.state.slots["q2_zip"] is None


def test_nonadvancing_action_cannot_display_a_future_slot_question() -> None:
    agent = _agent_in_survey("q8_confidence_unaware")
    future_question = agent._slot_question_text_for("q9_open_suggestion", "en")

    class WrongSlotQuestionLLM:
        last_latency_ms = 1

        async def chat_blocking(self, **kwargs):
            # Follow-up wording pass (no schema): return nothing so the runtime
            # falls back to the configured current question rather than echoing
            # the model's stray future-slot question.
            if not kwargs.get("response_format"):
                return {"text": "", "latency_ms": 1}
            return {
                "text": json.dumps(
                    {
                        "intent_summary": "The participant asked for clarification.",
                        "answered_current_question": False,
                        "also_asked_question": True,
                        "understanding_confidence": "high",
                        "action": "clarify",
                        "reply_text": future_question,
                    }
                ),
                "latency_ms": 1,
            }

    agent.llm = WrongSlotQuestionLLM()

    async def collect_reply() -> str:
        chunks = []
        async for text, _language in agent.handle_user("what do you mean by that"):
            chunks.append(text)
        return " ".join(chunks)

    reply = asyncio.run(collect_reply())

    assert agent.state.current_slot == "q8_confidence_unaware"
    assert "confidence" in reply.lower()
    assert "one thing" not in reply.lower()


def test_advancing_never_rewinds_to_an_older_empty_slot() -> None:
    agent = _agent_in_survey("q9_open_suggestion")
    agent.state.slots["q8_confidence_unaware"] = None
    agent.state.slots["q9_open_suggestion"] = "social media awareness"

    agent._advance_to_next_unfilled()

    assert agent.state.current_slot == "q10_military_connection"


def test_terminal_state_never_emits_slot_followup() -> None:
    agent = _agent_in_survey("closeout_link_request")
    agent.state.is_done = True

    clauses = agent._slot_followup_clauses(
        tool_call={"name": "fill_slot", "arguments": {"action": "answer"}},
        reply_text="Thanks for your time!",
    )

    assert clauses == []
    assert "never invent a numeric or 1-to-10 scale" in agent.system_prompt.lower()


def test_completed_closeout_discards_model_continue_question() -> None:
    class _CloseoutLLM:
        last_latency_ms = 1

        async def chat_blocking(self, **_kwargs):
            return {
                "text": json.dumps(
                    {
                        "intent_summary": "Participant wants the link.",
                        "answered_current_question": True,
                        "also_asked_question": False,
                        "understanding_confidence": "high",
                        "action": "answer",
                        "slot_id": "closeout_link_request",
                        "value": "yes",
                        "next_slot_id": "",
                        "language": "en",
                        "screen_out_reason": "",
                        "end_status": "completed",
                        "reply_text": (
                            "We'll send the link. Thanks! Shall we keep going? "
                            "Just a quick question about your awareness."
                        ),
                    }
                ),
                "latency_ms": 1,
            }

    agent = _agent_in_survey("closeout_link_request")
    agent.llm = _CloseoutLLM()

    async def collect_reply() -> str:
        chunks = []
        async for text, _language in agent.handle_user("yeah sure"):
            chunks.append(text)
        return " ".join(chunks)

    reply = asyncio.run(collect_reply())

    assert agent.state.is_done is True
    assert reply == "Great, we'll send you the link. Thanks for your time!"
    assert "keep going" not in reply.lower()
    assert "?" not in reply


def test_previous_question_navigation_rewinds_state_without_treating_no_as_answer() -> None:
    agent = _agent_in_survey("q8_confidence_unaware")
    agent.state.slots["q7_dollars_unaware"] = "not_sure"

    reply = agent._handle_navigation_request("can i answer the previous question?")

    assert agent.state.current_slot == "q7_dollars_unaware"
    assert agent.state.slots["q7_dollars_unaware"] is None
    assert "public dollars" in reply

    agent.state.slots["q9_open_suggestion"] = "old answer"
    agent._set_current_slot("q10_military_connection")
    reply = agent._handle_navigation_request("no the one before this question")

    assert agent.state.current_slot == "q9_open_suggestion"
    assert agent.state.slots["q9_open_suggestion"] is None
    assert "one thing" in reply.lower()


def test_last_two_questions_navigation_reopens_both_slots() -> None:
    agent = _agent_in_survey("q10_military_connection")
    agent.state.slots["q7_dollars_unaware"] = "negative"
    agent.state.slots["q8_confidence_unaware"] = "a_fair_amount"
    agent.state.slots["q9_open_suggestion"] = "social media"
    agent.state.slots["q10_military_connection"] = "no"
    agent._set_current_slot("closeout_link_request")

    reply = agent._handle_navigation_request(
        "Can you ask the last two questions again please"
    )

    assert agent.state.current_slot == "q9_open_suggestion"
    assert agent.state.slots["q9_open_suggestion"] is None
    assert agent.state.slots["q10_military_connection"] is None
    assert "one thing" in reply.lower()


def test_open_text_validator_accepts_only_the_explicit_llm_value() -> None:
    agent = _agent_in_survey("q4_no_open")

    question = agent._validate_slot_answer_runtime(
        slot_id="q4_no_open",
        value="i mean, does it like assist veterans in the community",
        source="stage2",
        user_text="i mean, does it like assist veterans in the community",
    )
    meta = agent._validate_slot_answer_runtime(
        slot_id="q9_open_suggestion",
        value="You already asked this question",
        source="stage2",
        user_text="You already asked this question",
    )

    assert question["valid"] is True
    assert question["value"] == "i mean, does it like assist veterans in the community"
    assert meta["valid"] is True
    assert meta["value"] == "You already asked this question"


def test_familiarity_requires_an_explicit_valid_llm_value() -> None:
    agent = _agent_in_survey("q3_familiar_with_district")
    agent.state.slots["q3_familiar_with_district"] = None
    agent.state.slots["q4_no_open"] = None
    agent.state.slots["q6_value_unaware"] = None

    result = agent._validate_slot_answer_runtime(
        slot_id="q3_familiar_with_district",
        value=(
            "The District operates a memorial building, hosts community events, "
            "and supports local programs."
        ),
        source="stage2",
        user_text="not really what is that",
    )

    assert result["valid"] is False
    assert result["reason"] == "invalid_slot_value"

    explicit = agent._validate_slot_answer_runtime(
        slot_id="q3_familiar_with_district",
        value="no",
        source="stage2",
        user_text="not really what is that",
    )
    assert explicit["valid"] is True
    assert explicit["value"] == "no"
    assert explicit["next_slot"] == "q4_no_open"


def test_combined_confidence_and_sentiment_answer_uses_current_slot_scale() -> None:
    agent = _agent_in_survey("q8_confidence_unaware")
    text = (
        "id say somewhat confident and for the public dollars question "
        "id say somewhat negative"
    )

    confidence = agent._validate_slot_answer_runtime(
        slot_id="q8_confidence_unaware",
        value="a_fair_amount",
        source="stage2",
        user_text=text,
    )["value"]
    sentiment = agent._validate_slot_answer_runtime(
        slot_id="q7_dollars_unaware",
        value="negative",
        source="stage2",
        user_text=text,
    )["value"]

    assert confidence == "a_fair_amount"
    assert sentiment == "negative"


def test_known_fact_fallback_answers_district_question_without_punctuation() -> None:
    agent = _agent_in_survey("q4_no_open")

    district_answer = agent._known_fact_answer_for_question(
        "i mean does it like assist veterans in the community"
    )
    what_is_that = agent._known_fact_answer_for_question("not really what is that")
    survey_answer = agent._known_fact_answer_for_question(
        "yeah sure but like whats the survey about"
    )

    assert district_answer
    assert "veteran" in district_answer.lower()
    assert what_is_that
    assert "veteran" in what_is_that.lower()
    assert survey_answer
    assert "community feedback" in survey_answer.lower()


# ---------------------------------------------------------------------------
# Regression tests: random unrelated questions, open-ended confirmation gate,
# casual yes/no normalization, and malformed-output cleanup.
# ---------------------------------------------------------------------------

_BANNED_UNRELATED_PHRASES = (
    "i don't want to influence your answer",
    "i can't share personal opinions",
    "i'm a robot, so i can't have opinions",
    "as an ai language model",
)


def _scripted_llm(decision: dict):
    """A stub LLM that returns a fixed fill_slot decision for the schema call
    and empty text for the optional follow-up wording pass."""

    class _Scripted:
        last_latency_ms = 1

        async def chat_blocking(self, **kwargs):
            if kwargs.get("response_format"):
                return {"text": json.dumps(decision), "latency_ms": 1}
            return {"text": ""}

    return _Scripted()


def _collect_reply(agent: SurveyAgent, text: str) -> str:
    async def run() -> str:
        chunks = []
        async for chunk, _language in agent.handle_user(text):
            chunks.append(chunk)
        return " ".join(chunks)

    return asyncio.run(run())


def test_unrelated_personal_question_on_familiarity_does_not_advance() -> None:
    # Test 1: "do you like Michael Jackson?" on q3 -> deflect + repeat, no fill.
    agent = _agent_in_survey("q3_familiar_with_district")
    agent.state.slots["q3_familiar_with_district"] = None
    agent.llm = _scripted_llm(
        {
            "intent_summary": "Unrelated personal question about a musician.",
            "answered_current_question": False,
            "also_asked_question": True,
            "understanding_confidence": "high",
            "action": "deflect_unrelated",
            "slot_id": "q3_familiar_with_district",
            "value": None,
            "reply_text": (
                "I don't really have personal favorites, but I'll keep us moving. "
                "Before today, were you familiar with the Clovis Veterans Memorial "
                "District, yes, no, or not sure?"
            ),
        }
    )
    reply = _collect_reply(agent, "do you like Michael Jackson?").lower()

    assert agent.state.current_slot == "q3_familiar_with_district"
    assert agent.state.slots.get("q3_familiar_with_district") is None
    assert agent.state.off_topic_strikes == 0
    assert not agent.state.is_done
    assert "familiar" in reply
    for banned in _BANNED_UNRELATED_PHRASES:
        assert banned not in reply


def test_unrelated_pet_question_on_familiarity_does_not_advance() -> None:
    # Test 2: "do you like dogs?" behaves the same (category, not hardcoded).
    agent = _agent_in_survey("q3_familiar_with_district")
    agent.state.slots["q3_familiar_with_district"] = None
    agent.llm = _scripted_llm(
        {
            "intent_summary": "Unrelated personal question about pets.",
            "answered_current_question": False,
            "also_asked_question": True,
            "understanding_confidence": "high",
            "action": "deflect_unrelated",
            "slot_id": "q3_familiar_with_district",
            "value": None,
            "reply_text": (
                "I don't really have personal favorites, but I'll keep us moving. "
                "Before today, were you familiar with the District, yes, no, or not sure?"
            ),
        }
    )
    reply = _collect_reply(agent, "do you like dogs?").lower()

    assert agent.state.current_slot == "q3_familiar_with_district"
    assert agent.state.slots.get("q3_familiar_with_district") is None
    assert agent.state.off_topic_strikes == 0
    assert not agent.state.is_done
    for banned in _BANNED_UNRELATED_PHRASES:
        assert banned not in reply


def test_unrelated_question_on_public_dollars_rating_does_not_advance() -> None:
    # Test 3: "what's your favorite food?" on the public-dollars rating slot.
    agent = _agent_in_survey("q7_dollars_unaware")
    agent.state.slots["q7_dollars_unaware"] = None
    agent.llm = _scripted_llm(
        {
            "intent_summary": "Unrelated personal question about food.",
            "answered_current_question": False,
            "also_asked_question": True,
            "understanding_confidence": "high",
            "action": "deflect_unrelated",
            "slot_id": "q7_dollars_unaware",
            "value": None,
            "reply_text": (
                "I don't really have personal favorites, but I'll keep us moving. "
                "How would you rate your impression of how public dollars are used "
                "by the District: very positive, somewhat positive, neutral, "
                "somewhat negative, very negative, or not sure?"
            ),
        }
    )
    reply = _collect_reply(agent, "what's your favorite food?").lower()

    assert agent.state.current_slot == "q7_dollars_unaware"
    assert agent.state.slots.get("q7_dollars_unaware") is None
    assert not agent.state.is_done
    assert "public dollars" in reply
    for banned in _BANNED_UNRELATED_PHRASES:
        assert banned not in reply


def test_open_text_joke_request_is_held_not_recorded() -> None:
    # Test 4: "tell me a joke" as an open_text candidate is not recorded.
    agent = _agent_in_survey("q9_open_suggestion")
    agent.state.slots["q9_open_suggestion"] = None
    agent.llm = _scripted_llm(
        {
            "intent_summary": "Participant asks for a joke instead of a suggestion.",
            "answered_current_question": True,
            "also_asked_question": False,
            "understanding_confidence": "high",
            "action": "answer",
            "slot_id": "q9_open_suggestion",
            "value": "tell me a joke",
            "reply_text": "Sure, here's a suggestion recorded!",
        }
    )
    reply = _collect_reply(agent, "tell me a joke").lower()

    assert agent.state.current_slot == "q9_open_suggestion"
    assert agent.state.slots.get("q9_open_suggestion") is None
    assert not agent.state.is_done
    assert "?" in reply


def test_open_text_hollywood_joke_asks_for_confirmation() -> None:
    # Test 5: "maybe invest in hollywood" is held pending confirmation.
    agent = _agent_in_survey("q9_open_suggestion")
    agent.state.slots["q9_open_suggestion"] = None
    agent.llm = _scripted_llm(
        {
            "intent_summary": "Off-scope pop-culture suggestion.",
            "answered_current_question": True,
            "also_asked_question": False,
            "understanding_confidence": "high",
            "action": "answer",
            "slot_id": "q9_open_suggestion",
            "value": "maybe invest in hollywood",
            "reply_text": "Got it, recorded!",
        }
    )
    reply = _collect_reply(agent, "maybe invest in hollywood").lower()

    assert agent.state.current_slot == "q9_open_suggestion"
    assert agent.state.slots.get("q9_open_suggestion") is None
    assert agent.state.pending_open_text_candidate == "maybe invest in hollywood"
    assert ("record" in reply or "put down" in reply) and "?" in reply


def test_open_text_restated_joke_still_asks_for_confirmation() -> None:
    # Test 6: restating the joke does not count as confirmation.
    agent = _agent_in_survey("q9_open_suggestion")
    agent.state.slots["q9_open_suggestion"] = None
    agent.state.pending_open_text_candidate = "maybe invest in hollywood"
    agent.state.pending_open_text_slot = "q9_open_suggestion"
    agent.llm = _scripted_llm(
        {
            "intent_summary": "Participant repeats the hollywood suggestion.",
            "answered_current_question": True,
            "also_asked_question": False,
            "understanding_confidence": "high",
            "action": "answer",
            "slot_id": "q9_open_suggestion",
            "value": "start investing in hollywood",
            "reply_text": "Okay, recorded!",
        }
    )
    reply = _collect_reply(agent, "i told you maybe start investing in hollywood").lower()

    assert agent.state.current_slot == "q9_open_suggestion"
    assert agent.state.slots.get("q9_open_suggestion") is None
    assert ("record" in reply or "put down" in reply) and "?" in reply


def test_open_text_explicit_confirmation_records_held_candidate() -> None:
    # Test 7: "yes record that" records the held candidate and advances.
    agent = _agent_in_survey("q9_open_suggestion")
    agent.state.slots["q9_open_suggestion"] = None
    agent.state.pending_open_text_candidate = "maybe invest in hollywood"
    agent.state.pending_open_text_slot = "q9_open_suggestion"
    agent.llm = _scripted_llm(
        {
            "intent_summary": "Participant confirms recording the prior candidate.",
            "answered_current_question": True,
            "also_asked_question": False,
            "understanding_confidence": "high",
            "action": "answer",
            "slot_id": "q9_open_suggestion",
            "value": "maybe invest in hollywood",
            "reply_text": "Got it, I'll put that down.",
        }
    )
    _collect_reply(agent, "yes record that")

    assert agent.state.slots.get("q9_open_suggestion") == "maybe invest in hollywood"
    assert agent.state.current_slot == "q10_military_connection"
    assert agent.state.pending_open_text_candidate is None


def test_open_text_reworded_serious_answer_is_recorded() -> None:
    # Test 8: "I was joking, maybe create awareness through social media".
    agent = _agent_in_survey("q9_open_suggestion")
    agent.state.slots["q9_open_suggestion"] = None
    agent.state.pending_open_text_candidate = "maybe invest in hollywood"
    agent.state.pending_open_text_slot = "q9_open_suggestion"
    agent.llm = _scripted_llm(
        {
            "intent_summary": "Participant retracts the joke and gives a real suggestion.",
            "answered_current_question": True,
            "also_asked_question": False,
            "understanding_confidence": "high",
            "action": "answer",
            "slot_id": "q9_open_suggestion",
            "value": "create awareness through social media",
            "reply_text": "Love it, noted.",
        }
    )
    _collect_reply(agent, "I was joking, maybe create awareness through social media")

    assert agent.state.slots.get("q9_open_suggestion") == "create awareness through social media"
    assert agent.state.current_slot == "q10_military_connection"
    assert agent.state.pending_open_text_candidate is None


def test_casual_yes_no_answers_normalize_correctly() -> None:
    # Test 9: casual affirmations/negations map to canonical values, not skip.
    agent = _agent_in_survey("q3_familiar_with_district")

    def coerced(slot_id: str, value: str) -> object:
        return agent._validate_slot_answer_runtime(
            slot_id=slot_id, value=value, source="stage2", user_text=value
        )

    assert coerced("q1_age", "not really")["value"] == "no"
    assert coerced("q1_age", "nope")["value"] == "no"
    assert coerced("q1_age", "nah")["value"] == "no"
    assert coerced("q1_age", "noo")["value"] == "no"
    assert coerced("q1_age", "yea")["value"] == "yes"
    assert coerced("q1_age", "yeah")["value"] == "yes"
    assert coerced("q1_age", "yup")["value"] == "yes"
    # not-sure only where allowed by config.
    assert coerced("q3_familiar_with_district", "idk")["value"] == "not_sure"
    assert coerced("q3_familiar_with_district", "not sure")["value"] == "not_sure"


def test_response_text_drops_banned_and_malformed_phrases() -> None:
    # Test 10: banned/malformed phrases are cleaned out of participant text.
    from services.survey_agent import sanitize_participant_text as sanitize

    robot = sanitize("I'm a robot, so I can't have opinions.").lower()
    assert "robot" not in robot
    assert "can't have opinions" not in robot

    ai_model = sanitize(
        "As an AI language model, I don't have feelings. What is your ZIP code?"
    ).lower()
    assert "as an ai language model" not in ai_model
    assert "zip code" in ai_model

    malformed = sanitize(
        "Got it! Yes or no. Do you or someone in your household have a "
        "connection to military service?"
    ).lower()
    assert "got it! yes or no" not in malformed
    assert "military service" in malformed


def test_hollywood_multiturn_replay_holds_until_explicit_confirmation() -> None:
    # End-to-end replay of the live failure: an off-scope open-ended suggestion
    # must not advance until the participant explicitly confirms it.
    agent = _agent_in_survey("q9_open_suggestion")
    agent.state.slots["q9_open_suggestion"] = None

    class _QueueLLM:
        last_latency_ms = 1

        def __init__(self, decisions):
            self._decisions = list(decisions)

        async def chat_blocking(self, **kwargs):
            if kwargs.get("response_format"):
                decision = self._decisions.pop(0)
                return {"text": json.dumps(decision), "latency_ms": 1}
            return {"text": ""}

    agent.llm = _QueueLLM(
        [
            {
                "intent_summary": "Off-scope pop-culture suggestion.",
                "answered_current_question": True,
                "also_asked_question": False,
                "understanding_confidence": "high",
                "action": "answer",
                "slot_id": "q9_open_suggestion",
                "value": "maybe invest in hollywood",
                "reply_text": "Got it, recorded!",
            },
            {
                "intent_summary": "Participant restates the hollywood suggestion.",
                "answered_current_question": True,
                "also_asked_question": False,
                "understanding_confidence": "high",
                "action": "answer",
                "slot_id": "q9_open_suggestion",
                "value": "start investing in hollywood",
                "reply_text": "Okay, recorded!",
            },
            {
                "intent_summary": "Participant confirms recording the prior candidate.",
                "answered_current_question": True,
                "also_asked_question": False,
                "understanding_confidence": "high",
                "action": "answer",
                "slot_id": "q9_open_suggestion",
                "value": "maybe invest in hollywood",
                "reply_text": "Got it, I'll put that down.",
            },
        ]
    )

    _collect_reply(agent, "maybe invest in hollywood")
    assert agent.state.slots.get("q9_open_suggestion") is None
    assert agent.state.current_slot == "q9_open_suggestion"

    _collect_reply(agent, "i told you maybe start investing in hollywood")
    assert agent.state.slots.get("q9_open_suggestion") is None
    assert agent.state.current_slot == "q9_open_suggestion"

    _collect_reply(agent, "yes record that")
    recorded = agent.state.slots.get("q9_open_suggestion") or ""
    assert "hollywood" in recorded.lower()
    assert agent.state.current_slot == "q10_military_connection"


def test_prompt_defines_unrelated_and_survey_related_question_categories() -> None:
    agent = SurveyAgent(f"test_{uuid.uuid4().hex}", "Test User", None)
    prompt = agent.system_prompt.lower()

    assert "unrelated personal or general question" in prompt
    assert "tell me a joke" in prompt
    assert "survey-related question" in prompt
    # The banned deflection phrasing is explicitly prohibited for chit-chat.
    assert "never answer an unrelated personal/general question" in prompt
