from __future__ import annotations

from contextlib import asynccontextmanager
import asyncio
import json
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
    assert "Meaning matters more than exact keywords" in state_prompt
    assert "answers the current question and asks something" in state_prompt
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

    age_slot = agent._slot_definition("q1_age")
    assert agent._derive_answer_candidate_from_text(
        age_slot, "no but like what's the survey about?"
    ) is None
    assert agent._derive_answer_candidate_from_text(
        age_slot, "no, I'm under 18"
    ) == "no"

    sentiment_slot = agent._slot_definition("q6_value_unaware")
    confidence_slot = agent._slot_definition("q8_confidence_unaware")
    assert agent._derive_answer_candidate_from_text(
        sentiment_slot, "I'm not sure"
    ) == "not_sure"
    assert agent._derive_answer_candidate_from_text(
        sentiment_slot, "I don't know actually"
    ) == "not_sure"
    assert agent._derive_answer_candidate_from_text(
        confidence_slot, "No sé"
    ) == "not_sure"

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


def test_consent_uses_participant_words_over_contradictory_model_value() -> None:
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
    assert result["value"] == "yes"
    assert agent.state.consent == "yes"
    assert agent.state.current_slot == "q1_age"
    assert agent.is_done is False


def test_consent_rejects_unsupported_destructive_value() -> None:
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

    assert result["valid"] is False
    assert result["reason"] == "consent_value_not_supported_by_user_text"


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


def test_human_identity_question_gets_truthful_deterministic_disclosure() -> None:
    agent = SurveyAgent(f"test_{uuid.uuid4().hex}", "Test User", None)

    async def collect_reply() -> str:
        chunks = []
        async for text, _language in agent.handle_user("are you a human"):
            chunks.append(text)
        return " ".join(chunks)

    reply = asyncio.run(collect_reply())

    assert "automated survey assistant" in reply.lower()
    assert "not a human" in reply.lower()
    assert "english or spanish" in reply.lower()
    assert "real person" not in reply.lower()
    assert agent.state.current_slot == "language_pick"


def test_generated_false_human_claim_is_scrubbed() -> None:
    agent = SurveyAgent(f"test_{uuid.uuid4().hex}", "Test User", None)

    reply = agent._participant_facing_text(
        "Yep, I'm Sam — just a real person helping with the survey!"
    )

    assert "real person" not in reply.lower()
    assert "automated survey assistant" in reply.lower()
    assert "you are a real person" not in agent.system_prompt.lower()
    assert "not a human or real person" in agent.system_prompt.lower()


def test_language_choice_must_be_present_in_participant_words() -> None:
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

    assert invented["valid"] is False
    assert invented["reason"] == "language_value_not_supported_by_user_text"
    assert grounded["valid"] is True


def test_side_questions_have_deterministic_answers_without_advancing() -> None:
    agent = SurveyAgent(f"test_{uuid.uuid4().hex}", "Test User", None)
    assert agent._known_fact_answer_for_question("whats this")

    agent = _agent_in_survey("q2_zip")
    answer = agent._known_fact_answer_for_question("why do you want that")

    assert "community" in answer.lower()
    assert "home address" in answer.lower()


def test_open_text_uses_participant_words_and_rejects_meta_corrections() -> None:
    agent = _agent_in_survey("q4_no_open")
    participant_text = (
        "not really, based on what you said i just feel like it helps "
        "the veterans in the community"
    )

    accepted = agent._validate_slot_answer_runtime(
        slot_id="q4_no_open",
        value="not_sure",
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
    assert correction["valid"] is False
    assert correction["reason"] == "open_text_question_or_navigation"


def test_confidence_scale_rejects_sentiment_words() -> None:
    agent = _agent_in_survey("q8_confidence_unaware")

    result = agent._validate_slot_answer_runtime(
        slot_id="q8_confidence_unaware",
        value="none_at_all",
        source="stage2",
        user_text="id say pretty negative",
    )

    assert result["valid"] is False
    assert result["reason"] == "scale_value_not_supported_by_user_text"


def test_numeric_sentiment_fallback_accepts_zero_and_ten() -> None:
    agent = _agent_in_survey("q6_value_unaware")
    slot = agent._slot_definition("q6_value_unaware")

    assert agent._derive_answer_candidate_from_text(
        slot, "oh wow that sounds amazing, id say a 10"
    ) == "very_positive"
    assert agent._derive_answer_candidate_from_text(
        slot, "oh wow, id say a 0"
    ) == "very_negative"
    assert agent._derive_answer_candidate_from_text(slot, "5") == "neutral"


def test_public_dollars_question_gets_honest_deterministic_context() -> None:
    agent = _agent_in_survey("q7_dollars_unaware")

    answer = agent._known_fact_answer_for_question(
        "can you give me some more info on how yall use the money so i can answer this question"
    )

    assert "information i have is general" in answer.lower()
    assert "public dollars" in answer.lower()
    assert "detailed breakdown" in answer.lower()


def test_system_prompt_requests_polished_professional_tone() -> None:
    agent = SurveyAgent(f"test_{uuid.uuid4().hex}", "Test User", None)
    prompt = agent.system_prompt.lower()

    assert "warm, polished, professional" in prompt
    assert "avoid slang" in prompt
    assert "oh nice! you 18+?" not in prompt


def test_natural_confidence_phrases_and_sentiment_typo_are_grounded() -> None:
    agent = _agent_in_survey("q8_confidence_unaware")
    confidence_slot = agent._slot_definition("q8_confidence_unaware")
    sentiment_slot = agent._slot_definition("q6_value_unaware")

    assert agent._derive_answer_candidate_from_text(
        confidence_slot, "id say very confident because i really like you sam"
    ) == "a_great_deal"
    assert agent._derive_answer_candidate_from_text(
        confidence_slot, "I told you im pretty confident"
    ) == "a_fair_amount"
    assert agent._derive_answer_candidate_from_text(
        confidence_slot, "Id say im really confident"
    ) == "a_great_deal"
    assert agent._derive_answer_candidate_from_text(
        sentiment_slot, "its pretty postive after what you just said"
    ) == "positive"
    assert agent._derive_answer_candidate_from_text(
        sentiment_slot, "id say pretty postiive"
    ) == "positive"


def test_slang_district_question_gets_known_fact_answer() -> None:
    agent = _agent_in_survey("q4_no_open")

    answer = agent._known_fact_answer_for_question(
        "like do yall help the veterans in the community or smthing"
    )

    assert answer
    assert "veteran" in answer.lower()


def test_question_shaped_district_theory_is_accepted_as_open_answer() -> None:
    agent = _agent_in_survey("q4_no_open")
    slot = agent._slot_definition("q4_no_open")
    examples = (
        "i mean does it like provide support to veterans",
        "does it like provide assistance to veterans in the community?/",
        "do you guys like provide assitance to the veterans or seomthing?",
        "maybe like help veterans in the community?",
    )

    for participant_text in examples:
        assert agent._derive_answer_candidate_from_text(slot, participant_text) == participant_text
        result = agent._validate_slot_answer_runtime(
            slot_id="q4_no_open",
            value="not_sure",
            source="stage2",
            user_text=participant_text,
        )
        assert result["valid"] is True
        assert result["value"] == participant_text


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


def test_repeated_question_complaint_skips_current_question() -> None:
    assert SurveyAgent._explicit_question_refusal(
        "stop wasting my time asking the same questions over and over again"
    ) is True


def test_question_refusal_marks_slot_and_moves_forward_once() -> None:
    agent = _agent_in_survey("q8_confidence_unaware")

    async def collect_reply() -> str:
        chunks = []
        async for text, _language in agent.handle_user("i wont answer"):
            chunks.append(text)
        return " ".join(chunks)

    reply = asyncio.run(collect_reply())

    assert agent.state.slots["q8_confidence_unaware"] == "not_sure"
    assert agent.state.current_slot == "q9_open_suggestion"
    assert "skip that one" in reply.lower()
    assert "one thing" in reply.lower()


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
    assert reply == "Great — we'll send you the link. Thanks for your time!"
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
    q10 = agent._slot_definition("q10_military_connection")
    assert agent._derive_answer_candidate_from_text(
        q10, "no the one before this question"
    ) is None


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


def test_open_text_stores_topical_hypothesis_but_not_meta_comments() -> None:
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
    assert meta["valid"] is False
    assert meta["reason"] == "open_text_question_or_navigation"


def test_mixed_familiarity_answer_uses_participant_words_not_model_prose() -> None:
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

    assert result["valid"] is True
    assert result["value"] == "no"
    assert result["next_slot"] == "q4_no_open"


def test_combined_confidence_and_sentiment_answer_uses_current_slot_scale() -> None:
    agent = _agent_in_survey("q8_confidence_unaware")
    text = (
        "id say somewhat confident and for the public dollars question "
        "id say somewhat negative"
    )

    confidence = agent._derive_answer_candidate_from_text(
        agent._slot_definition("q8_confidence_unaware"), text
    )
    sentiment = agent._derive_answer_candidate_from_text(
        agent._slot_definition("q7_dollars_unaware"), text
    )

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
