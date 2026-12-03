"""A question about the chat itself is answered from the chat, not declined.

Found live on a voice call: "What did I just ask you?" came back as "that's outside what I
can help with" because the router called it off_topic.
"""
import asyncio
import json

from app import router
from app.router import decide_path, route
from tests.test_search_query import FakeTrace, features


def test_a_question_about_the_conversation_goes_to_the_chat_path():
    assert decide_path(features(about_conversation=True)) == "smalltalk"


def test_it_wins_over_a_mistaken_off_topic_flag():
    assert decide_path(features(about_conversation=True, off_topic=True)) == "smalltalk"


def test_real_off_topic_requests_are_still_declined():
    assert decide_path(features(off_topic=True)) == "decline"


def test_account_and_human_signals_still_outrank_it():
    assert decide_path(features(about_conversation=True, wants_human=True)) == "handoff"
    assert decide_path(features(about_conversation=True, wants_change=True)) == "agent"


def test_older_model_replies_without_the_field_still_work():
    data = features(); data.pop("about_conversation", None)
    assert decide_path(data) == "rag"


def test_route_returns_smalltalk_for_it():
    async def fake(messages, **kw):
        return json.dumps(features(about_conversation=True)), {"prompt_tokens": 1, "completion_tokens": 1}
    router.complete = fake
    history = [{"role": "user", "content": "What does the Pro plan cost?"},
               {"role": "assistant", "content": "$149 a month."},
               {"role": "user", "content": "What did I just ask you?"}]
    path = asyncio.run(route("What did I just ask you?", history, {}, FakeTrace()))
    assert path == "smalltalk"


def test_the_prompt_defines_the_field():
    from app.prompts import ROUTER_SYSTEM
    assert '"about_conversation"' in ROUTER_SYSTEM and "never off_topic" in ROUTER_SYSTEM


if __name__ == "__main__":
    passed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print(f"ok   {name}"); passed += 1
    print(f"\n{passed} passed")
