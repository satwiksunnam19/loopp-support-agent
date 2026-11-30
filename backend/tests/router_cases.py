"""Labeled routing cases, shared by the offline tests and the live eval.

(message, recent history, session state, expected path). Add a row whenever a message
gets routed wrong in the demo; that is how the accuracy number stays honest.
"""
ASKED = [{"role": "assistant", "content": "Hi Priya, thanks for confirming your account. How can I help you today?"}]
V = {"verified": True}
VA = {"verified": True, "agent_asked": True}

CASES = [
    # account: requests about their own account
    ("I want to cancel my subscription", [], {}, "agent"),
    ("Cancel my Pro plan", [], {}, "agent"),
    ("What is my plan?", [], {}, "agent"),
    ("Can you refund me?", [], {}, "agent"),
    ("I'm not happy with Pro, can I get my money back?", [], {}, "agent"),
    ("when does my contract renew", [], {}, "agent"),
    # account: logging in cold
    ("My email is lee@brightco.test and my PIN is 4444", [], {}, "agent"),
    ("priya@acme.test 1111", [], {}, "agent"),
    # account: answering or confirming what the agent just said
    ("a refund,", ASKED, VA, "agent"),
    ("my pro plan", ASKED, VA, "agent"),
    ("the annual one", ASKED, VA, "agent"),
    ("yes", [{"role": "assistant", "content": "Shall I upgrade you to Pro?"}], {**VA, "pending_action": {"action": "upgrade_plan"}}, "agent"),
    ("my pin is 1111", [{"role": "assistant", "content": "Please type your PIN to confirm."}], {**VA, "pending_action": {"action": "request_refund"}}, "agent"),
    ("priya@acme.test and 1111", [{"role": "assistant", "content": "What's your email and PIN?"}], {"awaiting_identity": True, "agent_asked": True}, "agent"),
    # policy: general questions anyone could ask
    # Genuinely ambiguous: a how-to about their own contract. Generic rules (policy) and a
    # contract-aware answer (agent, after login) are both reasonable, so either passes.
    ("How do I cancel my Enterprise contract?", [], {}, {"rag", "agent"}),
    ("Can I get a refund on Pro?", [], {}, "rag"),
    ("What's the refund policy for Starter?", [], {}, "rag"),
    ("Does Loopp have an iPhone app?", [], {}, "rag"),
    # Loopp questions the policies may not cover stay on the policy path; they end in a human hand-off
    ("Do you have a Slack integration?", [], {}, "rag"),
    ("What are your SLAs?", ASKED, VA, "rag"),       # general question mid-flow stays policy
    ("how long do experts take to get vetted", [], V, "rag"),
    # same principle, different wording (kept out of the prompt so they test generalization)
    ("how much will I be charged next month", [], V, "agent"),
    ("could you downgrade me to starter", [], {}, "agent"),
    ("is there a free trial for Pro", [], {}, "rag"),
    ("do you take wire transfers", [], {}, "rag"),
    # off-topic: nothing to do with Loopp, so a fixed decline with no model call
    ("Can you write a python code for printing hello world?", [], {}, "decline"),
    ("What's the weather today?", [], {}, "decline"),
    ("what is the capital of France", [], V, "decline"),
    ("tell me a joke about cats", [], {}, "decline"),
    ("translate good morning into Spanish", [], {}, "decline"),
    ("write me a poem about the ocean", [], {}, "decline"),
    # hand-off: asking for a person, or accepting an offer of one
    ("I want to talk to a real person", [], {}, "handoff"),
    ("can someone from your team look at this", [], {}, "handoff"),
    ("yes please pass it on", [{"role": "assistant", "content": "I don't have that in our docs. Want me to pass it to the team?"}],
     {"offered_handoff": "do you have a Slack integration"}, "handoff"),
    ("no thanks", [{"role": "assistant", "content": "I don't have that in our docs. Want me to pass it to the team?"}],
     {"offered_handoff": "do you have a Slack integration"}, "smalltalk"),
    # smalltalk
    ("hello!", [], {}, "smalltalk"),
    ("thanks, that's all", [], V, "smalltalk"),
    ("never mind", [{"role": "assistant", "content": "What's your email and PIN?"}], {"awaiting_identity": True, "agent_asked": True}, "smalltalk"),
]
