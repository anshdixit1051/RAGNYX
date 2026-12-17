"""Legacy prototype backend disabled for security reasons.

This early prototype shared `chatbot.db` without session ownership isolation,
output sanitization, prompt-injection guards, or tool authorization.
Use `langgraph_database_backend.py` instead.
"""

raise RuntimeError(
    "langgraph_backend.py is disabled for security reasons "
    "(no session isolation, injection protection, or tool authorization). "
    "Use langgraph_database_backend.py instead."
)
