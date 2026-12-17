"""Legacy threading prototype frontend disabled for security reasons."""

import streamlit as st

st.error(
    "This legacy prototype frontend (`streamlit_frontend_threading.py`) is disabled for security reasons "
    "(no session isolation, output sanitization, or tool authorization). "
    "Run the supported application instead: `streamlit run streamlit_frontend_database.py`"
)
st.stop()
