import streamlit as st

# On Streamlit Community Cloud, keys come from the app's secrets, not a .env file. Copy them into
# the environment before importing the modules that read it. Locally there are no secrets; .env is used.
try:
    for key in ("DATABASE_URL", "GROQ_API_KEY"):
        if key in st.secrets:
            os.environ.setdefault(key, st.secrets[key])
except Exception:
    pass

st.navigation(
    [
        st.Page("chat.py", title="Chat", icon=":material/chat:", default=True),
        st.Page("trends_page.py", title="Trends web", icon=":material/hub:"),
    ],
    position="top",
).run()
