# interface: ask a question, read the history of the project, compare the methods, look at the popularity
# run from root: streamlit run src/app.py

import streamlit as st

from interface.common import keep_state, show_settings

st.set_page_config(page_title="DeepQuery Papers", page_icon=":material/search:", layout="wide", initial_sidebar_state=380)

page = st.navigation([
    st.Page("interface/ask.py", title="Ask a question", icon=":material/search:", default=True),
    st.Page("interface/history.py", title="Project history", icon=":material/timeline:"),
    st.Page("interface/compare.py", title="Compare the methods", icon=":material/bar_chart:"),
    st.Page("interface/popularity.py", title="Popularity", icon=":material/trending_up:"),
], position="top")

# the hint of Streamlit covers the end of a long question
st.html('<style>[data-testid="InputInstructions"] {display: none}</style>')
keep_state({"expert": False, "step": 1})
show_settings()
page.run()
