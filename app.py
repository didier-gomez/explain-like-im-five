import streamlit as st
# Import the new persistence utility
from gcs_persistence import load_chroma_from_gcs

st.set_page_config(page_title="Explain Like I'm Five", layout="wide")

@st.cache_resource
def initialize_vector_db():
    load_chroma_from_gcs()
    return "Vector DB Initialization Complete (Status: Loaded or Empty)" 

# Run the initialization
status_message = initialize_vector_db()

st.title("Explain Like I'm Five (RAG Engine)")

st.info(status_message)

if __name__ == "__main__":
    st.write("Current Phase: Persistence Verification.")
    st.text_input("Ask a question about a complex topic (e.g., 'How do black holes form?')", key="query")
    st.slider("Complexity Level", min_value=5, max_value=15, step=5, value=5, key="complexity")
    
    if st.button("Generate Explanation"):
        # This will later call the R.2/R.3/R.4 functions
        st.success("The RAG chain will run here once the backend is complete!")