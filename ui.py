import streamlit as st

st.set_page_config(page_title="Cognos Workspace", layout="wide", page_icon="▲")

st.markdown("""
<meta http-equiv="refresh" content="0; url=http://localhost:8000/" />
<script>
    window.location.replace("http://localhost:8000/");
</script>
<style>
body {
    background-color: #06080A;
    color: #dce3eb;
    font-family: sans-serif;
    display: flex;
    justify-content: center;
    align-items: center;
    height: 100vh;
    margin: 0;
}
.message-box {
    text-align: center;
    background-color: #0F1319;
    border: 1px solid #1B2228;
    padding: 30px;
    border-radius: 12px;
    box-shadow: 0 4px 20px rgba(0,0,0,0.5);
}
a {
    color: #00e475;
    text-decoration: none;
    font-weight: bold;
}
a:hover {
    text-decoration: underline;
}
</style>
<div class="message-box">
    <h2>Launching Pure Website...</h2>
    <p>Redirecting to <a href="http://localhost:8000/">http://localhost:8000/</a></p>
</div>
""", unsafe_allow_html=True)


