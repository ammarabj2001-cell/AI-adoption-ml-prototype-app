"""Shows the Flask design (templates/index.html) inside Streamlit, using app.py for predictions."""
import tempfile
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from app import app as flask_app

st.set_page_config(page_title="AI Adoption Feasibility", page_icon="🧭", layout="wide")

# Lets the page talk to Python through Streamlit instead of calling Flask over the web
BRIDGE = """<script>
const send=(type,data)=>parent.postMessage({isStreamlitMessage:true,type,...data},'*');
let waiting={},markReady;
const ready=new Promise(done=>markReady=done);
addEventListener('message',e=>{
  if(e.data.type!=='streamlit:render')return;
  markReady();
  const r=e.data.args.result;
  if(r&&waiting[r.id]){waiting[r.id](r.data);waiting={}}
});
async function predict(values){
  await ready;
  return new Promise(done=>{
    const id=String(Date.now()+Math.random());
    waiting[id]=done;
    send('streamlit:setComponentValue',{value:{id,values},dataType:'json'});
  });
}
send('streamlit:componentReady',{apiVersion:1});
</script>
"""
FETCH = "await(await fetch('/predict',{method:'POST',body:new FormData(form)})).json()"


# Streamlit's frame cannot scroll, so the page needs its own scrolling areas
SCROLL = """
main{height:100vh;min-height:0;overflow-y:auto}
@media(min-width:851px){main{grid-template-rows:100vh;overflow:hidden}section{height:100vh;overflow-y:auto}}
"""


@st.cache_resource
def build_page():
    html = flask_app.test_client().get("/").get_data(as_text=True)
    if FETCH not in html:
        raise RuntimeError("templates/index.html does not match this streamlit_app.py")
    html = html.replace(FETCH, "await predict(Object.fromEntries(new FormData(form)))")
    html = html.replace("<script>", BRIDGE + "<script>", 1)
    html = html.replace("</style>", SCROLL + "</style>", 1)
    folder = Path(tempfile.mkdtemp())
    (folder / "index.html").write_text(html, encoding="utf-8")
    return components.declare_component("adoption_ui", path=str(folder))


# Remove Streamlit's margins so the page fills the window
st.markdown("""<style>
header,footer{display:none!important}
.block-container,[data-testid="stMainBlockContainer"]{padding:0!important;max-width:100%!important}
iframe{height:100vh!important;display:block}
</style>""", unsafe_allow_html=True)

page = build_page()
request = st.session_state.get("ui")
result = None
if request:
    reply = flask_app.test_client().post("/predict", data=request["values"])
    result = {"id": request["id"], "data": reply.get_json()}
page(result=result, key="ui", default=None)
