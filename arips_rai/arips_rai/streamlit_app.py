"""RAI's chat page with the ARIPS agent. Start it with arips_rai.launch.py."""

import streamlit as st
from rai.frontend.streamlit import run_streamlit_app

from arips_rai.agent import AripsAgent, create_agent, create_connector, parse_arguments

st.set_page_config(page_title='ARIPS', page_icon=':robot:')


@st.cache_resource
def get_agent(use_sim_time: bool, object_skills: bool, knowledge_file: str) -> AripsAgent:
    return create_agent(
        create_connector('arips_rai_chat', use_sim_time), object_skills, knowledge_file)


arguments = parse_arguments()

run_streamlit_app(
    get_agent(arguments.use_sim_time, arguments.object_skills, arguments.knowledge_file),
    'ARIPS',
    'Hi, I am ARIPS. What should I do?' if arguments.object_skills else
    'Hi, I am ARIPS. Where should I drive?',
)
