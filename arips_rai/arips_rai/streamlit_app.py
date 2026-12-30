"""RAI's chat page with the ARIPS agent. Start it with arips_rai.launch.py."""

import streamlit as st
from rai.frontend.streamlit import run_streamlit_app

from arips_rai.agent import (
    AripsAgent, create_agent, create_connector, create_vision, parse_arguments)

st.set_page_config(page_title='ARIPS', page_icon=':robot:')


@st.cache_resource
def get_agent(use_sim_time: bool, object_skills: bool, knowledge_file: str, use_vision: bool,
              vision_log: str) -> AripsAgent:
    connector = create_connector('arips_rai_chat', use_sim_time)
    vision = create_vision(connector, vision_log) if use_vision else None
    return create_agent(connector, object_skills, knowledge_file, vision)


arguments = parse_arguments()

run_streamlit_app(
    get_agent(arguments.use_sim_time, arguments.object_skills, arguments.knowledge_file,
              arguments.vision, arguments.vision_log),
    'ARIPS',
    'Hi, I am ARIPS. What should I do?' if arguments.object_skills else
    'Hi, I am ARIPS. Where should I drive?',
)
