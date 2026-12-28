"""RAI's chat page with the ARIPS agent. Start it with arips_rai.launch.py."""

import argparse

import streamlit as st
from rai.frontend.streamlit import run_streamlit_app

from arips_rai.agent import AripsAgent, create_agent, create_connector

st.set_page_config(page_title='ARIPS', page_icon=':robot:')


@st.cache_resource
def get_agent(use_sim_time: bool) -> AripsAgent:
    return create_agent(create_connector('arips_rai_chat', use_sim_time))


parser = argparse.ArgumentParser()
parser.add_argument('--use-sim-time', default='false')
arguments = parser.parse_args()

run_streamlit_app(
    get_agent(arguments.use_sim_time.lower() == 'true'),
    'ARIPS',
    'Hi, I am ARIPS. Where should I drive?',
)
