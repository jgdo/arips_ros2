"""Language model server and ARIPS agent.

ui:=streamlit  chat page of RAI on http://127.0.0.1:8501 (port:=...)
ui:=ros        text interface /arips_rai/... for the chat panel of the web dashboard
"""

import importlib.util
import os

from ament_index_python.packages import get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.conditions import IfCondition, LaunchConfigurationEquals
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    share = get_package_share_directory('arips_rai')
    # <ws>/install/arips_rai -> <ws>
    workspace = os.path.dirname(os.path.dirname(get_package_prefix('arips_rai')))
    chat_page = importlib.util.find_spec('arips_rai.streamlit_app').origin
    python = LaunchConfiguration('python')
    options = ['--use-sim-time', LaunchConfiguration('use_sim_time'),
               '--object-skills', LaunchConfiguration('object_skills'),
               '--knowledge-file', LaunchConfiguration('knowledge_file'),
               '--vision', LaunchConfiguration('vision'),
               '--vision-log', LaunchConfiguration('vision_log')]
    # RAI reads config.toml from the working directory
    config_dir = os.path.join(share, 'config')

    return LaunchDescription([
        DeclareLaunchArgument('ui', default_value='streamlit', choices=['streamlit', 'ros']),
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        DeclareLaunchArgument('object_skills', default_value='true',
                              description='Fetch objects, needs the object skill server. '
                                          'false: only drive to named locations'),
        DeclareLaunchArgument('knowledge_file',
                              default_value=os.path.join(share, 'config', 'knowledge.yaml'),
                              description='Furniture and objects the robot knows'),
        DeclareLaunchArgument('vision', default_value='true',
                              description='Questions about camera images when fetching objects, '
                                          'needs the vision file of the language model'),
        DeclareLaunchArgument('vision_log', default_value='~/.ros/arips_rai_images',
                              description='Folder for the images and answers of the last 20 '
                                          'commands, empty for none'),
        DeclareLaunchArgument('port', default_value='8501', description='Port of the chat page'),
        DeclareLaunchArgument('start_llm', default_value='true',
                              description='Start llama-server, false if it already runs'),
        DeclareLaunchArgument('llm_dir', default_value=os.path.join(workspace, 'llm'),
                              description='Folder with llama.cpp/ and models/'),
        DeclareLaunchArgument('python',
                              default_value=os.path.join(workspace, '.venv-rai/bin/python'),
                              description='Python of the environment with rai_core'),
        ExecuteProcess(
            condition=IfCondition(LaunchConfiguration('start_llm')),
            cmd=['bash', os.path.join(share, 'scripts', 'start_llm_server.sh'),
                 '--llm-dir', LaunchConfiguration('llm_dir')],
            name='llm_server', output='screen'),
        ExecuteProcess(
            condition=LaunchConfigurationEquals('ui', 'ros'),
            cmd=[python, '-m', 'arips_rai.agent_node', *options],
            cwd=config_dir, name='arips_rai_agent', output='screen'),
        ExecuteProcess(
            condition=LaunchConfigurationEquals('ui', 'streamlit'),
            cmd=[python, '-m', 'streamlit', 'run', '--server.address', '127.0.0.1',
                 '--server.port', LaunchConfiguration('port'), '--server.headless', 'true',
                 '--browser.gatherUsageStats', 'false', '--server.fileWatcherType', 'none',
                 chat_page, '--', *options],
            cwd=config_dir, name='arips_rai_chat', output='screen'),
    ])
