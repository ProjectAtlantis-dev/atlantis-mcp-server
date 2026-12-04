import logging

logger = logging.getLogger("dynamic_function")

# Tools/ holds the tools Astrid uses to install packages on this machine.
# Chat loads Setup/Robot/Tools automatically for Setup's Robot, alongside any
# package tool folders Setup/Robot/main.py names in tool_folders().


@visible
@index
async def index():
    """Setup package installer tools"""
    return "Setup robot tools"
