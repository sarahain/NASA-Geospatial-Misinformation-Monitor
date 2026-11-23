from dashboard.shell import render
from dashboard import satellite_stack

render(satellite_stack.satellite_page, needs_data=True)
