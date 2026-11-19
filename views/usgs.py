from dashboard.shell import render
from dashboard import unified

render(unified.usgs_monitor, needs_data=True)
