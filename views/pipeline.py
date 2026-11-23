from dashboard.shell import render
from dashboard import explorer

render(explorer.pipeline_page, needs_data=True)
