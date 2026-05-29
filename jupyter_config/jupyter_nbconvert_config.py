# Project nbconvert settings for PDF export from Jupyter ("Download as PDF").
# Requires: brew install pandoc tectonic
# Start Jupyter with: ./scripts/start_jupyter.sh

c.PDFExporter.latex_command = ["tectonic", "{filename}"]
