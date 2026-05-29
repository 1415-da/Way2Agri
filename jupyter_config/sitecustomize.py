"""Loaded via PYTHONPATH when using scripts/start_jupyter.sh.

Redirects Jupyter nbconvert /nbconvert/pdf/ to WebPDFExporter so
File -> Download as PDF works without a full LaTeX install.
"""

try:
    import jupyter_server.nbconvert.handlers as _handlers

    if not getattr(_handlers.get_exporter, "_way2agri_webpdf_patch", False):
        _original_get_exporter = _handlers.get_exporter

        def get_exporter(format, **kwargs):
            if format == "pdf":
                format = "webpdf"
            return _original_get_exporter(format, **kwargs)

        get_exporter._way2agri_webpdf_patch = True
        _handlers.get_exporter = get_exporter
except ImportError:
    pass
