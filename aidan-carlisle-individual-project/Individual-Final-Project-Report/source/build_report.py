"""
Build the individual report from report.md: a Word file (.docx) and the PDF to submit.

    pip install pypandoc_binary matplotlib pandas
    python make_figures.py
    python build_report.py

Word: pandoc (reference.docx styles, if present). PDF: pandoc -> standalone HTML (style.css, MathML),
printed by headless Google Chrome. Output: ../aidan-carlisle-final-project.pdf and source/report.docx.
"""
import shutil
import subprocess
from pathlib import Path

import pypandoc

HERE = Path(__file__).resolve().parent
PDF = HERE.parent / "aidan-carlisle-final-project.pdf"
CHROME = next((p for p in ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
                           shutil.which("google-chrome") or "", shutil.which("chromium") or ""] if p and Path(p).exists()),
              None)

extra = ["--resource-path", str(HERE)]
ref = HERE / "reference.docx"
pypandoc.convert_file(str(HERE / "report.md"), "docx", outputfile=str(HERE / "report.docx"),
                      extra_args=extra + ([f"--reference-doc={ref}"] if ref.exists() else []))
print("wrote", HERE / "report.docx")

html = HERE / "report.html"
pypandoc.convert_file(str(HERE / "report.md"), "html5", outputfile=str(html),
                      extra_args=extra + ["--standalone", "--mathml", "--embed-resources",
                                          f"--css={HERE / 'style.css'}", "--metadata", "lang=en"])
if CHROME is None:
    raise SystemExit("Google Chrome not found: open report.html in a browser and print it to PDF")
subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                f"--print-to-pdf={PDF}", html.as_uri()], check=True, capture_output=True)
html.unlink()
print("wrote", PDF)
