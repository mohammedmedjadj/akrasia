"""Step 61: build paper/akrasia_arxiv.tar.gz, the source package to upload to arXiv.

arXiv compiles with pdfLaTeX but does not reliably run BibTeX, so the package contains the compiled bibliography
(main.bbl) next to main.tex, numbers.tex, the generated tables and the PDF figures. The script compiles the paper in a
temporary folder (pdflatex, bibtex, pdflatex x2), checks that LaTeX reported no error or undefined reference, then
writes the archive and a copy of the PDF (paper/akrasia_arxiv_preview.pdf) to check against arXiv's preview.
Needs pdflatex and bibtex on the PATH.
"""
import re
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

from akrasia.config import path

if __name__ == "__main__":
    tex = path("paper/main.tex").read_text()
    figs = sorted(set(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)))
    tables = sorted(set(re.findall(r"\\input\{(table_[a-z_]+)\}", tex)))
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        for f in ("main.tex", "numbers.tex", "refs.bib", *[f"{t}.tex" for t in tables]):
            shutil.copy(path(f"paper/{f}"), d / f)
        (d / "figures").mkdir()
        for f in figs:
            shutil.copy(path(f"figures/{f}"), d / "figures" / f)
        run = lambda *c: subprocess.run(c, cwd=d, capture_output=True, text=True, check=False)   # errors are read from the log
        run("pdflatex", "-interaction=nonstopmode", "main")
        run("bibtex", "main")
        run("pdflatex", "-interaction=nonstopmode", "main")
        log = run("pdflatex", "-interaction=nonstopmode", "main").stdout
        errors = [ln for ln in log.splitlines() if ln.startswith("!") or "undefined" in ln]
        if errors or not (d / "main.pdf").exists():
            raise SystemExit("LaTeX problems:\n" + "\n".join(errors[:20]))
        out = path("paper/akrasia_arxiv.tar.gz")
        with tarfile.open(out, "w:gz") as t:
            for f in ("main.tex", "main.bbl", "numbers.tex", *[f"{x}.tex" for x in tables]):
                t.add(d / f, f)
            for f in figs:
                t.add(d / "figures" / f, f"figures/{f}")
        shutil.copy(d / "main.pdf", path("paper/akrasia_arxiv_preview.pdf"))
        pages = re.search(r"Output written on main.pdf \((\d+) pages", log)
    print(f"wrote {out} ({out.stat().st_size // 1024} KB) and paper/akrasia_arxiv_preview.pdf "
          f"({pages.group(1) if pages else '?'} pages, {len(figs)} figures)")
