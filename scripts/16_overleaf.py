"""Step 16: build paper/akrasia_overleaf.zip — everything Overleaf needs to compile the paper
(main.tex, numbers.tex, refs.bib and the PDF figures it includes, under figures/)."""
import re
import zipfile

from akrasia.config import path

if __name__ == "__main__":
    tex = path("paper/main.tex").read_text()
    figs = sorted(set(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)))
    out = path("paper/akrasia_overleaf.zip")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in ("main.tex", "numbers.tex", "refs.bib"):
            z.write(path(f"paper/{f}"), f)
        for f in figs:
            src = path(f"figures/{f}")
            if not src.exists():
                raise FileNotFoundError(src)
            z.write(src, f"figures/{f}")
    print(f"wrote {out} ({out.stat().st_size // 1024} KB): main.tex, numbers.tex, refs.bib + {len(figs)} figures")
