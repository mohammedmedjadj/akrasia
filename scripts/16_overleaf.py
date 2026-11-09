"""Step 16: build paper/akrasia_overleaf.zip — everything Overleaf needs to compile the paper
(main.tex, numbers.tex, refs.bib, the generated tables it inputs and the PDF figures it includes, under figures/)."""
import re
import zipfile

from akrasia.config import path

if __name__ == "__main__":
    tex = path("paper/main.tex").read_text()
    figs = sorted(set(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)))
    out = path("paper/akrasia_overleaf.zip")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        tables = sorted(set(re.findall(r"\\input\{(table_[a-z_]+)\}", tex)))      # generated tables
        for f in ("main.tex", "numbers.tex", "refs.bib", *[f"{t}.tex" for t in tables]):
            z.write(path(f"paper/{f}"), f)
        for f in figs:
            src = path(f"figures/{f}")
            if not src.exists():
                raise FileNotFoundError(src)
            z.write(src, f"figures/{f}")
    print(f"wrote {out} ({out.stat().st_size // 1024} KB): main.tex, numbers.tex, refs.bib + {len(figs)} figures")
    # CogSci short paper (paths flattened for Overleaf)
    ctex = path("paper/cogsci/main.tex").read_text()
    cfigs = sorted(set(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", ctex)))
    flat = ctex.replace("\\input{../numbers}", "\\input{numbers}").replace("\\bibliography{../refs}", "\\bibliography{refs}")
    cout = path("paper/akrasia_cogsci_overleaf.zip")
    with zipfile.ZipFile(cout, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("main.tex", flat)
        z.write(path("paper/numbers.tex"), "numbers.tex")
        z.write(path("paper/refs.bib"), "refs.bib")
        for f in cfigs:
            z.write(path(f"figures/{f}"), f"figures/{f}")
    print(f"wrote {cout} ({cout.stat().st_size // 1024} KB): CogSci short paper + {len(cfigs)} figures")
