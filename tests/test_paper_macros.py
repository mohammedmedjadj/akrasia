"""Every \\macro used in paper/main.tex that looks like a result macro must be defined in
paper/numbers.tex and must not be '??' (CLAUDE.md §1.1)."""
import re

import pytest

from akrasia.config import path

NUM = path("paper/numbers.tex")
pytestmark = pytest.mark.skipif(not NUM.exists(), reason="run `make paper` first")


@pytest.mark.parametrize("texfile", ["paper/main.tex", "paper/cogsci/main.tex"])
def test_all_result_macros_defined(texfile):
    defined = dict(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}", NUM.read_text()))
    tex = path(texfile).read_text()
    used = set(re.findall(r"\\([A-Za-z]+)", tex))
    builtin = set(re.findall(r"\\([A-Za-z]+)", r"""\documentclass\usepackage\graphicspath\input\title\author\date
        \begin\end\maketitle\section\subsection\paragraph\citep\emph\item\label\ref\textbf\textcolor\today
        \includegraphics\linewidth\caption\centering\hfill\url\bibliographystyle\bibliography\beta\delta\lambda
        \kappa\tau\theta\pi\mid\log\exp\ge\le\geq\leq\mathbb\to\infty\hline\times\cdot\ln\textit\mathrm""")) | {"rho", "sum", "approx", "in", "pm", "appendix", "citet", "bmod", "texttt", "small", "vspace", "omega", "max", "text", "toprule", "midrule", "bottomrule", "ldots", "citealp", "mathbf", "quad", "setlength", "tabcolsep", "endfirsthead", "endhead", "propto"}
    missing = sorted(m for m in used - builtin if m not in defined)
    assert not missing, f"undefined macros: {missing}"
    unknown = sorted(k for k in used & set(defined) if defined[k] == "??")
    assert not unknown, f"macros without a result: {unknown}"
