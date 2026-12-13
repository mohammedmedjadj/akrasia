# arXiv submission checklist

- **Title:** What Daily Study Logs Can and Cannot Reveal About Procrastination: Evidence from 27,769 Course Enrolments
- **Author:** Mohammed Reda Medjadj (independent researcher, France)
- **Files:** upload `paper/akrasia_overleaf.zip` (built by `make paper`: main.tex, numbers.tex, table_controls.tex,
  refs.bib, figures). arXiv compiles it with pdfLaTeX + BibTeX; check the preview PDF before submitting.
- **Primary category:** cs.CY (computers and society; learning analytics) or q-bio.NC; cross-list: stat.AP, econ.GN. Check first which of these the
  account can post to without a new endorsement.
- **License:** CC BY 4.0 (matches the data licences; Mohammed's decision).
- **Comments field:** "10 pages, 4 figures, 1 table. Code, pre-registration and results: <repository URL once public>".
- **Abstract:** paste the abstract from the compiled PDF (plain text; arXiv limit 1,920 characters).
- **Before submitting:** remove "Draft for comments" from `\date` in `paper/main.tex`; make the GitHub repository
  public (GitHub → Settings → General → Danger Zone → Change visibility) and set the default branch to
  `claude/akrasia-project-setup-w2atub` (Settings → General → Default branch), so the link shows the code.
