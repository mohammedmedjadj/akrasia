# Akrasia: what study logs can and cannot reveal about procrastination

Why do students put work off, and can we see it in the traces they leave online? This project analyses the daily
activity of 27,769 course enrolments at the Open University and compares it with simulated students who are impatient
in different ways.

**Paper:** [`paper/akrasia.pdf`](paper/akrasia.pdf) (10 pages, preprint, not peer-reviewed).
**Author:** Mohammed Reda Medjadj, high-school student, France.

## What I found

<!-- RESULTS:START -->
1. Students work most on the day they hand in, not on the deadline. Effort on a 0–3 scale is 1.59 on the hand-in day and 0.63 the day after. Two other datasets show the same peak: a randomized experiment (13.4 pages on the hand-in day) and logs from European university courses (16.2 events, against 2.6 the day before).
2. Daily effort alone cannot tell whether one student is present-biased. For students like these, it would take 271 to 1,020 assignments per student; a course gives about 6.
3. Adding the decision to hand in makes present bias measurable. Present-biased simulated students predict hidden behaviour better than steadily impatient ones, but the first estimate was too good: controls cut the advantage from +81.7 to +24.4 (thousandths of a log-likelihood unit per day). What is left holds in 7 of 7 course modules, and still needs a test on new data.
4. The students look naive rather than aware of their own bias, and a test on the randomized experiment points the same way without being conclusive.
<!-- RESULTS:END -->

![Effort by day, aligned on the hand-in day or on the deadline](figures/fig10_submission_aligned.png)

*The same assignments aligned on the day they were handed in, or on the deadline.*

Every other result, including the predictions that failed, is in [`docs/all_results.md`](docs/all_results.md).

## How it works

1. Each course is cut into windows of up to 35 days before a deadline. Clicks on study pages become a daily
   effort level from 0 to 3.
2. Simulated students weigh, each day, the effort of working now against a reward that comes later. Some
   discount the future steadily (exponential); others give extra weight to today (present bias, or β-δ).
3. The models are fitted on half of each student's assignments and must predict the other half.
4. Before trusting a fitted number, I simulate students whose settings are known and check that the method
   finds them again.

## What was registered in advance

[`prereg/hypotheses.md`](prereg/hypotheses.md) holds dated entries, committed before the analyses they describe. Many were
added during the project, after an earlier result had raised a doubt, and say so. One early entry (A3) was
committed together with the fits it concerns. Not registered: the first observation
that effort peaks on the hand-in day in the Open University data (its two replications were), the simulation with more
assignments per student, and the prediction of failure from the effort-only agent. [`DECISIONS.md`](DECISIONS.md) lists the choices made along the
way, and [`docs/review_log.md`](docs/review_log.md) the errors found and fixed.

## Use of AI

The code, the analyses and drafts of the text were produced with extensive assistance from an AI coding agent (Claude
Code, Anthropic) working under my direction. The commit history shows it, and the paper says so.

## Reproduce

You need [uv](https://docs.astral.sh/uv/) and an internet connection. The scripts download the data.

```bash
uv sync --extra jax --extra app --extra bayes
```

```bash
make data features exp1 stakes
```

This rebuilds the trajectories and the first finding in minutes. `make all` runs everything; the model fits take many
hours on 4 CPUs. Tests: `uv run pytest -q`.

**Demo.** "Which procrastinator are you?" takes your effort before one past deadline and shows the closest simulated
student. One assignment gives a very rough estimate.

```bash
uv run streamlit run app/streamlit_app.py
```

<img src="figures/app_screenshot.png" width="460" alt="Screenshot of the demo">

## Where things are

| Path | Content |
|---|---|
| `paper/` | the paper and a 2-page short version (`paper/cogsci/`) |
| `src/akrasia/`, `scripts/` | the library, and one script per step |
| `configs/` | every setting |
| `results/`, `figures/` | all numbers and figures, produced by the scripts |
| `docs/` | all results, literature check, review log, teacher dashboard, and a study protocol (design only, nothing collected) |

## Data and licences

- **Open University Learning Analytics Dataset** (CC BY 4.0): Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2017). *Scientific
  Data*, 4, 170171. https://doi.org/10.1038/sdata.2017.171. `data/processed/trajectories.parquet` and the fitted
  parameters in `results/` are derived from it.
- **Replication of Ariely and Wertenbroch (2002)** (CC BY 4.0): Hyndman, K., & Bisin, A. (2026). ResearchBox 3063.
  https://researchbox.org/3063
- **ISILA xAPI logs** (CC BY 4.0): López-Pernas, S., et al. (2025). https://doi.org/10.5281/zenodo.18793674
- **Zhang & Ma (2024)**, *Scientific Reports*, 14, 14642. https://doi.org/10.1038/s41598-024-65110-4. Downloaded from
  https://osf.io/z548y/ and not redistributed here.

The code is under the [MIT licence](LICENSE); the paper and figures are under CC BY 4.0. To cite this work, see
[`CITATION.cff`](CITATION.cff).
