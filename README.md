# Root-Cause Diagnosis with a Bayesian Network

Final project for COMP 560 (Artificial Intelligence), Fall 2026.

| Team member | PID |
|---|---|
| Dipendra Kandel | 730761234 |
| Aarav Tiwari | 730773007 |
| Ayug Poudel | 730768375 |

## What's in here

| Deliverable | Where |
|---|---|
| Paper (PDF, 4 pages, NeurIPS style) | [`paper/paper.pdf`](paper/paper.pdf) |
| Paper source (LaTeX) | [`paper/`](paper/) |
| Slides | [`slides/slides.pdf`](slides/slides.pdf) |
| Demo | We showed it live during our presentation on Nov 19. You can run it with `streamlit run app.py` (see [the demo section](#the-demo)). |
| Code | [`diagnose/`](diagnose/), [`experiments/`](experiments/), [`app.py`](app.py) |
| Results (CSVs + plots) | [`results/`](results/) |

## The project

When one service in a software system goes down, the services that depend on
it usually go down too, and monitoring fires off a bunch of alarms. Some of
those alarms are false, and some broken services don't alarm at all. The
on-call engineer then has to figure out which service actually started it.

We modeled this as a Bayesian network and asked two questions:

1. Given the alarms, does Bayesian inference find the root cause more often
   than simple rules of thumb?
2. How do exact inference and likelihood weighting (sampling) compare in
   accuracy and speed as the graph gets bigger and the alarms get noisier?

Everything is simulated, so we always know the true root cause. There's no
training and no outside dataset; all the probabilities are set by hand.

**What we found:**

- Bayesian inference beat both heuristics at every noise level we tried. At
  default noise, exact inference gets 0.74 top-1 accuracy vs 0.65 for the best
  heuristic. With a 30% false-alarm rate it's 0.40 vs 0.23.
- Likelihood weighting is about as accurate as exact inference.
- Exact inference blows up as 2^N and goes over our 0.1 s per incident limit at
  N = 18. Likelihood weighting stays at a few milliseconds.
- Likelihood weighting gets worse on incidents with lots of alarms. Its
  effective sample size drops from 72 to around 5-7 (out of 1,000) at low
  noise, though top-1 accuracy only drops by at most 0.04.

### Model

- A random DAG of N services (12 by default). An edge `j -> i` means `i`
  depends on `j`, so a failure can spread from `j` to `i`. Each node has 0-3
  parents.
- Root cause `R`: uniform over the services, one fault at a time.
- Failures `F_i`: the root always fails. Every other service fails with
  probability `1 - (1 - leak) * (1 - p_prop)^(# failed parents)` (noisy-OR).
  Defaults: `p_prop = 0.7`, `leak = 0.01`.
- Alarms `A_i`: a failed service alarms with probability `1 - fn_rate`, a
  healthy one with probability `fp_rate`. Defaults: `fn_rate = 0.1`,
  `fp_rate = 0.05`.
- We want `P(R = r | alarms)` for every service `r`.

### Methods

- **Exact inference** ([`diagnose/exact.py`](diagnose/exact.py)): brute-force
  sum over all `2^N` failure patterns for each possible root.
- **Likelihood weighting** ([`diagnose/sampling.py`](diagnose/sampling.py)):
  sample a root, simulate the cascade, and weight the sample by how well it
  matches the alarms. We also track the effective sample size (ESS).
- **Baselines** ([`diagnose/baselines.py`](diagnose/baselines.py)): blame the
  most upstream alarm, blame the alarm with the most alarmed services below
  it, or guess randomly.

Every method outputs a ranking of suspects, and we check if the true root is
ranked first (top-1) or in the top 3 (top-3).

## Setup

You need Python 3.11+. We tested on macOS (Python 3.11 and 3.14) and Windows 11
(Python 3.13). No GPU or internet needed after installing the packages.

macOS / Linux:

```bash
git clone <this repo's URL>
cd incident-detective
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows (PowerShell):

```powershell
git clone <this repo's URL>
cd incident-detective
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell won't run `Activate.ps1`, run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or just use
`.venv\Scripts\python` instead of `python` in the commands below.

## Reproducing the results

Run these from the repo root.

| What | Command | Roughly how long |
|---|---|---|
| Tests | `python -m pytest -q` | 6-12 s |
| **Every result in the paper** | `python experiments/run_all.py` | 35-50 s |
| Quick version (fewer incidents) | `python experiments/run_all.py --quick` | ~7 s |
| A single experiment | `python experiments/<name>.py` (`--quick` works here too) | 5-10 s each |
| Paper figures (from the CSVs) | `python experiments/paper_figures.py` | ~2 s |
| Demo | `streamlit run app.py` | opens http://localhost:8501 |

`run_all.py` overwrites what's in `results/`. Use `--out DIR` if you want the
output somewhere else.

All the seeds are fixed (base seed 560), so you should get the same numbers we
did. The only things that change are the run times in the scaling experiment,
and sometimes the very last digit of a float in the CSVs if you're on a
different OS (we checked on Windows and Mac, and none of the reported numbers
change).

| Paper result | Script | Output |
|---|---|---|
| Experiment 1: accuracy vs noise | `experiments/accuracy_vs_noise.py` | `results/accuracy_vs_noise.{csv,png}` |
| Experiment 2: sampling convergence | `experiments/sampling_convergence.py` | `results/sampling_convergence.{csv,png}` |
| Experiment 3: scaling with N | `experiments/scaling.py` | `results/scaling.{csv,png}` |
| Experiment 4: where LW struggles | `experiments/failure_case.py` | `results/failure_case.{csv,png,txt}` |
| Figures 1-3 in the paper | `experiments/paper_figures.py` | `paper/figures/{accuracy,cost,failure}.pdf` |

**Building the paper.** We used the official NeurIPS 2023 style file without
changes (we only swapped the footer text for the course name). You can compile
it with [Tectonic](https://tectonic-typesetting.github.io/)
(`cd paper && tectonic paper.tex`), any normal LaTeX install, or by uploading
the `paper/` folder to Overleaf.

### The demo

In the sidebar you can change the graph size, propagation probability, false
and missed alarm rates, number of samples, and the seed. **Inject random
failure** breaks a random service, and **Choose root cause** lets you pick
which one breaks. The page shows the graph (red = failed, thick outline =
alarm), both posteriors next to each other with the true root marked, and
what each method guessed. If you turn the noise up, the posterior gets
flatter.

## Repo layout

```
diagnose/                   the actual model and inference code
  graph.py                  random DAG generator
  model.py                  parameters, noisy-OR, alarms, forward sampling
  exact.py                  exact inference (enumeration)
  sampling.py               likelihood weighting + ESS
  baselines.py              the three baselines
  simulate.py               makes a simulated incident
  metrics.py                top-k, TV distance, confidence intervals
experiments/
  accuracy_vs_noise.py      Experiment 1
  sampling_convergence.py   Experiment 2
  scaling.py                Experiment 3
  failure_case.py           Experiment 4
  run_all.py                runs all four
  paper_figures.py          makes the paper figures from results/*.csv
  common.py                 shared helpers
tests/test_diagnose.py      tests
app.py                      Streamlit demo
results/                    output of run_all.py
paper/                      LaTeX source, figures and the compiled PDF
slides/                     presentation slides
```

## Results

All numbers are from `python experiments/run_all.py`. Numbers in parentheses
are 95% confidence intervals. In experiments 1, 2 and 4, each incident gets
its own random graph (seed `560 + k` for incident `k`), so we're averaging
over different graph shapes too. The paper goes into more detail.

### 1. Accuracy vs noise

N = 12, 300 incidents per setting, 5,000 samples for likelihood weighting.
At default noise (fp 0.05, fn 0.1):

| Method | Top-1 | Top-3 |
|---|---|---|
| Exact inference | 0.74 (0.68-0.78) | 0.93 (0.90-0.96) |
| Likelihood weighting | 0.72 (0.67-0.77) | 0.94 (0.91-0.96) |
| Most upstream alarm | 0.62 (0.56-0.67) | 0.89 (0.85-0.92) |
| Most alarmed descendants | 0.65 (0.60-0.70) | 0.89 (0.85-0.92) |
| Random | 0.08 (0.06-0.12) | 0.24 (0.20-0.29) |

The gap between the Bayesian methods and the heuristics gets bigger as false
alarms go up (0.06 at fp 0.01, 0.16 at fp 0.3). The heuristics trust every
alarm, so one false alarm upstream is enough to throw off "most upstream".
The posterior looks at the whole alarm pattern instead. Missed alarms hurt
everything about equally (the gap stays around 0.07-0.10).

![accuracy vs noise](results/accuracy_vs_noise.png)

### 2. Sampling convergence

N = 12, default noise, 200 incidents.

| Samples | 100 | 1,000 | 10,000 | 100,000 |
|---|---|---|---|---|
| TV distance to exact | 0.156 | 0.057 | 0.026 | 0.010 |
| Top-1 agreement with exact | 0.82 | 0.91 | 0.94 | 0.94 |
| Mean ESS | 9 | 65 | 557 | 5,446 |

The error drops with a log-log slope of about -0.4, a bit slower than
1/sqrt(samples). Agreement levels off at 0.93-0.94; of the 13 incidents that
still disagree at 100,000 samples, 12 are basically ties in the exact
posterior (top two within 0.005).

![sampling convergence](results/sampling_convergence.png)

### 3. Scaling

100 incidents per size, 5,000 samples for LW. We stop exact inference once it
takes more than 0.1 s per incident.

| N | 6 | 10 | 12 | 14 | 16 | 18 |
|---|---|---|---|---|---|---|
| Exact (ms per incident) | 0.1 | 0.5 | 2.6 | 9.5 | 48 | 225 (stopped) |
| Likelihood weighting (ms) | 0.7 | 1.2 | 1.3 | 1.5 | 1.6 | 3.5 |

Exact gets about 4-5x slower for every 2 services added, and becomes slower
than LW somewhere between N = 10 and 12. Both have the same top-1 accuracy
wherever exact finishes (0.64 vs 0.64 at N = 16).

![scaling](results/scaling.png)

### 4. Where likelihood weighting struggles

N = 12, 2,000 incidents per setting, 1,000 samples. At low noise (fp 0.001,
fn 0.01), the median ESS goes from 72 (0-1 alarms) down to 5-7 (6+ alarms),
and the TV distance to exact goes from 0.002 to 0.196. At default noise it
goes from 0.019 to 0.163, so the number of alarms matters more than the noise
level. Top-1 accuracy only drops by at most 0.04. The reason is that LW
samples from the prior without looking at the alarms, so when there are a lot
of alarms only a few samples match and they end up with almost all the weight.
More detail is in `results/failure_case.txt`.

![failure case](results/failure_case.png)

## Limitations

- We assume exactly one root cause per incident.
- The graphs are small random DAGs, not real service topologies, and the data
  comes from the same model we do inference with.
- The Bayesian methods are given the true noise rates. In real life these
  would have to be estimated, and getting them wrong could hurt.
- Alarms are independent given the failures, which usually isn't true in
  practice.
- Exact inference is brute force on purpose. Variable elimination or junction
  trees would scale further.
- Run times depend on the machine.

## Credits

- All code was written by us for this project, using numpy, matplotlib,
  streamlit and pytest. No outside code, data or pretrained models.
- Bayesian networks, noisy-OR, enumeration and likelihood weighting are from
  Russell and Norvig, *Artificial Intelligence: A Modern Approach*, 4th ed.,
  Chapters 13-14.
- Effective sample size: A. Kong, "A note on importance sampling using
  standardized weights," University of Chicago tech report, 1992.
- Wilson score interval: E. B. Wilson, "Probable inference, the law of
  succession, and statistical inference," *JASA*, 1927.
- We used Claude (Anthropic) as an AI coding assistant.
