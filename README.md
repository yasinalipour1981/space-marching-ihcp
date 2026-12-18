# A space marching method for nonlinear diffusion problem with phase transitions

This repository contains the code of the paper

> Y. Alipour, R. Pourgholi and S. H. Tabasi, *A space marching method for nonlinear diffusion problem with phase transitions*, Computational Methods for Differential Equations (accepted 2026).

The paper computes the surface temperature of a steel slab from two temperature records taken inside it, when the material passes through phase transitions and its heat capacity depends on the temperature history of each point. The heat equation is solved in the space direction, from the sensor towards the surface (sideways method), and the result is compared with the iterative Tikhonov regularization (ITR) of J. P. Ngendahayo, M. Froduald, J. Thim and F. Berntsson, Research in Mathematics 13(1) (2026), 2670816.

## Contents

| path | content |
|---|---|
| `code/ihcp/model.py` | material model: phase state machine, latent energy spread by a cubic B-spline, $H^1$ norm |
| `code/ihcp/berntsson.py` | data generator of the test problem and the original material tables |
| `code/ihcp/forward.py` | Crank-Nicolson solvers of the direct problem |
| `code/ihcp/spectral.py` | low-pass smoother of order $k$ and the smoothed time derivative $D_\rho$ |
| `code/ihcp/sideways.py` | the sideways method (Algorithm 1) and the choice of the cut-off period by the quasi-optimality rule (Algorithm 2) |
| `code/ihcp/tikhonov.py` | the ITR method used for the comparison |
| `code/ihcp/plotstyle.py` | plot settings |
| `code/*.py` | scripts that produce the tables, figures and numbers of the paper (see below) |
| `data/published/` | values read from Figures 8, 9 and 12 of Ngendahayo et al. (2026); they are used only to draw the comparison in Figures 5 and 6 |

`code/ihcp/berntsson.py` is a Python port of the MATLAB program written by F. Berntsson (Linköping University) that generated the test data of Ngendahayo et al. (2026). We are grateful to him for providing it.

## Requirements

The computations of the paper were done with Python 3.12, NumPy 2.5, SciPy 1.18 and Matplotlib 3.11 under Linux.

```bash
pip install -r requirements.txt
```

## Running

All scripts are started from the folder `code`. Results are written to `results/` and figures to `figures/` (both are created when needed).

First generate the records of the two examples:

```bash
cd code
python make_data.py
```

Then run the experiments. Each script lists its modes at the top of the file.

| command | produces |
|---|---|
| `python sideways_experiments.py final` | Table II, the sideways part of Table III, data of Figures 7 to 12 and 14 |
| `python itr_experiments.py final` | the ITR part of Table III, data of Figures 5, 6 and 12 |
| `python itr_experiments.py fixed` | ITR with the fixed parameter of Ngendahayo et al. (first row of Table III) |
| `python itr_experiments.py qo` | ITR with the quasi-optimality rule (Table III) |
| `python sideways_experiments.py noise` and `python itr_experiments.py paired` | Table V and Figure 13 |
| `python sideways_experiments.py qo64` | statistics of the quasi-optimality rule over 64 noise realizations (Section 5.5) |
| `python sideways_experiments.py robust` | Table VI and the data of Figure 15 |
| `python sideways_experiments.py refine` and `python refinement.py` | Table VII and the numbers of Section 5.8 |
| `python sideways_experiments.py flux` | sensitivity of the flux variable (Section 3.3) |
| `python timing.py sweep`, `itr`, `itr5`, `itrscale` and `python sweep_time.py auto` | Table IV and the growth of the computing times |
| `python transversality.py` | transversality constants of all computed records (Remark 4.9) |
| `python theory_checks.py` | constants and checks quoted in Sections 2 to 5 |

Finally draw the figures and print the tables:

```bash
python fig_problem.py      # Figures 1 to 4
python fig_results.py      # Figures 5 to 15
python print_tables.py     # numbers of Tables II to VII and of the text
python make_appendix.py    # Tables VIII to X (Appendix A)
```

The number of parallel processes is set by the environment variables `IHCP_NCORES` (default 8) and `IHCP_ITR_WORKERS` (default 4), and the number of threads of the linear algebra by `OPENBLAS_NUM_THREADS`. The times of Table IV were measured with one thread for the sideways method and with one and six threads for the ITR method, on an otherwise idle machine.

One sweep of the sideways method takes about two seconds and the complete procedure, including the choice of the cut-off period, about one minute. One outer step of the ITR method takes about one minute. The statistical runs (`noise`, `qo64`, `paired`) repeat these computations many times and take correspondingly longer.

The noise is drawn with `numpy.random.default_rng(seed)`; the seeds are those stated in the paper (2026 for the main experiment, 1 to 10 for the statistics).

## License

MIT, see [LICENSE](LICENSE).
