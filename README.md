# Project 1 : transport equation

Charly Martin-Avila, M1, Sorbonne

We solve ∂ₜu + a ∂ₓu = 0 with five finite difference schemes and compare their stability and convergence.


## Set up

Install the requirements
```
pip install -r requirements.txt
```


## Run the project

You can run the project in two different ways


### Native Python

Run the project using the classic `python` package to run all the exercises
```
python main.py
```

Addionaly, you can use custom select which particular exercises to run
```
python main.py 3 5
```
> Exercises 3 and 5 only

### Jupyter

The project can be run using jupyter notebook

```
jupyter notebook main.ipynb
```


## Project Structure

Both versions have the same content and use the same code (`src/`).

| File | Role |
|---|---|
| `main.py` | One function per exercise: answers and results |
| `src/params.py` | Parameters and paths |
| `src/problem.py` | Initial condition, exact solution |
| `src/schemes.py` | Scheme coefficients |
| `src/solver.py` | Discretization, time stepping |
| `src/norms.py` | Discrete norms |
| `src/analysis.py` | Matrix Q, stability, convergence |
| `src/utils.py` | Figures |
| `src/console.py` | Console messages |

Figures are saved in `figures/` as PDF and PNG.


## Conventions
Output marks: `[*]` information, `[+]` success or stable scheme, `[-]` unstable or divergent scheme, `[!]` error.


## Results

| Scheme (λa = 0.8) | Stable (2-norm) | Order |
|---|---|---|
| Centered | no | – |
| Upwind (left) | yes | 1 |
| Downwind (right) | no | – |
| Lax-Friedrichs | yes | 1 |
| Lax-Wendroff | yes | 2 |

![Exact and numerical solutions](figures/ex3_solutions.png)
