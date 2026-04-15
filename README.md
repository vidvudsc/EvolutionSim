# EvolutionSim

A real-time predator-prey evolutionary simulation built in C using [raylib](https://www.raylib.com/).

Agents evolve neural networks through natural selection — predators hunt, prey evade, and both adapt over generations purely from survival pressure.

![Simulation overview](screenshot/main.png)

## How it works

- **Prey** (green) and **Predators** (red) navigate a 2D world using raycasts as sensory input
- Each agent's brain is a multi-layer feedforward neural network (1–3 hidden layers)
- Brains are inherited on reproduction with random weight mutations; there's a 2% chance per mutation to grow an additional hidden layer
- No hand-crafted behaviors — all movement emerges from the evolved networks

### Sensory model
| Entity | Rays | FOV | Range |
|--------|------|-----|-------|
| Prey | 12 | 250° | 200 units |
| Predator | 8 | 90° | 500 units |

Each ray returns two values: normalized distance to nearest prey, normalized distance to nearest predator. Energy level is also an input.

### Neural network outputs
- Steer (turn rate)
- Accelerate

### Survival mechanics
- Prey freeze at zero energy but only die when eaten by a predator
- Prey split (reproduce) after surviving long enough — brain is inherited with mutation
- Predators have a 0.5s digestion cooldown between energy gains
- New prey and predators auto-spawn every 10 seconds to maintain population

## Ray visualization

Click any agent to inspect its sensory rays and brain state in real time.

- **White rays** — no detection
- **Green rays / dots** — prey detected
- **Red rays / dots** — predator detected

A scrollable brain panel shows all input values, weights, and outputs.

![Ray visualization and brain panel](screenshot/ray.png)

## CSV logging

Each run saves a timestamped CSV to `logs/run_YYYY-MM-DD_HH-MM-SS.csv` next to the executable, with columns:

```
time_s, prey, pred, avg_spd_prey, avg_spd_pred, avg_rad_prey, avg_rad_pred, avg_met_prey, avg_met_pred
```

An `analysis.py` script is included for plotting logged runs.

## Building

Requires raylib installed (e.g. via Homebrew on macOS).

```bash
# macOS
clang -O2 -I/opt/homebrew/include -L/opt/homebrew/lib \
  -o sim main.c -lraylib \
  -framework OpenGL -framework Cocoa -framework IOKit -framework CoreVideo
./sim
```

## Controls

| Key / Action | Effect |
|---|---|
| Click agent | Select and inspect rays + brain |
| Click empty space | Deselect |
| Scroll / drag | Pan and zoom camera |
| Space | Pause / unpause |
