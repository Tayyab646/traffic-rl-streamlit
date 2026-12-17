# Smart Traffic Signal Control Using Reinforcement Learning

Explainable Q-Learning agent controlling a simulated four-way intersection.
Stack: Python, Gymnasium (custom environment), Pygame (simulation rendering), Streamlit (web dashboard), NumPy, Pandas.

## Run
    pip install -r requirements.txt
    streamlit run app.py

The first launch trains 3 agents (1000 episodes each), keeps the best one and saves it to `models/four_way.npz`.
Delete that file to force a fresh training.

## Command-line training
    python train.py --episodes 1000 --alpha 0.1 --gamma 0.9

Writes `models/four_way.npz`, `data/episodes_train.csv` and `data/evaluation.csv`.

## Files
- `traffic_env.py` - Gymnasium environment (state, actions, reward, fixed-time controller)
- `q_agent.py` - Q-learning agent (epsilon-greedy, Q-table) and decision explanation
- `renderer.py` - Pygame drawing of the intersection
- `train.py` - training (best of 3), evaluation and CSV logging
- `app.py` - Streamlit dashboard (Simulation, Explanation & Training, Comparison & Results)

## Formulation
- Only one approach has green. North, East, South and West take turns clockwise. Yellow lasts 3 seconds with no new departures.
- RL keeps green or initiates the next phase after 4 to 35 seconds. Fixed-time uses 15 seconds.
- State uses four clockwise queues relative to the current approach (0, 1-2, 3-5, 6+) and timing (under 4, 4-11, 12-34, 35 seconds or yellow).
- Vehicles choose left (25%), straight (50%) or right (25%) when queued. Each approach has one shared FIFO lane. All routes use the same service time. Vehicle CSV includes movement and exit direction.
- Arrival probabilities per second are 0.04, 0.075 and 0.11 times an approach weight, halved from the two-green model to account for reduced capacity.
- Reward is 2 per departure minus total queued vehicles divided by 5 minus 3 per switch.
- The original two-green q_table.npz is incompatible. Use four_way.npz.
- Run python -m unittest test_intersection to check signals and routes.
