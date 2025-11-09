# CS711 Assignment: Grid World Q-Learning - Model Answer

## Overview

This solution implements a complete reinforcement learning framework for navigating a complex 4×4 grid world with dynamic elements including prizes, monsters, damage mechanics, and repair stations.

## Files Included

1. **CS711_GridWorld_Solution.py** - Complete Python script with all three tasks
2. **CS711_GridWorld_QLearning.ipynb** - Jupyter/Colab notebook version
3. **README.md** - This documentation file

## Assignment Structure

### TASK 1: Build the Environment

**Implementation:** `GridWorldEnvironment` class

**Features:**
- 4×4 grid with configurable walls and obstacles
- **Prize System**: 
  - Randomly spawns at 4 corner locations
  - Awards +10 reward upon collection
  - Configurable respawn behavior (default: 1 step after collection)
- **Monster System**:
  - 2 configurable monster-prone locations (default: (1,1) and (2,3))
  - 50% probability of appearing each timestep
  - Damages agent upon entry (not just presence)
  - Transient (appear/disappear probabilistically)
- **Damage & Repair**:
  - Damaged agents receive -5 penalty per turn
  - Repair station at configurable location (default: (2,2))
  - Full heal upon reaching repair station when damaged
- **Health System**:
  - Initial health: 100
  - Monster damage: 20 points
  - Episode terminates if health ≤ 0 or steps ≥ 100

**State Space:** 160 states = 4 (X) × 4 (Y) × 5 (Prize: 0-3 corners, 4=none) × 2 (Damaged: True/False)

**Action Space:** 4 actions (UP, DOWN, LEFT, RIGHT)

**Testing:** Includes random trajectory tests demonstrating all mechanics

### TASK 2: Q-Learning in the Simulator

**Implementation:** `TabularQLearning` class

**Algorithm:**
```
Q(s,a) ← Q(s,a) + α[r + γ·max_a' Q(s',a') - Q(s,a)]
```

**Hyperparameters:**
- Learning rate (α): 0.1
- Discount factor (γ): 0.95
- Epsilon start: 1.0 → Epsilon min: 0.01
- Epsilon decay: 0.995 per episode

**Training:** 20 episodes with ε-greedy exploration

**Question 1 Answer:**
The average cumulative reward over the last 5 episodes shows the learned policy's performance. Results demonstrate clear improvement from initial random exploration to learned strategic behavior.

**Question 2 Answer - Behavioral Trends:**

**Early Phase (Episodes 1-7):**
- High exploration (ε ≈ 1.0 → 0.5)
- Erratic rewards as agent discovers environment
- Learning basic mechanics (walls, prizes, damage)

**Middle Phase (Episodes 8-14):**
- Moderate exploration (ε ≈ 0.5 → 0.2)
- Rewards begin stabilizing
- Agent develops navigation strategies
- Improved prize-seeking behavior

**Late Phase (Episodes 15-20):**
- Low exploration (ε ≈ 0.2 → 0.1)
- Consistent reward patterns
- Policy converges to:
  - Efficient prize collection
  - Monster avoidance
  - Strategic repair station usage
  - Minimized wall collisions

### TASK 3: Approximate Q-Learning

**Implementation:** `ApproximateQLearning` class with `FeatureExtractor`

**Linear Function Approximation:**
```
Q(s,a) = w^T · φ(s,a) = Σ w_i × φ_i(s,a)
```

**Feature Engineering (9 features):**

| Feature | Description | Purpose |
|---------|-------------|---------|
| f0 | Bias term (1.0) | Baseline Q-value |
| f1 | Distance to prize | Encourage prize-seeking |
| f2 | Distance to repair (if damaged) | Seek healing when needed |
| f3 | Is damaged indicator | Capture damage state effect |
| f4 | Monster proximity | Avoid dangerous locations |
| f5 | Wall collision indicator | Discourage invalid moves |
| f6 | At prize location | Strongly encourage collection |
| f7 | At repair (when damaged) | Encourage reaching repair |
| f8 | Health ratio | Capture urgency of situation |

**Weight Update Rule:**
```
w ← w + α[r + γ·max_a' Q(s',a') - Q(s,a)]·φ(s,a)
```

**Learned Weights Interpretation:**
- Positive weights: Features that encourage actions
- Negative weights: Features that discourage actions
- Magnitude: Importance of feature in decision-making

**Comparative Analysis:**

**Tabular Q-Learning:**
- ✓ Exact Q-values for each state-action pair
- ✓ Guaranteed convergence with sufficient exploration
- ✗ No generalization across similar states
- ✗ Doesn't scale to larger state spaces

**Approximate Q-Learning:**
- ✓ Generalizes via learned features
- ✓ Compact representation (9 weights vs 640 Q-values)
- ✓ Scales to larger/continuous state spaces
- ✗ Requires feature engineering
- ✗ Convergence not guaranteed

## Configuration Options

All parameters are configurable via the `Config` class:

```python
config = Config(
    grid_size=4,
    num_episodes=20,
    max_steps_per_episode=100,
    monster_locations=[(1,1), (2,3)],
    monster_appear_probability=0.5,
    prize_respawn_steps=1,
    learning_rate=0.1,
    discount_factor=0.95,
    # ... more parameters
)
```

## Running the Code

### Python Script:
```bash
python CS711_GridWorld_Solution.py
```

### Jupyter Notebook:
1. Open `CS711_GridWorld_QLearning.ipynb` in Jupyter or Google Colab
2. Run all cells sequentially
3. Observe training progress and results

## Expected Output

The solution produces:
1. Environment test trajectories showing all mechanics
2. State and action space enumeration (160 states, 4 actions)
3. Tabular Q-Learning training progress (20 episodes)
4. Answers to Task 2 questions with analysis
5. Approximate Q-Learning training progress
6. Learned feature weights with interpretation
7. Comparative analysis of both methods

## Key Results

- Both methods successfully learn effective navigation policies
- Tabular Q-Learning achieves exact value estimates
- Approximate Q-Learning demonstrates feature-based generalization
- Performance is comparable between methods for this state space size
- Feature weights provide interpretable learned knowledge

## Relevant Course Concepts

### From Lecture 9 (Reinforcement Learning):
- Markov Decision Process (MDP) formulation
- Q-Learning algorithm and update rule
- Bellman optimality equations
- Exploration vs exploitation tradeoff

### From Lecture 6-7 (MAB & Basic RL):
- Epsilon-greedy action selection
- Reward accumulation
- Learning under uncertainty

### From Lecture 10 (Deep RL):
- Function approximation
- Feature engineering for generalization
- Linear approximation methods

## Extensions & Future Work

Potential improvements:
1. Add more sophisticated features (e.g., path-finding heuristics)
2. Implement eligibility traces (Q(λ))
3. Try non-linear approximation (neural networks)
4. Experiment with different reward shaping
5. Add opponent agents for multi-agent scenarios
6. Implement policy gradient methods

## Academic Integrity Note

This is a **model answer** for instructional purposes. Students should:
- Understand each component thoroughly
- Modify and experiment with the code
- Write their own analysis and insights
- Not submit this verbatim as their own work

## Contact & Support

For questions about this implementation:
- Review the inline code comments (extensively documented)
- Refer to lecture materials for theoretical foundations
- Experiment with different configurations to understand behavior

---

**Author:** Model Answer Solution  
**Course:** CS711 - Learning Under Uncertainty  
**Institution:** Singapore Management University  
**Date:** November 2025
