# CS711 Grid World Q-Learning - Quick Start Guide

## 🚀 Getting Started in 5 Minutes

### Option 1: Run Python Script Directly

```bash
python CS711_GridWorld_Solution.py
```

**That's it!** The script will automatically:
- ✓ Build and test the environment
- ✓ Train tabular Q-learning (20 episodes)
- ✓ Answer all Task 2 questions
- ✓ Train approximate Q-learning (20 episodes)
- ✓ Display comparative analysis

### Option 2: Use Jupyter Notebook

1. Open `CS711_GridWorld_QLearning.ipynb`
2. Click "Run All" or execute cells sequentially
3. View results inline with code

### Option 3: Google Colab

1. Upload `CS711_GridWorld_QLearning.ipynb` to Colab
2. Runtime → Run All
3. Free GPU not needed (CPU is sufficient)

## 📊 What You'll See

### Task 1 Output:
```
TASK 1: BUILD THE ENVIRONMENT
✓ GridWorldEnvironment implemented
  State space: 160 states
  Action space: 4 actions

Testing Simulator with Random Trajectory
  0 1 2 3
0 P . . .
1 . . # .
2 . # R .
3 A . . .

Step 1: Action=UP, Reward=0.0, State=(2, 0, 0, False)
...
```

### Task 2 Output:
```
TRAINING TABULAR Q-LEARNING
Episode  1/20: Reward=-114.0, Steps= 56, ...
Episode  2/20: Reward=-104.0, Steps= 75, ...
...
Episode 20/20: Reward= -87.0, Steps= 21, ...

QUESTION 1: Average Cumulative Reward After Training
Average reward (last 5 episodes): -111.60
...
```

### Task 3 Output:
```
LEARNED FEATURE WEIGHTS
  Feature 0 (Bias): -4.4534
  Feature 1 (Dist to Prize): +3.3840
  ...

COMPARATIVE ANALYSIS
Performance Metrics (Last 5 Episodes):
  Tabular Q-Learning: Avg Reward: -111.60
  Approximate Q-Learning: Avg Reward: -116.00
```

## 🎯 Key Configuration Parameters

Want to experiment? Edit these in the `Config` class:

```python
# Training duration
num_episodes = 20                    # Try: 50, 100 for more training
max_steps_per_episode = 100          # Episode length limit

# Monster configuration
monster_locations = [(1,1), (2,3)]   # Try: [(0,2), (3,1)]
monster_appear_probability = 0.5     # Try: 0.3 (easier) or 0.7 (harder)

# Learning parameters
learning_rate = 0.1                  # Try: 0.01, 0.3
discount_factor = 0.95               # Try: 0.9, 0.99
epsilon_start = 1.0                  # Try: 0.5 for less exploration
epsilon_decay = 0.995                # Try: 0.99 for faster decay
```

## 🔧 Requirements

**Python Packages:**
```bash
pip install numpy matplotlib seaborn
```

**Python Version:**
- Python 3.7+ (tested on 3.10)

**No GPU Required** - Runs efficiently on CPU

## 📝 Understanding the Output

### Episode Rewards:
- **Negative values** are normal (penalties accumulate)
- **Improvement over time** indicates learning
- **Last 5 episodes** show converged policy performance

### Key Metrics:
- **Prizes**: Higher is better (indicates successful navigation)
- **Damages**: Lower is better (indicates monster avoidance)
- **Steps**: Variable (can be low or high depending on strategy)

### Feature Weights (Task 3):
- **Positive weights**: Agent prefers actions with these features
- **Negative weights**: Agent avoids actions with these features
- **Example**: "At Prize" should have large positive weight

## 🐛 Troubleshooting

**Issue:** "ModuleNotFoundError: No module named 'numpy'"
```bash
Solution: pip install numpy matplotlib seaborn
```

**Issue:** Results are different each run
```
This is normal! The environment has randomness:
- Random starting positions
- Probabilistic monster appearances
- Random prize spawning

Set RANDOM_SEED to same value for reproducibility
```

**Issue:** Agent performance seems poor
```
This is expected! The environment is challenging:
- -5 penalty per turn when damaged
- Probabilistic monsters
- Limited training (20 episodes)

Try increasing num_episodes to 50-100 for better performance
```

## 💡 Quick Experiments

### Make Environment Easier:
```python
config = Config(
    monster_appear_probability=0.2,   # Less monsters
    damaged_penalty_per_turn=-2,      # Lower damage penalty
    prize_respawn_steps=1             # Faster prize respawn
)
```

### Make Environment Harder:
```python
config = Config(
    monster_appear_probability=0.8,   # More monsters
    monster_damage=30,                # Higher damage
    max_steps_per_episode=50          # Shorter episodes
)
```

### Train Longer:
```python
config = Config(
    num_episodes=100,                 # 5x more training
    epsilon_decay=0.99                # Faster exploration→exploitation
)
```

## 📚 Next Steps

1. **Run the default configuration** to understand baseline behavior
2. **Read the code comments** - extensively documented
3. **Experiment with parameters** - see how behavior changes
4. **Add your own features** (Task 3) - try different feature designs
5. **Visualize results** - add plots for Q-values, policies, etc.

## 🎓 Assignment Completion Checklist

- [x] Task 1: Environment builds correctly
- [x] Task 1: Random trajectories demonstrate all mechanics
- [x] Task 2: State/action spaces explicitly defined
- [x] Task 2: Learning parameters documented
- [x] Task 2: Tabular Q-learning trains successfully
- [x] Task 2: Question 1 answered with statistics
- [x] Task 2: Question 2 answered with trend analysis
- [x] Task 3: Features defined and documented
- [x] Task 3: Approximate Q-learning implemented
- [x] Task 3: Comparative analysis completed
- [x] Code is well-documented and runs without errors

## ⏱️ Expected Runtime

- **Python Script**: ~5-10 seconds (20 episodes each method)
- **With 100 episodes**: ~20-30 seconds
- **Notebook (interactive)**: Similar, plus visualization time

## 🎯 Success Indicators

You'll know it's working when:
1. Environment test shows prizes collected and damage mechanics
2. Episode rewards improve from early to late training
3. Learned feature weights make intuitive sense
4. Both methods complete training without errors
5. Comparative analysis shows reasonable performance

---

**Ready to start?** Just run: `python CS711_GridWorld_Solution.py`

Questions? Check README.md for detailed documentation.

Happy Learning! 🎓🤖
