# import torch 
# import torch.nn as nn
# import torch.distributed as dist
# import gym
# import numpy as np
# import pandas as pd
# import os
# import csv

# LOG_DIR = "logs"
# os.makedirs(LOG_DIR, exist_ok=True)

# LOSS_LOG_FILE = os.path.join(LOG_DIR, "ppo_loss.csv")

# # Initialize CSV (overwrite once)
# with open(LOSS_LOG_FILE, "w", newline="") as f:
#     writer = csv.writer(f)
#     writer.writerow(["episode", "loss"])



# device = 'cuda' if torch.cuda.is_available() else 'cpu'


# #reward
# #predict(action)
# #current_state - current score

# class FoodEnv(gym.Env):
#     def __init__(self, food_df):
#         super().__init__()
#         self.food_df = food_df.reset_index(drop=True)
#         self.n_foods = len(food_df)

#         self.action_space = gym.spaces.Discrete(self.n_foods)

#         # Observation still normalized
#         self.observation_space = gym.spaces.Box(
#             low=0.0, high=1.0, shape=(8,), dtype=np.float32
#         )

#         self.reset()

#     def reset(self, current_score=70.0):
#         self.health_score = np.clip(current_score, 0, 100)

#         self.calories_today = 0.0
#         self.protein_today = 0.0
#         self.sugar_today = 0.0
#         self.fat_today = 0.0
#         self.junk_count_7d = 0.0
#         self.calories_burned = np.random.rand()
#         self.time_since_last_meal = 1.0

#         return self._get_state()

#     def _get_state(self):
#         return np.array([
#             self.health_score / 100.0,        # ✅ normalized
#             self.calories_today / 3000,
#             self.protein_today / 150,
#             self.sugar_today / 100,
#             self.fat_today / 100,
#             min(self.junk_count_7d, 1.0),
#             self.calories_burned,
#             self.time_since_last_meal / 24
#         ], dtype=np.float32)

#     def step(self, action):
#         food = self.food_df.iloc[action]

#         prev_score = self.health_score

#         # Update nutrition
#         self.calories_today += food["calories"]
#         self.protein_today += food["protein"]
#         self.sugar_today += food["sugar"]
#         self.fat_today += food["fat"]

#         # -----------------------
#         # Score update (−5 to +5)
#         # -----------------------
#         raw_delta = (
#             0.06 * food["health_score"]   # good food reward
#             - 2.5                         # baseline decay
#         )

#         delta = np.clip(raw_delta, -5.0, 5.0)
#         self.health_score = np.clip(self.health_score + delta, 0, 100)

#         # Junk tracking
#         if food["junk_flag"] == 1:
#             self.junk_count_7d += 0.1

#         # -----------------------
#         # Reward (PPO-stable)
#         # -----------------------
#         reward = (
#             0.4 * (delta / 5.0)
#             + 0.3 * (food["health_score"] / 100)
#             + 0.2 * (self.calories_burned / (food["calories"] + 1))
#             - 0.3 * self.junk_count_7d
#         )

#         if self.health_score < 40:
#             reward -= 1.0

#         done = self.health_score <= 0 or self.calories_today > 3500

#         return self._get_state(), reward, done, {}
 

# class model_info:
#     def __init__(self, 
#                  training_steps, 
#                  device,
#                  state
#                  ):
#         self.training_steps = training_steps
#         self.device = device



# class PolicyNet(nn.Module):
#     def __init__(self, state_dim, action_dim):
#         super().__init__()

#         self.shared = nn.Sequential(
#             nn.Linear(state_dim, 128),
#             nn.ReLU(),
#             nn.Linear(128, 128),
#             nn.ReLU()
#         )

#         self.actor = nn.Linear(128, action_dim)
#         self.critic = nn.Linear(128, 1)

#     def forward(self, x):
#         x = self.shared(x)
#         return self.actor(x), self.critic(x)


# import torch.optim as optim
# from torch.distributions import Categorical

# def compute_returns(rewards, gamma):
#     returns = []
#     G = 0
#     for r in reversed(rewards):
#         G = r + gamma * G
#         returns.insert(0, G)
#     return torch.tensor(returns, dtype=torch.float32)

# class PPOAgent:
#     def __init__(self, state_dim, action_dim):
#         self.model = PolicyNet(state_dim, action_dim).to(device)
#         self.optimizer = optim.Adam(self.model.parameters(), lr=3e-4)
#         self.gamma = 0.99
#         self.clip_eps = 0.2

#     def act(self, state):
#         state = torch.tensor(state).float().to(device)
#         logits, value = self.model(state)
#         dist = Categorical(logits=logits)
#         action = dist.sample()
#         return action.item(), dist.log_prob(action), value

#     def update(self, trajectories):
#         states, actions, rewards, log_probs, values = zip(*trajectories)

#         states = torch.tensor(states).float().to(device)
#         actions = torch.tensor(actions).to(device)
#         old_log_probs = torch.stack(log_probs)

#         returns = compute_returns(list(rewards), self.gamma).to(device)
#         advantages = returns - torch.stack(values).squeeze().detach()

#         logits, _ = self.model(states)
#         dist = Categorical(logits=logits)
#         new_log_probs = dist.log_prob(actions)

#         ratio = (new_log_probs - old_log_probs).exp()
#         clipped = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps)

#         loss = -(torch.min(ratio * advantages, clipped * advantages)).mean()

#         self.optimizer.zero_grad()
#         loss.backward()
#         self.optimizer.step()

#         return loss.item()

# food_df = pd.read_csv("/home/kiruthik-kanna-mahalingam/Desktop/Reinforcement/dataset/food_master.csv")
# env = FoodEnv(food_df)
# agent = PPOAgent(state_dim=8, action_dim=len(food_df))

# for episode in range(500):
#     current_score = np.random.uniform(40, 90)
#     state = env.reset(current_score=current_score)
#     state = env.reset(current_score=current_score)
#     traj = []
#     total_reward = 0.0

#     for step in range(50):
#         action, log_prob, value = agent.act(state)
#         next_state, reward, done, _ = env.step(action)

#         traj.append((state, action, reward, log_prob, value))
#         total_reward += reward
#         state = next_state

#         if done:
#             break

#     loss = agent.update(traj)
#     with open(LOSS_LOG_FILE, "a", newline="") as f:
#         writer = csv.writer(f)
#         writer.writerow([episode, loss])

#     if episode % 10 == 0:
#         print(
#             f"Episode {episode:03d} | "
#             f"Final score: {state[0]*100:.2f} | "
#             f"Reward: {total_reward:.2f} | "
#             f"Loss: {loss:.4f}"
#         )
#     if episode % 10 == 0:
#         print(
#             f"Episode {episode:03d} | "
#             f"Final score: {state[0]*100:.2f} | "
#             f"Loss: {loss:.4f}"
#         )

#     if episode % 10 == 0:
#         print(f"Episode {episode} | Final score: {state[0]:.3f}")


"""
PPO Food Recommendation System - Training
Production-grade implementation in a single file

Usage:
    python training.py

Features:
- Advanced PPO with GAE
- TensorBoard logging
- Model checkpointing
- Early stopping
- Evaluation episodes
"""

import os
import logging
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, field
from typing import Tuple, Dict, List, Optional
import json
import gym

# ============================================================================
# CONFIGURATION
# ============================================================================

@dataclass
class Config:
    """Master configuration for the system"""
    
    # Environment settings
    max_calories_daily: float = 3000.0
    max_protein_daily: float = 150.0
    max_sugar_daily: float = 100.0
    max_fat_daily: float = 100.0
    max_steps_per_episode: int = 50
    
    # Reward weights
    delta_weight: float = 0.4
    health_score_weight: float = 0.3
    calorie_efficiency_weight: float = 0.2
    junk_penalty_weight: float = 0.3
    low_health_penalty: float = 1.0
    low_health_threshold: float = 40.0
    
    # PPO hyperparameters
    gamma: float = 0.99
    lambda_gae: float = 0.95
    clip_epsilon: float = 0.2
    value_loss_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    learning_rate: float = 3e-4
    n_epochs: int = 4
    batch_size: int = 64
    normalize_advantages: bool = True
    
    # Network architecture
    hidden_dim: int = 128
    n_layers: int = 2
    
    # Training settings
    n_episodes: int = 100
    eval_frequency: int = 50
    save_frequency: int = 100
    log_frequency: int = 10
    patience: int = 100
    min_delta: float = 0.01
    seed: int = 42
    
    # Paths
    data_path: str = "/home/kiruthik-kanna-mahalingam/Desktop/Reinforcement/dataset/food_master.csv"
    log_dir: str = "logs"
    checkpoint_dir: str = "checkpoints"
    tensorboard_dir: str = "runs"
    
    # Device
    device: str = field(default_factory=lambda: 'cuda' if torch.cuda.is_available() else 'cpu')
    
    # Initial health range
    initial_health_min: float = 40.0
    initial_health_max: float = 90.0


# ============================================================================
# ENVIRONMENT
# ============================================================================

class FoodRecommendationEnv(gym.Env):
    """Gym environment for food recommendation"""
    
    def __init__(self, food_df: pd.DataFrame, config: Config):
        super().__init__()
        self.config = config
        self.food_df = self._validate_data(food_df)
        self.n_foods = len(self.food_df)
        
        self.action_space = gym.spaces.Discrete(self.n_foods)
        self.observation_space = gym.spaces.Box(
            low=0.0, high=1.0, shape=(8,), dtype=np.float32
        )
        
        self.current_step = 0
        self.episode_history = []
        self._init_state_variables()
    
    def _validate_data(self, food_df: pd.DataFrame) -> pd.DataFrame:
        """Validate and prepare food data"""
        required_columns = ['calories', 'protein', 'sugar', 'fat', 'health_score', 'junk_flag']
        missing_cols = set(required_columns) - set(food_df.columns)
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        food_df = food_df[required_columns].fillna(0)
        return food_df.reset_index(drop=True)
    
    def _init_state_variables(self):
        """Initialize state variables"""
        self.health_score = 70.0
        self.calories_today = 0.0
        self.protein_today = 0.0
        self.sugar_today = 0.0
        self.fat_today = 0.0
        self.junk_count_7d = 0.0
        self.calories_burned = 0.5
        self.time_since_last_meal = 4.0
    
    def reset(self, current_score: Optional[float] = None) -> np.ndarray:
        """Reset environment"""
        self.current_step = 0
        self.episode_history = []
        
        if current_score is not None:
            self.health_score = np.clip(current_score, 0, 100)
        else:
            self.health_score = 70.0
        
        self.calories_today = 0.0
        self.protein_today = 0.0
        self.sugar_today = 0.0
        self.fat_today = 0.0
        self.junk_count_7d = 0.0
        self.calories_burned = np.random.uniform(0.3, 0.7)
        self.time_since_last_meal = np.random.uniform(0.5, 8.0)
        
        return self._get_observation()
    
    def _get_observation(self) -> np.ndarray:
        """Get current observation"""
        return np.array([
            self.health_score / 100.0,
            np.clip(self.calories_today / self.config.max_calories_daily, 0, 1),
            np.clip(self.protein_today / self.config.max_protein_daily, 0, 1),
            np.clip(self.sugar_today / self.config.max_sugar_daily, 0, 1),
            np.clip(self.fat_today / self.config.max_fat_daily, 0, 1),
            np.clip(self.junk_count_7d, 0, 1),
            self.calories_burned,
            np.clip(self.time_since_last_meal / 24.0, 0, 1)
        ], dtype=np.float32)
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        """Execute one step"""
        if action < 0 or action >= self.n_foods:
            raise ValueError(f"Invalid action {action}")
        
        self.current_step += 1
        food = self.food_df.iloc[action]
        prev_health = self.health_score
        
        # Update nutrition
        self.calories_today += food["calories"]
        self.protein_today += food["protein"]
        self.sugar_today += food["sugar"]
        self.fat_today += food["fat"]
        
        # Calculate health change
        raw_delta = 0.06 * food["health_score"] - 2.5
        delta = np.clip(raw_delta, -5.0, 5.0)
        self.health_score = np.clip(self.health_score + delta, 0, 100)
        
        # Update junk counter
        if food["junk_flag"] == 1:
            self.junk_count_7d = min(self.junk_count_7d + 0.1, 1.0)
        
        # Calculate reward
        reward = self._calculate_reward(food, delta)
        
        # Check termination
        done = (
            self.health_score <= 0 or 
            self.calories_today > self.config.max_calories_daily * 1.2 or
            self.current_step >= self.config.max_steps_per_episode
        )
        
        self.time_since_last_meal = 0.0
        
        info = {
            'health_delta': delta,
            'prev_health': prev_health,
            'current_health': self.health_score,
            'step': self.current_step
        }
        
        return self._get_observation(), reward, done, info
    
    def _calculate_reward(self, food: pd.Series, health_delta: float) -> float:
        """Calculate reward"""
        cfg = self.config
        
        delta_reward = cfg.delta_weight * (health_delta / 5.0)
        health_reward = cfg.health_score_weight * (food["health_score"] / 100.0)
        calorie_efficiency = cfg.calorie_efficiency_weight * (
            self.calories_burned / (food["calories"] + 1.0)
        )
        junk_penalty = cfg.junk_penalty_weight * self.junk_count_7d
        
        reward = delta_reward + health_reward + calorie_efficiency - junk_penalty
        
        if self.health_score < cfg.low_health_threshold:
            reward -= cfg.low_health_penalty
        if self.health_score > 80:
            reward += 0.2
        
        return reward


# ============================================================================
# PPO AGENT
# ============================================================================

class ActorCriticNetwork(nn.Module):
    """Actor-Critic network for PPO"""
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256, n_layers: int = 2):
        super().__init__()
        
        # Shared feature extractor
        layers = []
        in_dim = state_dim
        for _ in range(n_layers):
            layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1)
            ])
            in_dim = hidden_dim
        
        self.shared = nn.Sequential(*layers)
        
        # Policy head
        self.actor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, action_dim)
        )
        
        # Value head
        self.critic = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights with orthogonal initialization"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.constant_(m.bias, 0.0)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        features = self.shared(x)
        return self.actor(features), self.critic(features)
    
    def get_action_and_value(self, x: torch.Tensor, action: torch.Tensor = None):
        logits, value = self(x)
        dist = Categorical(logits=logits)
        
        if action is None:
            action = dist.sample()
        
        return action, dist.log_prob(action), dist.entropy(), value.squeeze(-1)


class ReplayBuffer:
    """Simple replay buffer"""
    
    def __init__(self):
        self.states = []
        self.actions = []
        self.rewards = []
        self.log_probs = []
        self.values = []
        self.dones = []
    
    def add(self, state, action, reward, log_prob, value, done):
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.log_probs.append(log_prob)
        self.values.append(value)
        self.dones.append(done)
    
    def get(self):
        return (
            np.array(self.states),
            np.array(self.actions),
            np.array(self.rewards),
            np.array(self.log_probs),
            np.array(self.values),
            np.array(self.dones)
        )
    
    def clear(self):
        self.__init__()
    
    def __len__(self):
        return len(self.states)


class PPOAgent:
    """PPO Agent with GAE"""
    
    def __init__(self, state_dim: int, action_dim: int, config: Config):
        self.config = config
        self.device = config.device
        
        self.network = ActorCriticNetwork(
            state_dim, action_dim, config.hidden_dim, config.n_layers
        ).to(self.device)
        
        self.optimizer = optim.Adam(self.network.parameters(), lr=config.learning_rate, eps=1e-5)
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=1000, eta_min=1e-5
        )
        
        self.buffer = ReplayBuffer()
        self.training_metrics = {
            'policy_loss': [], 'value_loss': [], 'entropy': [],
            'approx_kl': [], 'clip_fraction': []
        }
    
    @torch.no_grad()
    def select_action(self, state: np.ndarray, deterministic: bool = False):
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        logits, value = self.network(state_tensor)
        dist = Categorical(logits=logits)
        
        action = torch.argmax(logits, dim=-1) if deterministic else dist.sample()
        log_prob = dist.log_prob(action)
        
        return action.item(), log_prob.item(), value.item()
    
    def compute_gae(self, rewards, values, dones, next_value=0.0):
        """Compute Generalized Advantage Estimation"""
        advantages = np.zeros_like(rewards)
        last_gae = 0
        values = np.append(values, next_value)
        
        for t in reversed(range(len(rewards))):
            next_non_terminal = 1.0 - dones[t]
            next_value = values[t + 1]
            delta = rewards[t] + self.config.gamma * next_value * next_non_terminal - values[t]
            last_gae = delta + self.config.gamma * self.config.lambda_gae * next_non_terminal * last_gae
            advantages[t] = last_gae
        
        returns = advantages + values[:-1]
        return advantages, returns
    
    def update(self) -> Dict[str, float]:
        """Update policy using PPO"""
        if len(self.buffer) == 0:
            return {}
        
        states, actions, rewards, old_log_probs, values, dones = self.buffer.get()
        advantages, returns = self.compute_gae(rewards, values, dones)
        
        # Convert to tensors
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        old_log_probs = torch.FloatTensor(old_log_probs).to(self.device)
        advantages = torch.FloatTensor(advantages).to(self.device)
        returns = torch.FloatTensor(returns).to(self.device)
        old_values = torch.FloatTensor(values).to(self.device)
        
        if self.config.normalize_advantages:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        metrics_epoch = []
        
        for epoch in range(self.config.n_epochs):
            batch_size = len(states)
            indices = np.arange(batch_size)
            np.random.shuffle(indices)
            
            for start in range(0, batch_size, self.config.batch_size):
                end = start + self.config.batch_size
                batch_indices = indices[start:end]
                
                batch_states = states[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_returns = returns[batch_indices]
                batch_old_values = old_values[batch_indices]
                
                _, new_log_probs, entropy, new_values = self.network.get_action_and_value(
                    batch_states, batch_actions
                )
                
                # Policy loss
                ratio = (new_log_probs - batch_old_log_probs).exp()
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1.0 - self.config.clip_epsilon, 
                                   1.0 + self.config.clip_epsilon) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                
                # Value loss (clipped)
                value_pred_clipped = batch_old_values + torch.clamp(
                    new_values - batch_old_values, -self.config.clip_epsilon, self.config.clip_epsilon
                )
                value_loss_unclipped = (new_values - batch_returns).pow(2)
                value_loss_clipped = (value_pred_clipped - batch_returns).pow(2)
                value_loss = 0.5 * torch.max(value_loss_unclipped, value_loss_clipped).mean()
                
                # Total loss
                entropy_loss = -entropy.mean()
                loss = (policy_loss + self.config.value_loss_coef * value_loss + 
                       self.config.entropy_coef * entropy_loss)
                
                # Optimization
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), self.config.max_grad_norm)
                self.optimizer.step()
                
                # Metrics
                with torch.no_grad():
                    approx_kl = (batch_old_log_probs - new_log_probs).mean().item()
                    clip_fraction = ((ratio - 1.0).abs() > self.config.clip_epsilon).float().mean().item()
                
                metrics_epoch.append({
                    'policy_loss': policy_loss.item(),
                    'value_loss': value_loss.item(),
                    'entropy': -entropy_loss.item(),
                    'approx_kl': approx_kl,
                    'clip_fraction': clip_fraction
                })
        
        self.scheduler.step()
        
        avg_metrics = {key: np.mean([m[key] for m in metrics_epoch]) 
                      for key in metrics_epoch[0].keys()}
        
        for key, value in avg_metrics.items():
            self.training_metrics[key].append(value)
        
        self.buffer.clear()
        return avg_metrics
    
    def save(self, filepath: str):
        """Save model checkpoint"""
        torch.save({
            'network_state_dict': self.network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'training_metrics': self.training_metrics
        }, filepath)
    
    def load(self, filepath: str):
        """Load model checkpoint"""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.network.load_state_dict(checkpoint['network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.training_metrics = checkpoint['training_metrics']


# ============================================================================
# TRAINER
# ============================================================================

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.FileHandler('training.log'), logging.StreamHandler()]
)
logger = logging.getLogger(__name__)


class PPOTrainer:
    """Production-grade trainer for PPO"""
    
    def __init__(self, config: Config):
        self.config = config
        self._set_seeds()
        self._create_directories()
        
        self.writer = SummaryWriter(
            log_dir=os.path.join(config.tensorboard_dir, datetime.now().strftime("%Y%m%d-%H%M%S"))
        )
        
        self.food_df = pd.read_csv(config.data_path)
        logger.info(f"Loaded {len(self.food_df)} food items")
        
        self.env = FoodRecommendationEnv(self.food_df, config)
        self.agent = PPOAgent(state_dim=8, action_dim=len(self.food_df), config=config)
        
        self.episode_rewards = []
        self.eval_rewards = []
        self.best_eval_reward = -float('inf')
        self.episodes_without_improvement = 0
        
        self._save_config()
        logger.info("Trainer initialized successfully")
    
    def _set_seeds(self):
        np.random.seed(self.config.seed)
        torch.manual_seed(self.config.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.config.seed)
    
    def _create_directories(self):
        for d in [self.config.log_dir, self.config.checkpoint_dir, self.config.tensorboard_dir]:
            Path(d).mkdir(parents=True, exist_ok=True)
    
    def _save_config(self):
        config_dict = {
            'gamma': self.config.gamma, 'clip_epsilon': self.config.clip_epsilon,
            'learning_rate': self.config.learning_rate, 'n_episodes': self.config.n_episodes,
            'seed': self.config.seed, 'device': self.config.device
        }
        with open(os.path.join(self.config.log_dir, "config.json"), 'w') as f:
            json.dump(config_dict, f, indent=2)
    
    def run_episode(self, is_eval: bool = False) -> Dict:
        """Run a single episode"""
        initial_health = 70.0 if is_eval else np.random.uniform(
            self.config.initial_health_min, self.config.initial_health_max
        )
        
        state = self.env.reset(current_score=initial_health)
        episode_reward = 0.0
        episode_length = 0
        
        for step in range(self.config.max_steps_per_episode):
            action, log_prob, value = self.agent.select_action(state, deterministic=is_eval)
            next_state, reward, done, info = self.env.step(action)
            
            if not is_eval:
                self.agent.buffer.add(state, action, reward, log_prob, value, done)
            
            episode_reward += reward
            episode_length += 1
            state = next_state
            
            if done:
                break
        
        return {
            'total_reward': episode_reward,
            'episode_length': episode_length,
            'final_health': self.env.health_score
        }
    
    def evaluate(self, n_episodes: int = 10) -> Dict:
        """Evaluate current policy"""
        logger.info(f"Running evaluation for {n_episodes} episodes...")
        eval_rewards = []
        eval_final_health = []
        
        for _ in range(n_episodes):
            summary = self.run_episode(is_eval=True)
            eval_rewards.append(summary['total_reward'])
            eval_final_health.append(summary['final_health'])
        
        eval_stats = {
            'mean_reward': np.mean(eval_rewards),
            'std_reward': np.std(eval_rewards),
            'mean_final_health': np.mean(eval_final_health)
        }
        
        logger.info(
            f"Evaluation: Reward={eval_stats['mean_reward']:.2f} ± {eval_stats['std_reward']:.2f}, "
            f"Health={eval_stats['mean_final_health']:.2f}"
        )
        return eval_stats
    
    def train(self):
        """Main training loop"""
        logger.info("=" * 80)
        logger.info("Starting training...")
        logger.info("=" * 80)
        
        for episode in range(self.config.n_episodes):
            summary = self.run_episode(is_eval=False)
            
            if len(self.agent.buffer) > 0:
                metrics = self.agent.update()
            else:
                metrics = {}
            
            self.episode_rewards.append(summary['total_reward'])
            
            # Logging
            if episode % self.config.log_frequency == 0:
                log_msg = (f"Episode {episode:04d} | Reward: {summary['total_reward']:7.2f} | "
                          f"Health: {summary['final_health']:5.1f} | Steps: {summary['episode_length']:3d}")
                if metrics:
                    log_msg += f" | Policy Loss: {metrics['policy_loss']:.4f}"
                logger.info(log_msg)
                
                self.writer.add_scalar('Train/EpisodeReward', summary['total_reward'], episode)
                self.writer.add_scalar('Train/FinalHealth', summary['final_health'], episode)
                if metrics:
                    for key, value in metrics.items():
                        self.writer.add_scalar(f'Metrics/{key}', value, episode)
            
            # Evaluation
            if episode % self.config.eval_frequency == 0 and episode > 0:
                eval_stats = self.evaluate()
                self.eval_rewards.append(eval_stats['mean_reward'])
                
                self.writer.add_scalar('Eval/MeanReward', eval_stats['mean_reward'], episode)
                
                if eval_stats['mean_reward'] > self.best_eval_reward + self.config.min_delta:
                    self.best_eval_reward = eval_stats['mean_reward']
                    self.episodes_without_improvement = 0
                    
                    best_path = os.path.join(self.config.checkpoint_dir, "best_model.pt")
                    self.agent.save(best_path)
                    logger.info(f"✓ New best model saved (episode {episode})")
                else:
                    self.episodes_without_improvement += self.config.eval_frequency
                
                if self.episodes_without_improvement >= self.config.patience:
                    logger.info(f"Early stopping after {episode} episodes")
                    break
            
            # Regular checkpoint
            if episode % self.config.save_frequency == 0 and episode > 0:
                checkpoint_path = os.path.join(
                    self.config.checkpoint_dir, f"checkpoint_episode_{episode}.pt"
                )
                self.agent.save(checkpoint_path)
        
        final_eval = self.evaluate(n_episodes=50)
        self.writer.close()
        
        logger.info("=" * 80)
        logger.info("Training completed!")
        logger.info(f"Best evaluation reward: {self.best_eval_reward:.2f}")
        logger.info(f"Final evaluation: {final_eval['mean_reward']:.2f} ± {final_eval['std_reward']:.2f}")
        logger.info("=" * 80)


# ============================================================================
# MAIN
# ============================================================================

def main():
    """Main entry point"""
    config = Config()
    trainer = PPOTrainer(config)
    trainer.train()


if __name__ == "__main__":
    main()