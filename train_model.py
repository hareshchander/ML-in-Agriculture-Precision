import os
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from rl_environment import FarmingEnv

def train():
    print("Initializing environment...")
    env = FarmingEnv()
    
    # Check if environment is valid
    check_env(env, warn=True)
    
    print("Building PPO model...")
    # Initialize RL model
    model = PPO("MlpPolicy", env, verbose=1, learning_rate=0.001, n_steps=1024, batch_size=64)
    
    print("Training model (this may take a moment)...")
    # Train the agent
    model.learn(total_timesteps=20000)
    
    # Save the agent
    model_path = "ppo_farming_agent"
    model.save(model_path)
    print(f"Model saved successfully to {model_path}.zip")

if __name__ == "__main__":
    train()
