import gymnasium as gym
from gymnasium import spaces
import numpy as np

class FarmingEnv(gym.Env):
    """
    Custom Environment that follows gym interface for Precision Farming.
    """
    metadata = {'render.modes': ['console']}

    def __init__(self):
        super(FarmingEnv, self).__init__()
        
        # Actions: 0: Irrigate now, 1: Delay irrigation, 2: Apply fertilizer, 3: Reduce water usage, 4: No action
        self.action_space = spaces.Discrete(5)
        
        # State: 
        # [Soil Moisture (0-100), Temperature (0-50), Humidity (0-100), 
        #  Nutrient Level (0-100), Rain Forecast (0-1), Water Availability (0-100), 
        #  Crop Health (0-100)]
        low = np.array([0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
        high = np.array([100, 50, 100, 100, 1, 100, 100], dtype=np.float32)
        
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)
        
        # Initialize state
        self.state = None
        self.current_step = 0
        self.max_steps = 100

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        # Random initial state within realistic bounds
        self.state = np.array([
            self.np_random.uniform(20, 80),   # Moisture
            self.np_random.uniform(15, 35),   # Temp
            self.np_random.uniform(30, 70),   # Humidity
            self.np_random.uniform(30, 80),   # Nutrients
            self.np_random.uniform(0, 1),     # Rain forecast
            self.np_random.uniform(40, 100),  # Water avail
            self.np_random.uniform(50, 100)   # Crop health
        ], dtype=np.float32)
        
        self.current_step = 0
        return self.state, {}

    def step(self, action):
        self.current_step += 1
        
        moisture, temp, humidity, nutrients, rain_forecast, water_avail, health = self.state
        
        reward = 0
        
        # Simulate environment dynamics based on action
        if action == 0:  # Irrigate now
            if moisture < 60 and water_avail > 10:
                moisture += 20
                water_avail -= 10
                health += 5
                reward += 10
            elif moisture >= 60: # Over-irrigation
                moisture += 10
                water_avail -= 10
                health -= 10
                reward -= 10
            else: # Not enough water
                reward -= 5
                
        elif action == 1:  # Delay irrigation
            if moisture > 40:
                health += 2
                reward += 5
            else: # Drought stress
                health -= 10
                reward -= 10
            moisture -= 5
                
        elif action == 2:  # Apply fertilizer
            if nutrients < 60:
                nutrients += 30
                health += 10
                reward += 15
            else: # Over-fertilization
                health -= 5
                reward -= 10
                
        elif action == 3:  # Reduce water usage
            water_avail += 5
            if moisture > 30:
                reward += 5
            else:
                health -= 5
                reward -= 5
            moisture -= 5
                
        elif action == 4:  # No action
            if 40 <= moisture <= 70 and nutrients >= 40:
                health += 5
                reward += 10
            else:
                health -= 2
                reward -= 2
            moisture -= 5
            nutrients -= 2
            
        # Natural degradation/changes
        moisture = max(0, min(100, moisture + (20 if rain_forecast > 0.7 else -2)))
        temp += self.np_random.uniform(-2, 2)
        temp = max(0, min(50, temp))
        nutrients = max(0, min(100, nutrients - 1))
        health = max(0, min(100, health))
        water_avail = max(0, min(100, water_avail + (10 if rain_forecast > 0.7 else 0)))
        
        # Next rain forecast
        rain_forecast = self.np_random.uniform(0, 1)
        
        self.state = np.array([moisture, temp, humidity, nutrients, rain_forecast, water_avail, health], dtype=np.float32)
        
        # Check termination
        terminated = bool(self.current_step >= self.max_steps or health <= 10)
        truncated = False
        
        if health <= 10:
            reward -= 50 # Large penalty for crop death
            
        return self.state, reward, terminated, truncated, {}

    def render(self):
        print(f"Step: {self.current_step}, State: {self.state}")
