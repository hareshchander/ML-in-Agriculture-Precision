import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

def generate_sample_history(num_records=50):
    """Generate mock historical data for the dashboard."""
    np.random.seed(42)
    actions = ["Irrigate now", "Delay irrigation", "Apply fertilizer", "Reduce water usage", "No action needed"]
    
    data = {
        'Day': np.arange(1, num_records + 1),
        'Moisture (%)': np.random.uniform(30, 80, num_records),
        'Crop Health (%)': np.random.uniform(50, 100, num_records),
        'Water Avail (%)': np.random.uniform(20, 100, num_records),
        'Action Taken': np.random.choice(actions, num_records),
        'Reward': np.random.uniform(-10, 20, num_records)
    }
    return pd.DataFrame(data)

def plot_health_moisture_trend(df):
    """Plot Crop Health and Soil Moisture over time."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df['Day'], y=df['Crop Health (%)'], mode='lines+markers', name='Crop Health', line=dict(color='green')))
    fig.add_trace(go.Scatter(x=df['Day'], y=df['Moisture (%)'], mode='lines', name='Soil Moisture', line=dict(color='blue')))
    fig.update_layout(title="Crop Health & Soil Moisture Trends", xaxis_title="Day", yaxis_title="Percentage (%)", template="plotly_white")
    return fig

def plot_reward_progression(df):
    """Plot AI Reward progression."""
    fig = px.bar(df, x='Day', y='Reward', title='AI Reward Progression History', 
                 color='Reward', color_continuous_scale=px.colors.diverging.RdYlGn)
    fig.update_layout(template="plotly_white")
    return fig

def get_action_name(action_idx):
    """Map action index to action string."""
    actions = {
        0: "Irrigate now",
        1: "Delay irrigation",
        2: "Apply fertilizer",
        3: "Reduce water usage",
        4: "No action needed"
    }
    return actions.get(action_idx, "Unknown")
