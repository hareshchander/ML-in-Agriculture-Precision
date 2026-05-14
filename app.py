import streamlit as st
import numpy as np
import os
from stable_baselines3 import PPO
from utils import generate_sample_history, plot_health_moisture_trend, plot_reward_progression, get_action_name

# Page Configuration
st.set_page_config(page_title="AI Precision Farming", layout="wide", page_icon="🌾")

# Main Title
st.title("🌾 Reinforcement Learning for Precision Farming Operations")
st.markdown("""
This AI-powered dashboard helps farmers make intelligent decisions about irrigation and fertilization.
The underlying model uses **Reinforcement Learning (PPO)** to learn optimal actions based on environmental factors.
""")

# Sidebar for Inputs
st.sidebar.header("🌱 Farm Conditions Input")
crop_type = st.sidebar.selectbox("Crop Type", ["Wheat", "Corn", "Rice", "Soybean"])
moisture = st.sidebar.slider("Soil Moisture (%)", 0.0, 100.0, 45.0)
temperature = st.sidebar.slider("Temperature (°C)", 0.0, 50.0, 25.0)
humidity = st.sidebar.slider("Humidity (%)", 0.0, 100.0, 60.0)
nutrients = st.sidebar.slider("Soil Nutrient Level (%)", 0.0, 100.0, 50.0)
rain_forecast = st.sidebar.slider("Rain Forecast Probability", 0.0, 1.0, 0.2)
water_avail = st.sidebar.slider("Water Availability (%)", 0.0, 100.0, 80.0)

# Simulate current crop health based on inputs
# In a real app, this might come from sensors or imagery
current_health = (moisture * 0.4 + nutrients * 0.4 + (100 - abs(temperature - 25)*2) * 0.2)
current_health = max(0, min(100, current_health))

st.sidebar.markdown("---")
st.sidebar.markdown(f"**Estimated Crop Health:** {current_health:.1f}%")

# Main Layout
col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("📊 Current Farm Status")
    st.info(f"**Crop:** {crop_type}")
    st.metric("Soil Moisture", f"{moisture}%", "-2%" if moisture < 50 else "+1%")
    st.metric("Temperature", f"{temperature}°C")
    st.metric("Soil Nutrients", f"{nutrients}%")
    st.metric("Water Availability", f"{water_avail}%")
    
    # Load Model and Predict
    model_path = "ppo_farming_agent.zip"
    st.subheader("🤖 AI Recommendation")
    
    if os.path.exists(model_path):
        model = PPO.load("ppo_farming_agent")
        
        # Prepare state vector: 
        # [Moisture, Temp, Humidity, Nutrients, Rain Forecast, Water Avail, Crop Health]
        state = np.array([moisture, temperature, humidity, nutrients, rain_forecast, water_avail, current_health], dtype=np.float32)
        
        # Predict Action
        action, _states = model.predict(state, deterministic=True)
        action_name = get_action_name(int(action))
        
        st.success(f"**Optimal Action:** {action_name}")
        
        # Provide reasoning based on action
        if action == 0:
            st.write("Reason: Moisture is low and water is available. Irrigate to maintain crop health.")
        elif action == 1:
            st.write("Reason: Moisture is sufficient or rain is expected. Delaying saves water.")
        elif action == 2:
            st.write("Reason: Soil nutrients are low. Applying fertilizer will boost crop health.")
        elif action == 3:
            st.write("Reason: Conserving water is optimal given the current sufficient moisture levels.")
        elif action == 4:
            st.write("Reason: All conditions are optimal. No intervention required.")
            
    else:
        st.warning("⚠️ Model not found. Please train the AI model first by running `python train_model.py`.")

with col2:
    st.subheader("📈 Historical Data & AI Performance")
    
    # Load sample historical data
    df_history = generate_sample_history(30)
    
    # Plot 1: Health and Moisture Trend
    fig1 = plot_health_moisture_trend(df_history)
    st.plotly_chart(fig1, use_container_width=True)
    
    # Plot 2: Reward Progression
    st.markdown("### AI Agent Reward Progression (Training Proxy)")
    fig2 = plot_reward_progression(df_history)
    st.plotly_chart(fig2, use_container_width=True)
    
    st.markdown("### Recent Historical Decisions")
    st.dataframe(df_history.tail(5)[['Day', 'Moisture (%)', 'Crop Health (%)', 'Action Taken', 'Reward']], use_container_width=True)

st.markdown("---")
st.markdown("Built with ❤️ using Streamlit and Stable-Baselines3. Intended for Precision Agriculture demonstrations.")
