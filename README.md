# Reinforcement Learning for Precision Farming Operations

## Overview
This project is an AI-powered Precision Farming web application built with Python and Streamlit. It uses Reinforcement Learning (PPO algorithm via Stable-Baselines3) to recommend optimal farming actions (e.g., irrigation, fertilization) based on environmental and crop conditions.

## Project Structure
- `app.py`: The main Streamlit dashboard application.
- `rl_environment.py`: A custom Gymnasium environment simulating farming conditions.
- `train_model.py`: Script to train the reinforcement learning model using Stable-Baselines3.
- `utils.py`: Utility functions for data generation and visualization (Plotly).
- `requirements.txt`: List of Python dependencies.

## Setup Instructions

### 1. Prerequisites
Ensure you have Python 3.9+ installed on your system. 

### 2. Install Dependencies
Navigate to the project directory and install the required packages:

```bash
pip install -r requirements.txt
```

### 3. Train the AI Model
Before running the dashboard, you need to train the Reinforcement Learning agent. This will generate a `ppo_farming_agent.zip` file.

```bash
python train_model.py
```

### 4. Run the Streamlit Dashboard
Once the model is trained, start the web application:

```bash
streamlit run app.py
```

This will open the dashboard in your default web browser (usually at `http://localhost:8501`).

## Deployment on Streamlit Community Cloud

To deploy this app publicly for free:
1. Push this entire project repository to GitHub.
2. Go to [Streamlit Community Cloud](https://share.streamlit.io/).
3. Click "New app" and authorize your GitHub account if you haven't already.
4. Select your repository, branch, and set the main file path to `app.py`.
5. Click "Deploy!". Streamlit will automatically install dependencies from `requirements.txt` and launch the app.

*(Note: If you don't commit the `ppo_farming_agent.zip` file to GitHub, you will need to add a mechanism to train the model on the fly or download it from external storage, as Streamlit Cloud environments are ephemeral.)*

## Future Enhancements
- Integrate real-time IoT sensor APIs for live data feeds.
- Expand the action space to include pesticide application or harvesting.
- Use advanced weather prediction models for the rain forecast parameter.
