# Thermal Inspection Robot

An autonomous thermal inspection robot powered by ROS2, SLAM, YOLO object detection, and Gemini AI.

## Architecture

```
Robot (Raspberry Pi 4)              Laptop
+------------------+               +---------------------------+
| LiDAR (SLAM)     |               | YOLO11s Detection         |
| Thermal Camera   |  <--rosbridge-->  | Gemini AI Chat           |
| RGB Camera       |    (WebSocket) | Frontier Explorer         |
| Motor Controller |               | Dashboard (HTML)           |
+------------------+               +---------------------------+
```

## Features

- **Autonomous Exploration** - Frontier-based SLAM exploration with obstacle avoidance
- **Thermal Detection** - MLX90640 thermal camera detects hotspots >35C
- **YOLO Object Detection** - Real-time bounding boxes on RGB video (YOLO11s)
- **AI Chat Interface** - Natural language robot control via Gemini 2.5 Flash
- **Live Dashboard** - SLAM map, RGB + thermal cameras, chat panel, manual WASD control
- **Hotspot Investigation** - Auto-navigates to thermal anomalies and identifies them

## Setup

### Prerequisites
- Raspberry Pi 4 with ROS2 Humble (Docker)
- Laptop with Python 3.10+
- `pip install roslibpy requests python-dotenv ultralytics`

### Configuration
1. Copy `ai_interface/.env.example` to `ai_interface/.env`
2. Add your Gemini API key: `GEMINI_API_KEY=your_key_here`

### Launch
```bash
# Set Pi SSH password
export PI_PASS=your_pi_password

# Start everything
cd ai_interface && bash launch_all.sh
```

Then open `dashboard/index.html` in Chrome.

### Dashboard Controls
- **Auto/Manual toggle** - Switch between autonomous exploration and WASD keyboard control
- **WASD / Arrow keys** - Manual driving (only in Manual mode)
- **Chat** - Type commands: "move forward 1m", "turn right", "what do you see?", "stop", "explore"

## Project Structure

```
ai_interface/
  ai_interface_node.py   # Main AI chat + movement pipeline
  yolo_node.py           # YOLO11s object detection (laptop-side)
  frontier_explorer.py   # Autonomous frontier-based exploration
  llm_client.py          # Gemini API client
  context_builder.py     # Builds AI system prompt from robot state
  response_parser.py     # Parses LLM JSON responses
  command_validator.py   # Validates and normalizes movement commands
  config.py              # Environment variable loading
  launch_all.sh          # One-command launcher
  
dashboard/
  index.html             # Single-file React dashboard (no build step)
```

## Author

**MushfiqueTM**
