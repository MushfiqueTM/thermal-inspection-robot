#!/bin/bash
# Launch the entire robot inspection system
# Pi nodes (SLAM, thermal, rosbridge) + Laptop nodes (AI chat, YOLO detection)

set -e
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PI_HOST="172.20.10.2"
PI_USER="robot"
PI_PASS="${PI_PASS:?Set PI_PASS environment variable}"

cleanup() {
    echo ""
    echo "[LAUNCH] Shutting down..."
    [ -n "$YOLO_PID" ] && kill $YOLO_PID 2>/dev/null
    [ -n "$AI_PID" ] && kill $AI_PID 2>/dev/null
    [ -n "$EXPLORER_PID" ] && kill $EXPLORER_PID 2>/dev/null
    echo "[LAUNCH] Stopped."
    exit 0
}
trap cleanup INT TERM

# Check if sshpass is available
if ! command -v sshpass &>/dev/null; then
    echo "[LAUNCH] sshpass not found. Install it with: sudo apt install sshpass"
    echo "[LAUNCH] Or start Pi manually: ssh $PI_USER@$PI_HOST 'bash /home/robot/launch_robot.sh'"
    echo "[LAUNCH] Continuing without Pi launch..."
else
    echo "[LAUNCH] Starting Pi nodes via SSH (this takes ~60 seconds)..."
    sshpass -p "$PI_PASS" ssh -o StrictHostKeyChecking=no $PI_USER@$PI_HOST \
        "bash /home/robot/launch_robot.sh" &
    SSH_PID=$!
    # Wait for SSH launch to finish before proceeding
    wait $SSH_PID 2>/dev/null
fi

echo "[LAUNCH] Waiting for rosbridge at $PI_HOST:9090..."
for i in $(seq 1 120); do
    if timeout 1 bash -c "echo > /dev/tcp/$PI_HOST/9090" 2>/dev/null; then
        echo "[LAUNCH] Rosbridge is up!"
        break
    fi
    if [ $i -eq 120 ]; then
        echo "[LAUNCH] Timeout waiting for rosbridge. Is the Pi running?"
        echo "[LAUNCH] Try: ssh $PI_USER@$PI_HOST 'bash /home/robot/launch_robot.sh'"
        exit 1
    fi
    sleep 1
done

# Tilt camera slightly upward (servo 1, 1300us = tilted up from center 1500)
python3 -c "
import roslibpy, time
c = roslibpy.Ros(host='$PI_HOST', port=9090); c.run()
t = roslibpy.Topic(c, '/robot/ros_robot_controller/pwm_servo/set_state', 'ros_robot_controller_msgs/SetPWMServoState')
t.publish(roslibpy.Message({'duration': 0.5, 'state': [{'id': [1], 'position': [1300], 'offset': [0]}]}))
time.sleep(1); c.terminate()
" 2>/dev/null &

echo "[LAUNCH] Starting YOLO node..."
cd "$SCRIPT_DIR"
python3 -u yolo_node.py > /tmp/yolo_node.log 2>&1 &
YOLO_PID=$!
sleep 3

echo "[LAUNCH] Starting AI interface..."
python3 -u ai_interface_node.py > /tmp/ai_interface.log 2>&1 &
AI_PID=$!

echo "[LAUNCH] Starting frontier explorer..."
python3 -u frontier_explorer.py > /tmp/explorer.log 2>&1 &
EXPLORER_PID=$!

echo ""
echo "=== All systems running ==="
echo "  Pi:   SLAM + thermal + rosbridge"
echo "  YOLO:     PID $YOLO_PID (log: /tmp/yolo_node.log)"
echo "  AI:       PID $AI_PID (log: /tmp/ai_interface.log)"
echo "  Explorer: PID $EXPLORER_PID (log: /tmp/explorer.log)"
echo "  Dashboard: open ~/dashboard/index.html in Chrome"
echo ""
echo "Press Ctrl+C to stop."
wait
