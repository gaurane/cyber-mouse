#!/usr/bin/env bash
# One-time setup script for Virtual Trackpad.
# Run: bash setup.sh

set -e

echo "=== Virtual Trackpad Setup ==="
echo ""

# Install Python dependencies
echo "[1/2] Installing Python dependencies..."
python3 -m pip install opencv-python mediapipe PyAutoGUI pynput PyQt5 numpy scipy

# Download MediaPipe hand landmark model
MODEL="hand_landmarker.task"
if [ -f "$MODEL" ]; then
    echo "[2/2] Model already present: $MODEL"
else
    echo "[2/2] Downloading hand_landmarker.task model..."
    curl -L \
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task" \
        -o "$MODEL"
    echo "      Downloaded: $(du -sh $MODEL | cut -f1)"
fi

echo ""
echo "=== Setup complete! ==="
echo ""
echo "Run the application with:"
echo "    python3 main.py"
echo ""
echo "NOTE (macOS): The app needs Accessibility permissions to control the"
echo "mouse and keyboard. Go to:"
echo "  System Settings → Privacy & Security → Accessibility"
echo "  and allow Terminal (or your IDE)."
echo ""
