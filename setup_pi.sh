#!/bin/bash
set -e

sudo apt update
sudo apt install -y python3 python3-opencv python3-numpy python3-gpiozero python3-lgpio python3-pip
python3 download_models.py

echo "Setup completed. Connect the camera and motor driver, then run: python3 main.py"
