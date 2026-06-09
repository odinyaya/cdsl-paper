# CDSL ROS2 Simulation Experiment Pack
## For workstation: Ubuntu 22.04 + ROS2 Humble + Gazebo

### Overview
This experiment validates CDSL's decoupling on a simulated UR5e bricklaying robot in Gazebo. 
The robot places bricks on a wall, and CDSL measures deviations using the arm's onboard RGB-D camera.

### Experiment Steps

## Step 1: Install dependencies
```bash
# ROS2 Humble (if not installed)
sudo apt update && sudo apt install -y ros-humble-desktop python3-colcon-common-extensions

# Gazebo
sudo apt install -y ros-humble-gazebo-ros-pkgs

# UR5e model
sudo apt install -y ros-humble-ur-description

# Python dependencies
pip install ifcopenshell numpy scipy
```

## Step 2: Launch the simulation
```bash
# Terminal 1: Start Gazebo
source /opt/ros/humble/setup.bash
gazebo --verbose worlds/empty.world

# Terminal 2: Spawn UR5e + brick wall
source /opt/ros/humble/setup.bash
ros2 run gazebo_ros spawn_entity.py \
  -file $(ros2 pkg prefix ur_description)/share/ur_description/urdf/ur5e.urdf \
  -entity ur5e -x 1.5 -y 0 -z 0
```

## Step 3: Run CDSL experiment
```bash
cd /opt/data/cdsl_ros2_experiment
python3 run_cdsl_experiment.py
```

## Step 4: Verify results
```bash
# Check output
ls -la /opt/data/cdsl_ros2_experiment/output/
cat /opt/data/cdsl_ros2_experiment/output/results_summary.json
```

## Step 5: Send results back
Send these files to the NAS:
- output/results_summary.json
- output/figures/*.png (at least 2 screenshots)

Or send to the Feishu group chat.
