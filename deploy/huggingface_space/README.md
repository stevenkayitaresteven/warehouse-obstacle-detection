---
title: Warehouse Robot Obstacle Avoidance
emoji: 🤖
colorFrom: indigo
colorTo: green
sdk: gradio
sdk_version: 6.32.0
python_version: "3.12"
app_file: app.py
pinned: true
license: mit
short_description: A camera-guided robot dodges people, forklifts and boxes
tags:
  - robotics
  - reinforcement-learning
  - object-detection
  - yolo
  - computer-vision
  - simulation
---

# 🤖 Seeing Before Moving: a warehouse robot you can play with

A robot drives through a randomly generated warehouse towards a goal. It
sees the world through a camera built from **real warehouse photographs**;
a fine-tuned **YOLO11n** detector runs on every frame, a depth branch catches
everything the detector misses, a **PPO** reinforcement-learning policy picks
the motion and a **safety shield** can veto it.

## How to play

1. Press **▶ Run** and watch the robot find its way to the goal.
2. **Click the map** to drop a fallen box, a worker or a shiny pallet right
   in front of the robot. Can you make it crash? (With the shield on, it
   should never happen.)
3. Press **🎲 New warehouse** for a new layout, or raise the number of
   workers and forklifts under *Obstacle counts*.
4. Switch the **Controller** to *PPO only* or *Rule-based baseline* and see
   what goes wrong without the shield or without learning.
5. The **Benchmark** tab races the controllers against each other on new
   warehouses.

Runs pause after 5 minutes so that every visitor gets a share of the free
CPU. Everything here is simulated; no physical robot is involved.

Code, models, report and how to run it on your own computer:
<https://github.com/stevenkayitaresteven/warehouse-obstacle-detection>

*Group 3 · Image and Scene Recognition course project.*
