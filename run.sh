#!/bin/bash
# Array of values for pmrl_tau_alignment and pmrl_scale
epsilon_list=(1e-1 1e-2 1e-3 1e-4 1e-5)
# scale_values=(0.05 0.1 0.5 1)
# alignment_values=(0.05 0.1 0.5 1 2 4 8)
# scale_values=(0.05 0.1 0.5 1 2 4 8)

for epsilon in "${epsilon_list[@]}"; do
    echo "Running with epsilon $epsilon"
    python3 start_code.py --device 1 --sub_device 1 --method wise --model blip2 --ds caption --pmrl_tau_alignment 1 --pmrl_scale 10 --num_rephrase 4 --epsilon $epsilon
    echo "Completed run with epsilon $epsilon"
    echo "----------------------------------------"
done

echo "All combinations completed!"