#!/bin/bash
#export CUDA_VISIBLE_DEVICES=1

output_path="b_benchmarks/benchmark_3070ti_fixed/"
N_list=(100 200 300 400 500 600 700 800 1000 1200 1400 1600)
makef=false

system_parameters=(
    "--system gpscalar"
    "--envelope pump 40 add width 30 30 pos 0 0 exponent 1 charge none type gauss" # Center Pump
    "--envelope pump -1 add+adaptive width 2.5 2.5 pos 0 15 exponent 5 charge none type gauss+outerExponent" # Potential Well
    "--envelope pump -1 add+adaptive width 2.5 2.5 pos 0 7.5 exponent 5 charge none type gauss+outerExponent" # Potential Well
    "--envelope pump -0.975 add+adaptive width 2.5 2.5 pos 0 0 exponent 5 charge none type gauss+outerExponent" # Potential Well
    "--envelope pump -0.95 add+adaptive width 2.5 2.5 pos 0 -7.5 exponent 5 charge none type gauss+outerExponent" # Potential Well
    "--envelope pump -0.93 add+adaptive width 2.5 2.5 pos 0 -15 exponent 5 charge none type gauss+outerExponent" # Potential Well
    "--envelope pump 10 add width 2.5 2.5 pos 0 19 exponent 1 charge none type gauss" # Narrow
    #"--process output scalar every 200it"
    #"--envelope pulse 10 add width 2 2 pos 0 19 exponent 1 charge none type gauss time iexp t0 10 sigma 2 freq 1e-2"
    #"--envelope pulse 40 add width 2 2 pos 0 19 exponent 1 charge none type gauss time iexp t0 30 sigma 2 freq 1e-2"
    "--time 50"
    "-headless"
    "--process output psi every 200it"
    "--initRandom 0.5 random"
)


# Path to the program to launch (one binary serves every precision)
launch_program="./bin/PHOENIX"

if [ "$makef" = true ]; then
    cmake -B build -S . -DBUILD_ARCH=gpu -DSFML=OFF -DARCH=86 -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5
    cmake --build build --config Release -j10
fi

# Construct Folder
for fp in "fp32" "fp64"; do
    output_path_fp="$output_path$fp/"
    launch_program_fp="$launch_program"
    for N in "${N_list[@]}"; do
        output_path_N="$output_path_fp$N/"
        mkdir -p "$output_path_N"
        command=("$launch_program_fp" "${system_parameters[@]}" "--precision" "$fp" "--path" "$output_path_N" "--N" "$N")
        eval "${command[@]}" | tee -a "$output_path_N/output.log"
    done
done

# Define Python script as a multiline string
python_script='
import os
import matplotlib.pyplot as plt
import numpy as np

filepath = "'$output_path'"
print(filepath)

# Get Files
parents = ("fp32", "fp64")

N = len(parents)

data = {}
for parent in parents:
    parent_dir = os.path.join(filepath,parent)
    folders = sorted(os.listdir(parent_dir), key=lambda x: int(x))
    data[parent] = [[],[],[],[]] # X, Total Runtime, ms/ps, s/it
    for folder in folders:
        fp = os.path.join(parent_dir,folder,"output.log")
        tr,msps,sit = 0,0,0
        try:
            with open(fp, "r") as current:
                lines = [line for line in current.readlines() if "Total Runtime:" in line][0]
                information = lines.replace("Total Runtime: ","").replace("ms/ps -->","").replace("s/it","").replace("s","").split(" ")
                # Remove empty strings
                information = [x for x in information if len(x) > 0]
                print(information)
                tr,msps,sit = information
        except Exception as e:
            print(f"Error reading {fp}, error -> {e}")
        data[parent][0].append(int(folder))
        data[parent][1].append(float(tr))
        data[parent][2].append(float(msps))
        data[parent][3].append(float(sit))

fig,axes = plt.subplots(3,N)

axes = list(zip(*axes)) # Transpose axes
for ax,parent in zip(axes, parents):
    ax[0].set_title(parent)
    ax[0].plot(data[parent][0], data[parent][1], "o-")
    ax[0].text(0.5,0.95,f"Runtime",ha="center",va="top",transform=ax[0].transAxes)
    ax[1].plot(data[parent][0], data[parent][2], "o-")
    ax[1].text(0.5,0.95,"Time/ps",ha="center",va="top",transform=ax[1].transAxes)
    ax[2].plot(data[parent][0], data[parent][3], "o-")
    ax[2].text(0.5,0.95,"Time/it",ha="center",va="top",transform=ax[2].transAxes)
    [ax.set_xticklabels([]) for ax in ax[:-1]]
    [ax.set_yticks( np.linspace( np.min(v), np.max(v), 3 ) ) for ax,v in zip(ax, data[parent][1:])]
    [ax.yaxis.set_major_formatter(format) for ax,format in zip(ax, ["{x:.0f}s",lambda x,pos: f"{x*1e-3:.0f}s",lambda x,pos: f"{x*1e3:.0f}ms"])]


[ax.tick_params(axis="y", labelright=True, labelleft=False) for ax in axes[1]]

plt.tight_layout()

plt.savefig(os.path.join(filepath,"benchmark.pdf"))
'

# Call Python script
python -c "$python_script"
