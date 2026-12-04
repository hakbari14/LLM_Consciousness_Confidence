#!/bin/bash

if [ $# -ne 1 ]; then
    echo "Usage: $0 <python_filename>"
    exit 1
fi

filename="$1"

# Recursively collect all descendant processes
get_children() {
    local pid="$1"
    local child

    for child in $(pgrep -P "$pid"); do
        get_children "$child"
    done

    echo "$pid"
}

# Find Python processes matching the exact script name
pids=$(ps -u "$(id -u)" -o pid=,args= | awk -v file="$filename" '
{
    executable = $2
    sub(/^.*\//, "", executable)

    if (executable !~ /^python([0-9.]*)?$/)
        next

    for (i = 3; i <= NF; i++) {
        arg = $i
        sub(/^.*\//, "", arg)

        if (arg == file || $i == file) {
            print $1
            break
        }
    }
}')

if [ -z "$pids" ]; then
    echo "No Python process found for: $filename"
    exit 1
fi

# Collect main processes and all descendants
all_pids=()

for pid in $pids; do
    echo "Found main process: $pid"

    while read -r child_pid; do
        all_pids+=("$child_pid")
    done < <(get_children "$pid")
done

# Remove duplicate PIDs
mapfile -t all_pids < <(
    printf '%s\n' "${all_pids[@]}" | sort -un
)

echo "----------------------------------------"
echo "Processes to terminate:"
echo "${all_pids[@]}"
echo "Total processes: ${#all_pids[@]}"
echo "----------------------------------------"

# Graceful termination
kill -TERM "${all_pids[@]}" 2>/dev/null

# Wait for processes to terminate
sleep 3

# Force kill remaining processes
for pid in "${all_pids[@]}"; do
    if kill -0 "$pid" 2>/dev/null; then
        echo "Force killing PID: $pid"
        kill -KILL "$pid" 2>/dev/null
    fi
done

echo "Termination completed."