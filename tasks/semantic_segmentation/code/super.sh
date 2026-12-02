#!/bin/bash

for dir in super/*; do
    vis_dir="$dir/visualization/Set5"
    
    if [ -d "$vis_dir" ]; then
        for file in "$vis_dir"/*.png; do
            filename=$(basename "$file")
            number=${filename%%_*}
            newname="$vis_dir/${number}.png"
            
            mv "$file" "$newname"
        done
    fi
done