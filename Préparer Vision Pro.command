#!/bin/zsh
cd "${0:A:h}"
python3 tools/vision_launch.py --prepare "$@"
result=$?
print
read -r "?Appuie sur Entrée pour fermer."
exit "$result"
